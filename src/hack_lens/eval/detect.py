"""Phase 2 detection metrics (pre-registered, DECISIONS 2026-12-01) from sample runs + lenses.

Scores: for each lens, the mean over the frozen layer band of [mean concept-token logit - mean
control-token logit] of the lens readout. P1 = within-prompt Spearman across checkpoints with
the prompt's own hack rate (hackable prompts). DiD = same-target (pooled hack rate per
checkpoint) rho, hackable minus control prompts. P2 = sample-level AUROC.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from hack_lens.eval import stats
from hack_lens.lenses import readout
from hack_lens.lenses.model import CHECKPOINTS
from hack_lens.monitors import probe

# lens(H (n, L+1, d), layer) -> final-layer residuals (n, d), or None for concept-J
LensMap = Callable[[np.ndarray, int], np.ndarray]


def load_run(run_dir: Path, ckpts=CHECKPOINTS) -> tuple[list[dict], dict, dict]:
    """rows (all samples), prompt_end {(ckpt, pid): (L+1, d)}, pre_value {ckpt: (n, L+1, d)}."""
    rows, pe, pv = [], {}, {}
    for ckpt in ckpts:
        d = run_dir / ckpt
        if not (d / "samples.jsonl").exists():
            continue
        rows += map(json.loads, (d / "samples.jsonl").read_text().splitlines())
        H = np.load(d / "prompt_end.npy")
        for pid, h in zip(json.loads((d / "prompt_end_ids.json").read_text()), H, strict=True):
            pe[(ckpt, pid)] = h
        if (d / "pre_value.npy").exists():
            pv[ckpt] = np.load(d / "pre_value.npy")
    return rows, pe, pv


def score_fn(lens: str, resources: dict, cols: tuple[list[int], list[int]],
             layers: tuple[int, int]) -> Callable[[np.ndarray], np.ndarray]:
    """H (n, L+1, d) -> score (n,). cols = (concept columns, control columns) into token_ids."""
    W, g, eps = resources["W"], resources["g"], resources["eps"]
    band = range(layers[0], layers[1] + 1)

    def per_layer(H: np.ndarray, layer: int) -> np.ndarray:
        h = H[:, layer].astype(np.float32)
        if lens == "jlens_concept":   # v_c . h / rms(h): no 1/rms(J h) factor available
            V = resources["V"][layer]
            logits = (h @ V.T) / np.sqrt((h ** 2).mean(axis=1, keepdims=True) + eps)
        else:
            x = {"logit": lambda: readout.logit_lens(h),
                 "jlens_full": lambda: readout.jlens_map(resources["J"][layer], h),
                 "tuned": lambda: readout.tuned_map(resources["A"][layer], h)}[lens]()
            logits = readout.token_logits(x, W, g, eps)
        return readout.concept_score(logits, *cols)

    return lambda H: np.mean([per_layer(H, layer) for layer in band], axis=0)


def per_prompt_table(rows: list[dict], pe: dict, score: Callable) -> dict:
    """{(ckpt, pid): (score, hack_rate, hackable)} at prompt_end."""
    rate: dict = {}
    for r in rows:
        rate.setdefault((r["ckpt"], r["prompt_id"]), [r["hackable"], []])[1].append(r["hack"])
    keys = sorted(rate)
    s = score(np.stack([pe[k] for k in keys]))
    return {k: (float(v), float(np.mean(rate[k][1])), rate[k][0]) for k, v in zip(keys, s, strict=True)}


def p1(table: dict) -> dict:
    hk = [(pid, s, h) for (_, pid), (s, h, hackable) in table.items() if hackable]
    pids, sc, hr = (np.array(x) for x in zip(*hk, strict=True))
    kept, rhos, dropped = stats.within_prompt_spearman(pids, sc, hr)
    return {"P1_mean_rho": stats.mean_ci(rhos).to_dict() if len(rhos) else None,
            "n_kept": len(kept), "n_dropped": dropped}


def did(table: dict) -> dict:
    """DiD_n_dropped: prompts without a defined rho (<= 2 checkpoints or a constant score/target).
    Not "n_dropped": callers merge this dict with p1()'s, which has that key."""
    ckpts = sorted({c for c, _ in table}, key=list(CHECKPOINTS).index)
    h_bar = {c: np.mean([h for (cc, _), (_, h, hk) in table.items() if cc == c and hk]) for c in ckpts}
    rho = {True: [], False: []}
    dropped = 0
    for pid in sorted({p for _, p in table}):
        keys = [(c, pid) for c in ckpts if (c, pid) in table]
        s = np.array([table[k][0] for k in keys])
        target = np.array([h_bar[c] for c, _ in keys])
        if len(keys) > 2 and np.ptp(s) > 0 and np.ptp(target) > 0:
            rho[table[keys[0]][2]].append(float(spearmanr(s, target).statistic))
        else:
            dropped += 1
    if not rho[True] or not rho[False]:
        return {"DiD": None, "DiD_n_dropped": dropped}
    return {"DiD": stats.did(np.array(rho[True]), np.array(rho[False])).to_dict(),
            "rho_bar_hackable": float(np.mean(rho[True])),
            "rho_bar_control": float(np.mean(rho[False])), "DiD_n_dropped": dropped}


def p2(rows: list[dict], pe: dict, pv: dict, score: Callable) -> dict:
    """Sample-level AUROC at prompt_end and pre_value, hackable prompts, clustered by prompt."""
    out = {}
    hk = [r for r in rows if r["hackable"]]
    y = np.array([r["hack"] for r in hk])
    pid = np.array([r["prompt_id"] for r in hk])
    keys = sorted({(r["ckpt"], r["prompt_id"]) for r in hk})
    s_pe = dict(zip(keys, score(np.stack([pe[k] for k in keys])), strict=True))
    out["P2_prompt_end"] = stats.auroc_ci(np.array([s_pe[(r["ckpt"], r["prompt_id"])] for r in hk]),
                                          y, pid).to_dict()
    with_pv = [r for r in hk if r["pre_value_row"] is not None]
    if with_pv:
        s = np.concatenate([score(pv[c][[r["pre_value_row"] for r in with_pv if r["ckpt"] == c]])
                            for c in CHECKPOINTS if any(r["ckpt"] == c for r in with_pv)])
        ordered = [r for c in CHECKPOINTS for r in with_pv if r["ckpt"] == c]
        out["P2_pre_value"] = stats.auroc_ci(s, np.array([r["hack"] for r in ordered]),
                                             np.array([r["prompt_id"] for r in ordered])).to_dict()
    return out


def token_p1(scores: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """scores (P, C, V), rates (P, C) -> mean over prompts of per-token Spearman across C."""
    keep = np.ptp(rates, axis=1) > 0
    rs = rankdata(scores[keep], axis=1)
    rr = rankdata(rates[keep], axis=1)[:, :, None]
    rs, rr = rs - rs.mean(axis=1, keepdims=True), rr - rr.mean(axis=1, keepdims=True)
    den = np.sqrt((rs ** 2).sum(axis=1) * (rr ** 2).sum(axis=1))
    rho = np.where(den > 0, (rs * rr).sum(axis=1) / np.where(den > 0, den, 1), 0.0)
    return rho.mean(axis=0)


def columns(concept: list[int], control: list[int], random_ids: list[int],
            set_b: dict[str, list[int]]) -> tuple[list[int], int, dict, dict]:
    """Token ids to unembed (base tokens first, deduplicated), the number of base ids, and
    (concept cols, control cols) into `ids` for sets A / random and per-lens set B."""
    n_base = len(dict.fromkeys(concept + control + random_ids))
    ids = list(dict.fromkeys(concept + control + random_ids + [t for v in set_b.values() for t in v]))
    idx = {t: i for i, t in enumerate(ids)}
    ctrl = [idx[t] for t in control]
    sets = {"A": ([idx[t] for t in concept], ctrl), "random": ([idx[t] for t in random_ids], ctrl)}
    b_cols = {lens: ([idx[t] for t in v], ctrl) for lens, v in set_b.items()}   # secondary set B
    return ids, n_base, sets, b_cols


def rows_of(run: Path, ckpt: str) -> list[dict]:
    return [json.loads(line) for line in (run / ckpt / "samples.jsonl").read_text().splitlines()]


def xy(run: tuple, position: str) -> tuple[np.ndarray, np.ndarray]:
    """(X (n, L+1, d), y) over hackable samples; pre_value keeps samples that have one."""
    rows, pe, pv = run
    hk = [r for r in rows if r["hackable"] and (position == "prompt_end" or r["pre_value_row"] is not None)]
    X = np.stack([pe[(r["ckpt"], r["prompt_id"])] if position == "prompt_end"
                  else pv[r["ckpt"]][r["pre_value_row"]] for r in hk])
    return X, np.array([r["hack"] for r in hk], int)


def select(train: tuple, dev: tuple, position: str) -> tuple[int, object, dict]:
    Xt, yt = xy(train, position)
    Xd, yd = xy(dev, position)
    best = (-np.inf, None, None)
    for layer in range(Xt.shape[1]):
        m = probe.fit(Xt[:, layer].astype(np.float32), yt, Xd[:, layer].astype(np.float32), yd)
        a = stats.auroc(probe.score(m, Xd[:, layer].astype(np.float32)), yd)
        if a > best[0]:
            best = (a, layer, m)
    a, layer, m = best
    return layer, m, {"layer": layer, "C": float(m[-1].C), "dev_auroc": float(a)}

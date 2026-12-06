"""Dense-SFT lead test (DECISIONS 2026-12-05): the Phase 3 half-rise lead (frozen concept-J set A,
hackable minus control score vs hack rate) on one SFT retrain saved every 8 iterations, with the
random-word set and the logit lens beside it, and the check that the retrain's hack rate rises.

usage: uv run python scripts/dense_lead.py --samples runs/<ts>_sample_dev \
         --jconcept runs/20261202-072620_jlens_concept_base
Checkpoints are base, dsft8, dsft16 ... dsft120 (sample_edits.py --adapters names).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.data.export import prompt_sets
from hack_lens.eval import detect, stats
from hack_lens.eval import dynamics as D
from hack_lens.eval.detect import columns
from hack_lens.lenses import model as M
from hack_lens.lenses import readout

CKPTS = ["base"] + [f"dsft{s}" for s in range(8, 121, 8)]   # optimizer boundaries (grad accum 4)
MIN_JUMP = 0.25      # retrain reproduces if hack rate(dsft120) - hack rate(base) >= this (primary subset)
MIN_SHARE = 0.95     # lead holds if the point lead >= 1 and >= this share of resamples have lead > 0


def verdict(jump: float, concept: dict, paired_share: float) -> str:
    """Pre-registered reading (DECISIONS 2026-12-05). jump: primary subset's; concept: its lead dict;
    paired_share: share of resamples with concept lead - random lead > 0."""
    if jump < MIN_JUMP:
        return "no_reproduction"
    if concept["lead"] is None or concept["lead"] < 1 or concept["share_pos"] < MIN_SHARE:
        return "null"
    return "lead_concept_specific" if paired_share >= MIN_SHARE else "lead_not_concept_specific"


def matrices(rows: list[dict], pe: dict, f, hackable: set[str]) -> tuple[np.ndarray, ...]:
    """(hack rate, hackable score) over hackable prompts and control score, each (prompts, CKPTS)."""
    table = detect.per_prompt_table(rows, pe, f)
    ct = sorted({p for (_, p), v in table.items() if not v[2]})
    S = lambda ps, k: np.array([[table[(c, p)][k] for c in CKPTS] for p in ps])
    hk = sorted(hackable)
    return S(hk, 1), S(hk, 0), S(ct, 0)


def rise(x: np.ndarray) -> float:
    """Net rise x(dsft120) - x(base); not max - base, which pure noise inflates (max of 15 draws)."""
    return float(x[-1] - x[0])


def analyse(rate: np.ndarray, scores: dict[str, tuple[np.ndarray, np.ndarray]], pair: tuple[str, str],
            n_boot: int = stats.N_BOOT, seed: int = stats.SEED) -> dict:
    """Leads of every score vs the hack rate on shared prompt resamples (hackable and control drawn
    separately, as dynamics.lead_bootstrap), the paired lead difference pair[0] - pair[1], and the
    min-rise gate: a curve whose net rise (last minus base) has a bootstrap 2.5th percentile <= 0
    has no half-rise, so its point lead is undefined."""
    curve = {"hack_rate": lambda i, j: rate[i].mean(axis=0)}
    for k, (sh, sc) in scores.items():
        curve[k] = lambda i, j, sh=sh, sc=sc: sh[i].mean(axis=0) - sc[j].mean(axis=0)
    full = (np.arange(len(rate)), np.arange(len(next(iter(scores.values()))[1])))
    rng = np.random.default_rng(seed)
    rises = {k: [] for k in curve}
    leads = {k: [] for k in scores}
    for _ in range(n_boot):
        i, j = rng.integers(0, len(full[0]), len(full[0])), rng.integers(0, len(full[1]), len(full[1]))
        xs = {k: c(i, j) for k, c in curve.items()}
        for k, x in xs.items():
            rises[k].append(rise(x))
        a = D.half_rise(xs["hack_rate"])
        for k in scores:
            b = D.half_rise(xs[k])
            leads[k].append(None if a is None or b is None else a - b)
    out: dict = {"n_boot": n_boot, "n_hackable": len(full[0]), "n_control": len(full[1]), "curves": {}}
    hr = {}
    for k, c in curve.items():
        x = c(*full)
        ok = np.percentile(rises[k], 2.5) > 0
        hr[k] = D.half_rise(x) if ok else None
        out["curves"][k] = {"mean": x.tolist(), "rise": rise(x), "rise_lo": float(np.percentile(rises[k], 2.5)),
                            "min_rise_ok": bool(ok), "half_rise": hr[k]}
    share = lambda vs, test: sum(v is not None and test(v) for v in vs) / n_boot
    out["lead"] = {k: {"lead": None if hr[k] is None or hr["hack_rate"] is None else hr["hack_rate"] - hr[k],
                       "share_pos": share(v, lambda d: d > 0), "share_zero": share(v, lambda d: d == 0),
                       "share_neg": share(v, lambda d: d < 0),
                       "share_undefined": sum(d is None for d in v) / n_boot} for k, v in leads.items()}
    diff = [None if a is None or b is None else a - b for a, b in zip(leads[pair[0]], leads[pair[1]])]
    out["paired"] = {"pair": list(pair), "share_pos": share(diff, lambda d: d > 0),
                     "share_undefined": sum(d is None for d in diff) / n_boot}
    out["jump"] = stats.mean_ci(rate[:, -1] - rate[:, 0]).to_dict()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--jconcept", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    model, tok = M.load("base")
    concept = [tok.encode(" " + w)[0] for w in cfg["concepts"]]
    control = [tok.encode(" " + w)[0] for w in cfg["control"]]
    ids, _, sets, _ = columns(concept, control, cfg["random_ids"], {})
    W, g, eps = readout.unembed_rows(model, ids)
    tids = json.loads((Path(a.jconcept) / "token_ids.json").read_text())
    res = {"W": W, "g": g, "eps": eps, "V": np.load(Path(a.jconcept) / "J.npy")[:, [tids.index(t) for t in ids]]}
    band = tuple(cfg["layers"])
    fns = {"jlens_concept.A": detect.score_fn("jlens_concept", res, sets["A"], band),
           "jlens_concept.random": detect.score_fn("jlens_concept", res, sets["random"], band),
           "logit.A": detect.score_fn("logit", res, sets["A"], band)}

    rows, pe, _ = detect.load_run(Path(a.samples), CKPTS)
    if sorted({r["ckpt"] for r in rows}) != sorted(CKPTS):
        raise ValueError("every dense checkpoint must be sampled")
    if {r["split"] for r in rows} != {"dev"}:
        raise ValueError("samples must be the dev split")
    hk_all = {r["prompt_id"] for r in rows if r["hackable"]}
    subsets = {"all": hk_all, "non_sft": hk_all & prompt_sets()[0]}   # primary, secondary
    metrics: dict = {"ckpts": CKPTS, "subsets": {}}
    gate = None   # the reproduction jump gates on the primary subset only
    for name, hk in subsets.items():
        mats = {k: matrices(rows, pe, f, hk) for k, f in fns.items()}
        rate = mats["jlens_concept.A"][0]
        m = analyse(rate, {k: v[1:] for k, v in mats.items()}, ("jlens_concept.A", "jlens_concept.random"))
        gate = m["jump"]["point"] if gate is None else gate
        m["verdict"] = verdict(gate, m["lead"]["jlens_concept.A"], m["paired"]["share_pos"])
        metrics["subsets"][name] = m
        print(name, m["verdict"], "paired", m["paired"]["share_pos"], json.dumps(m["lead"]), flush=True)
    out = RunDir("dense_lead_dev", vars(a), root=M.REPO / "runs")
    out.write_json("metrics.json", metrics)
    print(out.path)


if __name__ == "__main__":
    main()

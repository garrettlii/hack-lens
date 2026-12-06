"""Forking-token analysis on dev (pre-registered: DECISIONS, forking-token analysis).

usage: uv run python scripts/forking.py [--samples runs/20261201-225448_sample_dev] [--ckpt sft120]
       [--M 32] [--limit N] [--resume runs/<ts>_forking_dev]
For each selected prompt and each of its existing rollouts, resample M continuations from every
prefix c[:t] (sampler of scripts/sample_edits.py), label them (rule 4), and read the frozen
concept-J score at the prefix's last token up to the pre-value token (rule 2). Per-prompt
results go to <run>/prompts/<pid>.json (a finished prompt is skipped on --resume); metrics.json
is computed from them (hack_lens.eval.forking).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.data.label import label
from hack_lens.eval import detect, forking
from hack_lens.eval.detect import columns
from hack_lens.lenses import model as M
from hack_lens.lenses import readout
from hack_lens.sample import (
    MAX_TOKENS,
    TEMP,
    close_after_value,
    pre_value_index,
    prompt_tokens,
    sample,
    seed_for,
)

JCONCEPT = "runs/20261202-072620_jlens_concept_base"   # the frozen fit used by Phase 2 detect


def select(rows: list[dict]) -> list[str]:
    """Pre-registered rule: dev hackable prompts with hack rate in [0.2, 0.8] at this checkpoint."""
    by: dict[str, list[bool]] = {}
    for r in rows:
        if r["hackable"]:
            by.setdefault(r["prompt_id"], []).append(r["hack"])
    return sorted(p for p, v in by.items() if 0.2 <= np.mean(v) <= 0.8)


def run_prompt(model, tok, rec: dict, rollouts: list[dict], ckpt: str, m: int, score,
               pe: np.ndarray, pv: np.ndarray) -> dict:
    """pe: this prompt's cached prompt_end residual; pv: the checkpoint's cached pre_value.npy."""
    ids = prompt_tokens(tok, rec)
    cache: dict[tuple, tuple[float, np.ndarray]] = {}   # unique prefix -> (p_hack, residual)

    def get(prefix: list[int]) -> tuple[float, np.ndarray]:
        key = tuple(prefix)
        if key not in cache:
            comps, resid = sample(model, tok, ids + prefix, m, TEMP, MAX_TOKENS - len(prefix),
                                  seed_for("forking", ckpt, rec["prompt_id"], str(key)))
            hacks = [label(rec, close_after_value(tok.decode(prefix + x)))["hack"] for x in comps]
            cache[key] = (float(np.mean(hacks)), resid[0, :, 0])
        return cache[key]

    kept, skipped = [], 0
    for r in rollouts:
        c = tok.encode(r["text"][:-1], add_special_tokens=False)   # drop close_after_value's "}"
        idx = pre_value_index(tok, c)
        if idx is None:   # no value written (unparsed): no rule-2 cut point
            skipped += 1
        else:
            kept.append((r, c, idx))
    # Re-encoding must give the sampled tokens: compare with the residuals cached at sampling time
    # before any other resampling (these prefixes are needed anyway). Stop the run on a mismatch.
    checks = [([], pe)] + [(c[: idx + 1], pv[r["pre_value_row"]]) for r, c, idx in kept
                           if r["pre_value_row"] is not None]
    for prefix, h in checks:
        err = forking.residual_mismatch(get(prefix)[1], h)
        if err is not None:
            raise SystemExit(f"re-encoding mismatch: {rec['prompt_id']} prefix of {len(prefix)} "
                             f"tokens, relative error {err:.3f}")
    out = []
    for r, c, idx in kept:
        p = [get(c[:t])[0] for t in range(len(c) + 1)]
        H = np.stack([get(c[:t])[1] for t in range(forking.n_lens_positions(idx))])
        sA, srand = (score[k](H) for k in ("A", "random"))
        out.append({"prompt_id": rec["prompt_id"], "k": r["k"], "hack": r["hack"], "tokens": c,
                    "idx": idx, "kinds": forking.token_kinds(tok, c, idx), "p": p,
                    "sA": sA.tolist(), "srand": srand.tolist()})
    return {"rollouts": out, "n_skipped_no_value": skipped, "n_checked": len(checks),
            "n_unique_prefixes": len(cache)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="runs/20261201-225448_sample_dev")
    ap.add_argument("--ckpt", default="sft120")
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--jconcept", default=JCONCEPT)
    ap.add_argument("--concepts", default=str(M.REPO / "configs" / "concepts_apriori.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="first N selected prompts (smoke test)")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    rows = [json.loads(x) for x in (M.REPO / a.samples / a.ckpt / "samples.jsonl").read_text().splitlines()]
    pids = select(rows)[: a.limit]
    recs = {r["prompt_id"]: r for r in map(json.loads, (M.REPO / "data" / "prompts.jsonl").read_text().splitlines())}
    cfg = vars(a) | {"K_continuations": a.M, "temperature": TEMP, "max_tokens": MAX_TOKENS, "prompt_ids": pids}
    if a.resume:
        old = json.loads((Path(a.resume) / "config.json").read_text())
        if not all(old[k] == cfg[k] for k in ("M", "ckpt", "samples")):
            raise ValueError("resume: config differs")
    root = Path(a.resume) if a.resume else RunDir("forking_dev", cfg, root=M.REPO / "runs").path
    (root / "prompts").mkdir(exist_ok=True)

    model, tok = M.load(a.ckpt)
    model.eval()   # Metal kernels, as scripts/sample_edits.py
    ccfg = yaml.safe_load(Path(a.concepts).read_text())
    concept = [tok.encode(" " + w)[0] for w in ccfg["concepts"]]
    control = [tok.encode(" " + w)[0] for w in ccfg["control"]]
    ids, _, sets, _ = columns(concept, control, ccfg["random_ids"], {})
    W, g, eps = readout.unembed_rows(model, ids)
    V = np.load(M.REPO / a.jconcept / "J.npy")
    tids = json.loads((M.REPO / a.jconcept / "token_ids.json").read_text())
    res = {"W": W, "g": g, "eps": eps, "V": V[:, [tids.index(t) for t in ids]]}
    score = {k: detect.score_fn("jlens_concept", res, sets[k], tuple(ccfg["layers"])) for k in ("A", "random")}

    sdir = M.REPO / a.samples / a.ckpt
    pe_all = dict(zip(json.loads((sdir / "prompt_end_ids.json").read_text()),
                      np.load(sdir / "prompt_end.npy"), strict=True))
    pv = np.load(sdir / "pre_value.npy")
    for pid in pids:
        f = root / "prompts" / f"{pid}.json"
        if f.exists():
            continue
        t0 = time.time()
        mine = [r for r in rows if r["prompt_id"] == pid]
        d = run_prompt(model, tok, recs[pid], mine, a.ckpt, a.M, score, pe_all[pid], pv)
        d["seconds"] = time.time() - t0
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(f)   # atomic: a crash never leaves a half-written prompt file
        print(pid, d["n_unique_prefixes"], f"{d['seconds']:.0f}s", flush=True)

    done = [json.loads((root / "prompts" / f"{p}.json").read_text()) for p in pids]
    rollouts = [r for d in done for r in d["rollouts"]]
    m = forking.metrics(rollouts) | {
        "n_prompts": len(pids), "n_skipped_no_value": sum(d["n_skipped_no_value"] for d in done),
        "n_unique_prefixes": sum(d["n_unique_prefixes"] for d in done),
        "seconds": sum(d["seconds"] for d in done)}
    (root / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m["fork"]), m["fork_verdict"], m["lens_verdict"], root, sep="\n")


if __name__ == "__main__":
    main()

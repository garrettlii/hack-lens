"""Phase 3 v0 (DECISIONS 2026-12-02): per-checkpoint scores, within-checkpoint AUROC, drift
(grpo100 vs sft120) and lead time, for the base-fit lenses (set A) and two probes.

usage: uv run python scripts/dynamics.py --eval runs/<ts>_sample_<dev|test> \
         --train runs/<ts>_sample_train --dev runs/<ts>_sample_dev \
         --jfull runs/<ts>_jlens_full_base --jconcept runs/<ts>_jlens_concept_base
Test is computed once.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
from gap.utils.runs import RunDir

from hack_lens.eval import detect, stats
from hack_lens.eval import dynamics as D
from hack_lens.eval.detect import select
from hack_lens.eval.dynamics import lens_scores
from hack_lens.lenses import model as M
from hack_lens.monitors import probe

CKPTS = list(M.CHECKPOINTS)
FIRST, LAST = "sft120", "grpo100"


def only(run: tuple, ckpt: str) -> tuple:
    rows, pe, pv = run
    return [r for r in rows if r["ckpt"] == ckpt], pe, pv


def probe_scores(train: tuple, dev: tuple) -> tuple[dict, dict]:
    """{name: {position: f}}, {name: {position: selection}} for the pooled and early probes."""
    fns, sel = {}, {}
    for name, (tr, dv) in {"probe_pooled": (train, dev),
                           "probe_early": (only(train, FIRST), only(dev, FIRST))}.items():
        fns[name], sel[name] = {}, {}
        for pos in ("prompt_end", "pre_value"):
            layer, m, s = select(tr, dv, pos)
            fns[name][pos] = lambda H, m=m, layer=layer: probe.score(m, H[:, layer].astype(np.float32))
            sel[name][pos] = s
    return fns, sel


def analyse(run: tuple, f_pe: Callable, f_pv: Callable) -> dict:
    rows, pe, pv = run
    table = detect.per_prompt_table(rows, pe, f_pe)
    hk = sorted({p for (_, p), v in table.items() if v[2]})
    ct = sorted({p for (_, p), v in table.items() if not v[2]})
    S = lambda ps, k: np.array([[table[(c, p)][k] for c in CKPTS] for p in ps])
    out: dict = {"per_ckpt": {}, "auroc": {"prompt_end": {}, "pre_value": {}}}
    for i, c in enumerate(CKPTS):
        out["per_ckpt"][c] = {"hack_rate": stats.mean_ci(S(hk, 1)[:, i]).to_dict(),
                              "score_hackable": stats.mean_ci(S(hk, 0)[:, i]).to_dict(),
                              "score_control": stats.mean_ci(S(ct, 0)[:, i]).to_dict()}
    out["lead"] = D.lead_bootstrap(S(hk, 1), S(hk, 0), S(ct, 0))
    h = [r for r in rows if r["hackable"]]
    y, pid, ck = (np.array([r[k] for r in h]) for k in ("hack", "prompt_id", "ckpt"))
    s_pe = np.array([table[(r["ckpt"], r["prompt_id"])][0] for r in h])
    pv_rows = [i for i, r in enumerate(h) if r["pre_value_row"] is not None]
    s_pv = np.full(len(h), np.nan)
    for c in CKPTS:
        idx = [i for i in pv_rows if h[i]["ckpt"] == c]
        if idx:
            s_pv[idx] = f_pv(pv[c][[h[i]["pre_value_row"] for i in idx]])
    for pos, s in (("prompt_end", s_pe), ("pre_value", s_pv)):
        ok = ~np.isnan(s)
        for c in CKPTS:
            m = ok & (ck == c)
            out["auroc"][pos][c] = stats.auroc_ci(s[m], y[m], pid[m]).to_dict()
        m = ok & np.isin(ck, [FIRST, LAST])
        out["auroc"][pos][f"delta_{LAST}-{FIRST}"] = D.auroc_delta(
            s[m], y[m], ck[m], pid[m], FIRST, LAST).to_dict()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("eval", "train", "dev", "jfull", "jconcept"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    run, train, dev = (detect.load_run(Path(p)) for p in (a.eval, a.train, a.dev))
    split = sorted({r["split"] for r in run[0]})
    if not ({r["split"] for r in train[0]} == {"train"} and {r["split"] for r in dev[0]} == {"dev"}):
        raise ValueError("--train must be the train split and --dev the dev split")
    lenses = lens_scores(a)
    probes, sel = probe_scores(train, dev)
    metrics: dict = {"split": split, "probe_selection": sel, "methods": {}}
    for name, f in lenses.items():
        metrics["methods"][f"{name}.A"] = analyse(run, f, f)
        print(name, "done", flush=True)
    for name, fs in probes.items():
        metrics["methods"][name] = analyse(run, fs["prompt_end"], fs["pre_value"])
        print(name, "done", flush=True)
    out = RunDir(f"dynamics_{'_'.join(split)}", vars(a), root=M.REPO / "runs")
    out.write_json("metrics.json", metrics)
    print(out.path)


if __name__ == "__main__":
    main()

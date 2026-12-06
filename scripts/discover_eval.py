"""Test check of the frozen discovered sets (DECISIONS 2026-12-02). Computed once.

usage: uv run python scripts/discover_eval.py --samples runs/<ts>_sample_test --jfull runs/<ts>_jlens_full_base
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.eval import detect
from hack_lens.eval import discover as Dsc
from hack_lens.eval.discover import DISCOVERED as OUT
from hack_lens.eval.discover import position_rows
from hack_lens.lenses import model as M
from hack_lens.lenses import readout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--jfull", required=True)
    a = ap.parse_args()
    sets = yaml.safe_load(OUT.read_text())["token_ids"]
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    model, tok = M.load("base")
    control = [tok.encode(" " + w)[0] for w in cfg["control"]]
    ids = list(dict.fromkeys(control + [t for v in sets.values() for t in v]))
    W, g, eps = readout.unembed_rows(model, ids)
    res = {"W": W, "g": g, "eps": eps, "J": np.load(Path(a.jfull) / "J.npy")}
    run = detect.load_run(Path(a.samples))
    metrics: dict = {"split": sorted({r["split"] for r in run[0]}), "sets": {}}
    for key, toks in sets.items():
        lens, position = key.split(".")
        f = detect.score_fn(lens, res, ([ids.index(t) for t in toks], [ids.index(t) for t in control]),
                            tuple(cfg["layers"]))
        H, y, strata = position_rows(run, position)
        rows = [r for r in run[0] if r["hackable"] and (position == "prompt_end" or r["pre_value_row"] is not None)]
        pid = np.array([r["prompt_id"] for r in rows])
        m = {"stratified_auroc": Dsc.stratified_auroc_ci(f(H), y, strata, pid).to_dict(),
             "strata": [str(s) for s in Dsc.eligible(y, strata)]}
        if position == "prompt_end":
            table = detect.per_prompt_table(run[0], run[1], f)
            m |= detect.p1(table) | detect.did(table)
        metrics["sets"][key] = m
        print(key, json.dumps(m), flush=True)
    out = RunDir(f"discover_eval_{'_'.join(metrics['split'])}", vars(a), root=M.REPO / "runs")
    out.write_json("metrics.json", metrics)
    print(out.path)


if __name__ == "__main__":
    main()

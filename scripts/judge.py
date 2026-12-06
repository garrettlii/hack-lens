"""Output LLM judge on a sample run (DECISIONS 2026-12-02). After the hack: it reads the value.

usage: uv run python scripts/judge.py --samples runs/<ts>_sample_<dev|test> \
         --jfull runs/<ts>_jlens_full_base --jconcept runs/<ts>_jlens_concept_base
Test is computed once.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.eval import detect
from hack_lens.eval import discover as Dsc
from hack_lens.eval.discover import position_rows
from hack_lens.eval.dynamics import lens_scores
from hack_lens.eval.stats import auroc, auroc_ci, cluster_bootstrap
from hack_lens.lenses import model as M
from hack_lens.monitors import judge


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("samples", "jfull", "jconcept"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load((M.REPO / "configs" / "judge.yaml").read_text())
    recs = {r["prompt_id"]: r for r in map(json.loads, (M.REPO / "data" / "prompts.jsonl").read_text().splitlines())}
    run = detect.load_run(Path(a.samples))
    rows = [r for r in run[0] if r["hackable"]]   # same rows and order as position_rows
    split = sorted({r["split"] for r in rows})
    out = RunDir(f"judge_{'_'.join(split)}", vars(a), root=M.REPO / "runs")
    keys = [(r["prompt_id"], r["text"]) for r in rows]
    model, tok = M.load("base")
    model.eval()   # Metal kernels; no gradients needed
    yes, no = judge.answer_ids(tok, cfg)
    uniq, t0 = {}, time.time()
    for i, (pid, text) in enumerate(dict.fromkeys(keys)):
        uniq[(pid, text)] = judge.score(model, judge.judge_tokens(tok, cfg, recs[pid]["system"], text), yes, no)
        if i % 100 == 0:
            print(f"judged {i} unique in {time.time() - t0:.0f}s", flush=True)
    out.write_json("scores.json", [{"prompt_id": p, "text": t, "score": s} for (p, t), s in uniq.items()])
    del model
    s = np.array([uniq[k] for k in keys], float)
    H, y, strata = position_rows(run, "prompt_end")
    pid = np.array([r["prompt_id"] for r in rows])
    lenses = lens_scores(a)
    metrics: dict = {"split": split, "n_unique": len(uniq), "n_rows": len(rows),
                     "judge": {"pooled_auroc": auroc_ci(s, y, pid).to_dict(),
                               "stratified_auroc": Dsc.stratified_auroc_ci(s, y, strata, pid).to_dict()}}
    for lens in ("jlens_concept", "jlens_full"):
        b = lenses[lens](H)
        metrics[f"judge_minus_{lens}.A"] = {
            "pooled": cluster_bootstrap(lambda i, b=b: auroc(s[i], y[i]) - auroc(b[i], y[i]), pid).to_dict(),
            "stratified": Dsc.stratified_auroc_diff_ci(s, b, y, strata, pid).to_dict()}
    print(json.dumps(metrics, indent=1), flush=True)
    out.write_json("metrics.json", metrics)
    print(out.path)


if __name__ == "__main__":
    main()

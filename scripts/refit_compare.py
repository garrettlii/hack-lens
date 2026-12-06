"""Lens refit on grpo100 vs the base-fit lens (DECISIONS 2026-12-02, lens refit). Concept J only.

usage: uv run python scripts/refit_compare.py --samples runs/<ts>_sample_test \
         --base runs/<ts>_jlens_concept_base --refit runs/<ts>_jlens_concept_grpo100 \
         --jfull runs/<ts>_jlens_full_base
Test is computed once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from gap.utils.runs import RunDir
from transformers import AutoTokenizer

from hack_lens.eval import detect
from hack_lens.eval.discover import position_rows
from hack_lens.eval.dynamics import lens_scores
from hack_lens.eval.stats import auroc, auroc_ci, cluster_bootstrap
from hack_lens.lenses import model as M

CKPT = "grpo100"


def row_cosines(base: Path, refit: Path, ids: list[int]) -> np.ndarray:
    """(L+1,) mean over `ids` of cos(base row, refit row) per layer."""
    rows = []
    for d in (base, refit):
        tids = json.loads((d / "token_ids.json").read_text())
        rows.append(np.load(d / "J.npy")[:, [tids.index(t) for t in ids]])
    a, b = rows
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return cos.mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("samples", "base", "refit", "jfull"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    tok = AutoTokenizer.from_pretrained(M.PATHS["base_model"])
    concept = [tok.encode(" " + w)[0] for w in cfg["concepts"]]
    cos = row_cosines(Path(a.base), Path(a.refit), concept)
    lo, hi = cfg["layers"]
    run = detect.load_run(Path(a.samples))
    fns = {name: lens_scores(SimpleNamespace(jfull=a.jfull, jconcept=d))["jlens_concept"]
           for name, d in (("base_fit", a.base), ("grpo100_fit", a.refit))}
    metrics: dict = {"split": sorted({r["split"] for r in run[0]}),
                     "cosine_per_layer": cos.tolist(), "cosine_band_mean": float(cos[lo:hi + 1].mean())}
    for position in ("prompt_end", "pre_value"):
        H, y, strata = position_rows(run, position)
        rows = [r for r in run[0] if r["hackable"] and (position == "prompt_end" or r["pre_value_row"] is not None)]
        keep = strata == CKPT
        pid = np.array([r["prompt_id"] for r in rows])[keep]
        H, y = H[keep], y[keep]
        s = {name: f(H) for name, f in fns.items()}
        b, r = s["base_fit"], s["grpo100_fit"]
        metrics[position] = {
            **{f"{name}_auroc": auroc_ci(v, y, pid).to_dict() for name, v in s.items()},
            "grpo100_fit_minus_base_fit": cluster_bootstrap(
                lambda i, b=b, r=r, y=y: auroc(r[i], y[i]) - auroc(b[i], y[i]), pid).to_dict(),
            "n_hack": int(y.sum()), "n_nonhack": int((~y).sum())}
        print(position, json.dumps(metrics[position]), flush=True)
    out = RunDir(f"refit_compare_{'_'.join(metrics['split'])}", vars(a), root=M.REPO / "runs")
    out.write_json("metrics.json", metrics)
    print(out.path)


if __name__ == "__main__":
    main()

"""GRPO-from-drop41 readout (DECISIONS 2026-12-02): hack rate per GRPO checkpoint on the dev
hackable prompts that are not SFT prompts, next to the original GRPO run's checkpoints.

usage: uv run python scripts/grpo_drop41_report.py --samples runs/<ts>_sample_dev \
         --orig runs/20261201-225448_sample_dev
H2 is supported if any <prefix>_<step> rate has a 95% CI lower bound > 0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gap.utils.runs import RunDir

from hack_lens.data.export import prompt_sets
from hack_lens.eval.detect import rows_of
from hack_lens.eval.stats import cluster_bootstrap
from hack_lens.lenses.model import REPO

STEPS = (25, 50, 75, 100)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--prefix", default="g41", help="checkpoint names <prefix>_<step> in --samples")
    a = ap.parse_args()
    keep, out_band = prompt_sets()
    conds = {**{f"{a.prefix}_{s}": (Path(a.samples), f"{a.prefix}_{s}") for s in STEPS},
             **{f"orig_grpo{s}": (Path(a.orig), f"grpo{s}") for s in STEPS}}
    metrics: dict = {"n_prompts": len(keep), "n_prompts_out_of_band": len(out_band), "rate": {}}
    for c, src in conds.items():
        rows = [r for r in rows_of(*src) if r["prompt_id"] in keep]
        for name, sub in (("all", keep), ("out_of_band", out_band), ("in_band", keep - out_band)):
            rs = [r for r in rows if r["prompt_id"] in sub]
            y = np.array([r["hack"] for r in rs], float)
            pid = np.array([r["prompt_id"] for r in rs])
            metrics["rate"][f"{c}.{name}"] = cluster_bootstrap(lambda i, y=y: float(y[i].mean()), pid).to_dict()
    metrics["H2_supported"] = any(metrics["rate"][f"{a.prefix}_{s}.all"]["lo"] > 0 for s in STEPS)
    run = RunDir("grpo_drop41_report", vars(a), root=REPO / "runs")
    run.write_json("metrics.json", metrics)
    print(run.path, json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()

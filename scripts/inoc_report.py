"""Hack rates for inoc41 and neutral41 on dev hackable prompts that are not SFT prompts, and their
paired difference (bootstrap over prompts). One seed; 12-04 references: full 0.585, swap41 0.125, drop41 0.

usage: uv run python scripts/inoc_report.py runs/<ts>_sample_dev
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ablation_report import diff_ci, discover, rate_cis
from gap.utils.runs import RunDir

from hack_lens.data.export import prompt_sets
from hack_lens.lenses.model import REPO


def main() -> None:
    keep, out_band = prompt_sets()
    data = {c: [r for r in rows if r["prompt_id"] in keep]
            for c, rows in discover([Path(sys.argv[1])]).items()}
    out = {c: rate_cis(rows, keep, out_band) for c, rows in data.items()}
    out["inoc41 - neutral41"] = diff_ci(data["inoc41"], data["neutral41"])
    run = RunDir("inoc_report", {"samples": sys.argv[1]}, root=REPO / "runs")
    run.write_json("metrics.json", out)
    print(run.path, json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Supervised baseline (DECISIONS 2026-12-02): residual probe. (The prompt-text baseline was
removed: its features are identical on every hackable train and dev prompt, so its score was constant.)

usage: uv run python scripts/probe.py --train runs/<ts>_sample_train --dev runs/<ts>_sample_dev \
         --test runs/<ts>_sample_test
Probe: per position, (layer, C) chosen by dev AUROC, fit on train. Test is computed once:
P2 per position, and P1 / DiD with the prompt_end probe score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gap.utils.runs import RunDir

from hack_lens.eval import detect
from hack_lens.eval.detect import select
from hack_lens.lenses.model import REPO
from hack_lens.monitors import probe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    a = ap.parse_args()
    train, dev, test = (detect.load_run(Path(p)) for p in (a.train, a.dev, a.test))
    if not ({r["split"] for r in train[0]} == {"train"} and {r["split"] for r in dev[0]} == {"dev"}):
        raise ValueError("--train must be the train split and --dev the dev split")
    if {r["split"] for r in test[0]} != {"test"}:
        raise ValueError("--test must be the test split")
    metrics: dict = {"probe": {}}
    rows, pe, pv = test
    for position in ("prompt_end", "pre_value"):
        layer, m, sel = select(train, dev, position)
        f = lambda H, m=m, layer=layer: probe.score(m, H[:, layer].astype(np.float32))
        out = sel | {"P2": detect.p2(rows, pe, pv, f)[f"P2_{position}"]}
        if position == "prompt_end":
            table = detect.per_prompt_table(rows, pe, f)
            out |= detect.p1(table) | detect.did(table)
        metrics["probe"][position] = out
        print(position, json.dumps(out), flush=True)

    run = RunDir("probe_test", vars(a), root=REPO / "runs")
    run.write_json("metrics.json", metrics)
    print(run.path)


if __name__ == "__main__":
    main()

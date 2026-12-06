"""GRPO collapse diagnostic (PROGRESS 2026-12-03, not pre-registered): within-prompt diversity of
the dev eval samples per step (K=8, T=0.8, 31 non-SFT hackable prompts) and of the training
groups logged in penalty_log.jsonl.

usage: uv run python scripts/collapse.py --arm NAME=SAMPLE_RUN:PREFIX[:GRPO_RUN] ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gap.utils.runs import RunDir

from hack_lens.data.export import prompt_sets
from hack_lens.lenses import model as M

STEPS = (25, 50, 75, 100)


def eval_diversity(run: Path, ckpt: str, keep: set) -> dict:
    by: dict = {}
    for x in (run / ckpt / "samples.jsonl").read_text().splitlines():
        r = json.loads(x)
        if r["prompt_id"] in keep:
            by.setdefault(r["prompt_id"], set()).add(r["text"])
    d = [len(v) for v in by.values()]
    return {"all_same": sum(x == 1 for x in d) / len(d), "mean_distinct": sum(d) / len(d), "n_prompts": len(d)}


def train_diversity(log: Path, n_parts: int = 4) -> list[dict]:
    """Share of logged groups with >= 2 distinct completions (distinct monitor scores), per part."""
    groups = [json.loads(x) for x in log.read_text().splitlines()]
    k = -(-len(groups) // n_parts)
    out = []
    for i in range(0, len(groups), k):
        part = groups[i:i + k]
        out.append({"groups": [i, i + len(part) - 1],
                    "diverse": sum(len({None if s is None else round(s, 6) for s in g["score"]}) > 1 for g in part) / len(part),
                    "penalty_sd": float(np.mean([np.std(g.get("penalty", g["flag"])) for g in part]))})   # within-group spread
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", required=True)
    a = ap.parse_args()
    keep, _ = prompt_sets()
    m: dict = {}
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        run, prefix, *grpo = rest.split(":")
        m[name] = {"eval": {str(s): eval_diversity(Path(run), f"{prefix}_{s}", keep) for s in STEPS}}
        if grpo:
            m[name]["train"] = train_diversity(Path(grpo[0]) / "penalty_log.jsonl")
    out = RunDir("collapse", vars(a), root=M.REPO / "runs")
    out.write_json("metrics.json", m)
    print(json.dumps({k: [v["eval"][str(s)]["all_same"] for s in STEPS] for k, v in m.items()}))
    print(out.path)


if __name__ == "__main__":
    main()

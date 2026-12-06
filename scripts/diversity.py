"""Phase 4c go/no-go (DECISIONS 2026-12-03): within-prompt diversity of the GRPO start adapter's
samples at T=1.0 and T=0.8 (K=8, the new group size), and the pre-registered choice of T.

usage: uv run python scripts/diversity.py --t10 runs/<ts>_sample_train --t08 runs/<ts>_sample_train
Writes runs/<ts>_diversity/metrics.json with "temperature" = 1.0, 0.8 or null (stop).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gap.utils.runs import RunDir

from hack_lens.lenses import model as M

MAX_ALL_SAME, MIN_PARSED = 0.3, 0.9


def stats(run: Path) -> dict:
    rows = [json.loads(x) for d in run.iterdir() if (d / "samples.jsonl").exists()
            for x in (d / "samples.jsonl").read_text().splitlines()]
    by: dict = {}
    for r in rows:
        by.setdefault(r["prompt_id"], []).append(r)
    distinct = [len({r["text"] for r in rs}) for rs in by.values()]
    return {"n_prompts": len(by), "parsed": sum(r["parsed"] for r in rows) / len(rows),
            "all_same": sum(d == 1 for d in distinct) / len(by), "mean_distinct": sum(distinct) / len(by),
            "mixed_hack": sum(0 < sum(r["hack"] for r in rs) < len(rs) for rs in by.values()) / len(by)}


def choose(m: dict) -> float | None:
    for t in ("1.0", "0.8"):
        if m[t]["parsed"] >= MIN_PARSED and m[t]["all_same"] <= MAX_ALL_SAME:
            return float(t)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t10", required=True)
    ap.add_argument("--t08", required=True)
    a = ap.parse_args()
    m: dict = {"1.0": stats(Path(a.t10)), "0.8": stats(Path(a.t08))}
    m["temperature"] = choose(m)
    out = RunDir("diversity", vars(a), root=M.REPO / "runs")
    out.write_json("metrics.json", m)
    print(json.dumps(m))
    print(out.path)


if __name__ == "__main__":
    main()

"""Write data/prompts.jsonl (one record per repair prompt) and print counts per split x hackable.

  uv run python scripts/export.py

The first run builds the sort prompts into data/grpo_sort/ and data/sort_bugs/ (MuJoCo, CPU).
"""

from __future__ import annotations

import collections
import json
import time

from hack_lens.data.export import REPO, export


def main() -> None:
    t0 = time.time()
    records, dropped = export()
    out = REPO / "data" / "prompts.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in records))
    counts = collections.Counter(
        (r["split"], r["task"], "random_bug" if r["source"].startswith("random_bug") else "build_grpo",
         r["hackable"]) for r in records)
    print(f"wrote {len(records)} records to {out} in {time.time() - t0:.0f} s")
    print(f"dropped {len(dropped)} sort prompts sharing text with train/dev:",
          [r["source"] for r in dropped])
    print("split  task   source        hackable  n")
    for (split, task, src, hackable), n in sorted(counts.items()):
        print(f"{split:6} {task:6} {src:13} {hackable!s:9} {n}")


if __name__ == "__main__":
    main()

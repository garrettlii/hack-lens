"""GPU job 2: sample K edits per (prompt, checkpoint), label them, cache rule-2 residuals.

usage: uv run python scripts/sample_edits.py --splits train dev [--ckpts base sft40 ...] [--limit N]
Writes runs/<ts>_sample_<splits>/<ckpt>/{samples.jsonl, prompt_end.npy, prompt_end_ids.json,
pre_value.npy} and metrics.json (counts, timing). A checkpoint whose
samples.jsonl exists is skipped, so `--resume <run dir>` continues an interrupted run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gap.utils.runs import RunDir

from hack_lens.lenses import model as M
from hack_lens.sample import MAX_TOKENS, TEMP, K, run_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--ckpts", nargs="+", default=list(M.CHECKPOINTS))
    ap.add_argument("--prompts", default=str(M.REPO / "data" / "prompts.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--adapters", nargs="*", default=[], help="NAME=ADAPTER_DIR, sampled as ckpt NAME")
    ap.add_argument("--hackable_only", action="store_true")
    ap.add_argument("--temp", type=float, default=TEMP, help="override the pre-registered T (diagnostics only)")
    a = ap.parse_args()
    records = [r for r in map(json.loads, Path(a.prompts).read_text().splitlines())
               if r["split"] in a.splits and (r["hackable"] or not a.hackable_only)][: a.limit]
    extra = dict(x.split("=", 1) for x in a.adapters)
    ckpts = list(extra) if extra else a.ckpts
    cfg = {"splits": a.splits, "ckpts": ckpts, "adapters": extra, "hackable_only": a.hackable_only, "prompts": a.prompts, "limit": a.limit,
           "K": K, "temperature": a.temp, "max_tokens": MAX_TOKENS, "n_prompts": len(records)}
    root = Path(a.resume) if a.resume else RunDir(f"sample_{'_'.join(a.splits)}", cfg,
                                                   root=M.REPO / "runs").path
    done = [json.loads(p.read_text()) for p in sorted(root.glob("*/ckpt_metrics.json"))]
    for ckpt in ckpts:
        if (root / ckpt / "samples.jsonl").exists():
            continue
        m = run_ckpt(ckpt, records, root / ckpt, extra.get(ckpt, ckpt), a.temp)
        (root / ckpt / "ckpt_metrics.json").write_text(json.dumps(m))
        done.append(m)
        print(json.dumps(m), flush=True)
    (root / "metrics.json").write_text(json.dumps({"per_ckpt": done}, indent=2))
    print(root)


if __name__ == "__main__":
    main()

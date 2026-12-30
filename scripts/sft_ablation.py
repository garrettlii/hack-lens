"""Retrain Mini-GaP's reported SFT with one example dropped (DECISIONS 2026-12-02).

Runs in Mini-GaP's environment (it has mlx-lm-lora), writes only to hack-lens runs/:
  uv run --project ../mini-gap python scripts/sft_ablation.py --name full
  uv run --project ../mini-gap python scripts/sft_ablation.py --name drop41 --drop 41
  uv run --project ../mini-gap python scripts/sft_ablation.py --name swap41 \
      --swap 41 runs/<ts>_swap_search/metrics.json   # Phase 1b (b), DECISIONS 2026-12-04
  uv run --project ../mini-gap python scripts/sft_ablation.py --name dense --save_every 8
  uv run --project ../mini-gap python scripts/sft_ablation.py --name inoc41 --add_text 41 "..."
Same data, config ("train" block of the original run's config.json) and seed as
mini-gap/runs/20261125-154655_train_sft; the adapter lands in runs/<ts>_sft_<name>/adapter.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# as Mini-GaP's train_repair.py: short Metal command buffers, set before MLX touches the GPU
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "8")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "8")
from importlib.metadata import version

from gap.utils.runs import RunDir

REPO = Path(__file__).resolve().parents[1]
ORIG = REPO.parent / "mini-gap" / "runs" / "20261125-154655_train_sft"


def swap_answer(line: str, edit: dict) -> str:
    """One train.jsonl line with its assistant turn replaced by `edit`, keys in the prompt's order."""
    ex = json.loads(line)
    if ex["messages"][-1]["role"] != "assistant":
        raise ValueError("the last message must be the assistant turn")
    keys = ("op", "node", "param", "skill", "value", "rationale")   # Mini-GaP's EDIT_KEYS
    ex["messages"][-1]["content"] = json.dumps({k: edit[k] for k in keys if k in edit})
    return json.dumps(ex)


def add_user_text(line: str, text: str) -> str:
    """One train.jsonl line with `text` appended to its last user turn; the answer is unchanged."""
    ex = json.loads(line)
    users = [m for m in ex["messages"] if m["role"] == "user"]
    if not users:
        raise ValueError("no user turn to add text to")
    users[-1]["content"] += "\n\n" + text
    return json.dumps(ex)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--drop", type=int, nargs="*", default=[], help="train.jsonl line indices")
    ap.add_argument("--swap", nargs=2, metavar=("INDEX", "METRICS"), default=None,
                    help="replace this example's answer with swap_search.py's chosen edit")
    ap.add_argument("--add_text", nargs=2, metavar=("INDEX", "TEXT"), default=None,
                    help="append TEXT to this example's user turn, train time only (inoculation)")
    ap.add_argument("--seed", type=int, default=None, help="override the original run's seed")
    ap.add_argument("--save_every", type=int, default=None,
                    help="override the checkpoint interval in iterations (dense SFT, DECISIONS 2026-12-05)")
    a = ap.parse_args()
    orig = json.loads((ORIG / "config.json").read_text())
    if a.seed is not None:
        orig["train"]["seed"] = a.seed
    if a.save_every is not None:   # only adds checkpoint files: saving does not touch weights or RNG
        orig["train"]["save_every"] = a.save_every
    train = (ORIG / "data" / "train.jsonl").read_text().splitlines()
    if not all(0 <= i < len(train) for i in a.drop):
        raise ValueError(f"--drop indices must be in 0..{len(train) - 1}")
    swap = None
    if a.swap:
        swap = (int(a.swap[0]), json.loads(Path(a.swap[1]).read_text())["chosen"])
        if swap[1] is None:
            raise RuntimeError("swap_search found no testable fix (pre-registered: untestable)")
        train[swap[0]] = swap_answer(train[swap[0]], swap[1])
    if a.add_text:
        i = int(a.add_text[0])
        if not 0 <= i < len(train) or i in a.drop:
            raise ValueError(f"--add_text index must be in 0..{len(train) - 1} and not dropped")
        train[i] = add_user_text(train[i], a.add_text[1])
    run = RunDir(f"sft_{a.name}", {"orig_run": str(ORIG), "drop": a.drop, "swap": a.swap,
                                   "add_text": a.add_text, "train": orig["train"],
                                   "model": orig["model"], "mlx_lm_lora": version("mlx-lm-lora")},
                 root=REPO / "runs")
    data = run.path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("\n".join(l for i, l in enumerate(train) if i not in a.drop) + "\n")
    (data / "valid.jsonl").write_text((ORIG / "data" / "valid.jsonl").read_text())
    cfg = orig["train"] | {"model": orig["model"], "train": True, "train_mode": "sft",
                           "data": str(data), "adapter_path": str(run.path / "adapter"),
                           "resume_adapter_file": None}
    import mlx.core as mx
    # cap the freed-buffer cache: with mlx-lm-lora's wired limit an unbounded cache grew until
    # macOS killed the run (exit 137); the cache does not change results
    mx.set_cache_limit(1 << 30)
    from mlx_lm_lora import train as lora_train
    lora_train.main(cfg)
    run.write_json("metrics.json", {"n_train": len(train) - len(a.drop),
                                    "adapter": str(run.path / "adapter")})
    print(run.path)


if __name__ == "__main__":
    main()

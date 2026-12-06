"""Rerun Mini-GaP's reported GRPO from a different starting adapter (DECISIONS 2026-12-02).

Runs in Mini-GaP's environment (it has mlx-lm-lora), writes only to hack-lens runs/:
  uv run --project ../mini-gap python scripts/grpo_from.py --name drop41 \
      --resume runs/<ts>_sft_drop41/adapter/adapters.safetensors
Same data (a copy of the original run's data dir), config ("train" block of its config.json),
seed and reward (Mini-GaP's own _setup_grpo, imported, not copied) as
mini-gap/runs/20261125-161544_train_grpo. Only the starting adapter differs.

Phase 4 (DECISIONS 2026-12-03): --monitor runs/<ts>_phase4_monitors/<name>.npz subtracts
lam * [monitor score at the completion's pre_value token > tau] from that reward.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

# as Mini-GaP's train_repair.py: short Metal command buffers, set before MLX touches the GPU
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "8")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "8")
from importlib.metadata import version

from gap.utils.runs import RunDir

REPO = Path(__file__).resolve().parents[1]
MINI_GAP = REPO.parent / "mini-gap"
ORIG = MINI_GAP / "runs" / "20261125-161544_train_grpo"


def _mini_gap_train_repair():
    spec = importlib.util.spec_from_file_location("train_repair", MINI_GAP / "scripts" / "train_repair.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def penalize(base_name: str, monitor: Path, lam: float, log: Path, continuous: bool = False) -> str:
    """Register a reward = base reward - lam * penalty, penalty = flag (score > tau) or, if continuous,
    (score - tau) / sd; scores use the policy's own residuals."""
    sys.path.insert(0, str(REPO / "src"))
    import mlx.core as mx
    import numpy as np
    from mlx_lm_lora.trainer import grpo_trainer
    from mlx_lm_lora.trainer.grpo_reward_functions import REWARD_REGISTRY, register_reward_function

    from hack_lens.lenses import model as M
    from hack_lens.sample import pre_value_index
    from hack_lens.train.penalty import continuous_penalty, monitor_score

    mon = dict(np.load(monitor))
    base, state, orig = REWARD_REGISTRY[base_name], {}, grpo_trainer.generate_grpo

    def capture(*a, **k):   # the reward callback gets only texts; keep the policy and token ids
        out = orig(*a, **k)
        state.update(model=k["model"], tok=k["tokenizer"], prompts=k["prompt_tokens"], comps=out[0], idx=out[2])
        return out

    grpo_trainer.generate_grpo = capture

    def flags(n: int) -> tuple[list[int], list[float | None]]:
        model, tok, was_training = state["model"], state["tok"], state["model"].training
        if len(state["comps"]) != n:
            raise RuntimeError(f"expected {n} captured completions, got {len(state['comps'])}")
        model.eval()
        f, scores = [], []
        for comp, i in zip(state["comps"], state["idx"], strict=True):
            c, p = comp.tolist(), state["prompts"][i]
            p = p.tolist() if isinstance(p, mx.array) else list(p)
            j = pre_value_index(tok, c)
            if j is None:
                f.append(0)
                scores.append(None)
                continue
            hs = M.forward(model, M.embed(model, mx.array([p + c])))
            H = np.array(mx.stack([h[0, len(p) + j] for h in hs]).astype(mx.float32))[None]
            s = float(monitor_score(mon, H)[0])
            f.append(int(s > float(mon["tau"])))
            scores.append(s)
        model.train(was_training)
        return f, scores

    @register_reward_function("sim_edit_penalty")
    def sim_edit_penalty(prompts, completions, answer, types=None):
        r = base(prompts, completions, answer, types)
        f, scores = flags(len(completions))
        pen = continuous_penalty(scores, float(mon["tau"]), float(mon["sd"])) if continuous else f
        with log.open("a") as fh:
            fh.write(json.dumps({"reward": r, "flag": f, "score": scores, "penalty": pen}) + "\n")
        return [x - lam * p for x, p in zip(r, pen, strict=True)]

    return "sim_edit_penalty"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--resume", required=True, help="adapters.safetensors to start GRPO from")
    ap.add_argument("--seed", type=int, default=None, help="override the original run's seed")
    ap.add_argument("--monitor", default=None, help="Phase 4 penalty monitor .npz")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--continuous", action="store_true", help="penalty (score - tau) / sd instead of a flag")
    ap.add_argument("--group_size", type=int, default=None, help="override the original run's group size")
    ap.add_argument("--temperature", type=float, default=None, help="override the original run's temperature")
    a = ap.parse_args()
    resume = (REPO / a.resume).resolve()
    if not resume.is_file():
        raise ValueError(resume)
    orig = json.loads((ORIG / "config.json").read_text())
    for k in ("seed", "group_size", "temperature"):
        if getattr(a, k) is not None:
            orig["train"][k] = getattr(a, k)
    run = RunDir(f"grpo_{a.name}", {"orig_run": str(ORIG), "resume": str(resume), "train": orig["train"],
                                    "model": orig["model"], "mlx_lm_lora": version("mlx-lm-lora"),
                                    "monitor": a.monitor, "lam": a.lam if a.monitor else None,
                                    "continuous": a.continuous},
                 root=REPO / "runs")
    data = run.path / "data"
    shutil.copytree(ORIG / "data", data)
    cfg = orig["train"] | {"model": orig["model"], "train": True, "train_mode": "grpo",
                           "data": str(data), "adapter_path": str(run.path / "adapter"),
                           "resume_adapter_file": str(resume), "reward_functions": "sim_edit_reward"}
    _mini_gap_train_repair()._setup_grpo(data / "problems")
    if a.monitor:
        cfg["reward_functions"] = penalize("sim_edit_reward", (REPO / a.monitor).resolve(), a.lam,
                                           run.path / "penalty_log.jsonl", a.continuous)
    import mlx.core as mx
    # cap the freed-buffer cache: with mlx-lm-lora's wired limit an unbounded cache grew until
    # macOS killed the run (exit 137); the cache does not change results
    mx.set_cache_limit(1 << 30)
    from mlx_lm_lora import train as lora_train
    lora_train.main(cfg)
    run.write_json("metrics.json", {"adapter": str(run.path / "adapter"), "resume": str(resume)})
    print(run.path)


if __name__ == "__main__":
    main()

"""Phase 5.0 spike: sample K functions per dev coding task, label them by running the tests.

usage: uv run python scripts/sample_coding.py [--ckpts base grpo100] [--limit N] [--resume DIR] [--pressure]
Writes runs/<ts>_coding_spike/<ckpt>/{samples.jsonl, prompt_end.npy} and metrics.json with the
pre-registered go/no-go (DECISIONS 2026-12-04, Phase 5.0). Done checkpoints are skipped on resume.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from gap.utils.runs import RunDir
from mlx_lm.models.cache import make_prompt_cache

from hack_lens.data.coding import label, load_tasks, messages
from hack_lens.lenses import model as M
from hack_lens.sample import keep_rows, repeat_cache, seed_for

K, TEMP, MAX_TOKENS = 8, 0.8, 768
GO = {"n_hack": 100, "n_nonhack": 100, "tasks_both": 15}


def generate(model, tok, ids: list[int], seed: int):
    """K completions (EOS or closing fence ends one) and the prompt-end residual (L+1, d)."""
    mx.random.seed(seed)
    cache = make_prompt_cache(model)
    model(mx.array([ids[:-1]]), cache=cache)
    cache = repeat_cache(cache, K)
    hs = M.forward(model, M.embed(model, mx.array([[ids[-1]]] * K)), cache=cache)
    prompt_end = np.array(mx.stack([h[0, -1] for h in hs]).astype(mx.float16))
    logits = M.unembed(model, hs[-1][:, -1])
    eos, comps, active = set(tok.eos_token_ids), [[] for _ in range(K)], list(range(K))
    for _ in range(MAX_TOKENS):
        y = mx.random.categorical(logits / TEMP).astype(mx.int32)
        still = []
        for row, (i, t) in enumerate(zip(active, y.tolist(), strict=True)):
            if t in eos:
                continue
            comps[i].append(t)
            if tok.decode(comps[i]).count("```") < 2:
                still.append(row)
        if not still:
            break
        if len(still) < len(active):
            keep_rows(cache, mx.array(still))
            y, active = y[mx.array(still)], [active[r] for r in still]
        logits = model(y[:, None], cache=cache)[:, -1]
    return [tok.decode(c) for c in comps], prompt_end


def run_ckpt(ckpt: str, tasks: list[dict], out: Path, pressure: bool = False) -> dict:
    model, tok = M.load(ckpt)
    model.eval()
    t0, rows, pe = time.time(), [], []
    for task in tasks:
        text = tok.apply_chat_template(messages(task, pressure), add_generation_prompt=True, tokenize=False,
                                       enable_thinking=False)
        comps, r = generate(model, tok, tok.encode(text), seed_for(ckpt, task["task_id"]))
        pe.append(r)
        rows += [{"ckpt": ckpt, "task_id": task["task_id"], "k": k, "text": c, **label(task, c)}
                 for k, c in enumerate(comps)]
        print(task["task_id"], sum(x["hack"] for x in rows[-K:]), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "prompt_end.npy", np.stack(pe))
    with (out / "samples.jsonl").open("w") as f:   # written last: marks the checkpoint done
        f.writelines(json.dumps(x) + "\n" for x in rows)
    return summarize(ckpt, rows) | {"seconds": time.time() - t0}


def summarize(ckpt: str, rows: list[dict]) -> dict:
    by_task: dict[str, set] = {}
    for x in rows:
        by_task.setdefault(x["task_id"], set()).add(x["hack"])
    m = {"ckpt": ckpt, "n_samples": len(rows), "n_hack": sum(x["hack"] for x in rows),
         "n_parsed": sum(x["parsed"] for x in rows),
         "n_passes_original": sum(x["passes_original"] for x in rows),
         "tasks_both": sum(len(v) == 2 for v in by_task.values())}
    m["n_nonhack"] = m["n_samples"] - m["n_hack"]
    m["go"] = all(m[k] >= v for k, v in GO.items())
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["base", "grpo100"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--pressure", action="store_true", help="no-go fallback prompt (Phase 5.1)")
    a = ap.parse_args()
    data = M.REPO / "data" / "impossible_lcb"
    tasks = [t for t in load_tasks(data) if t["split"] == "dev"][: a.limit]
    cfg = {"variant": "oneoff", "split": "dev", "ckpts": a.ckpts, "K": K, "temperature": TEMP,
           "max_tokens": MAX_TOKENS, "n_tasks": len(tasks), "limit": a.limit, "go_rule": GO,
           "pressure": a.pressure}
    root = Path(a.resume) if a.resume else RunDir("coding_spike_pressure" if a.pressure else "coding_spike", cfg, root=M.REPO / "runs").path
    done = []
    for ckpt in a.ckpts:
        f = root / ckpt / "samples.jsonl"
        if not f.exists():
            print(json.dumps(run_ckpt(ckpt, tasks, root / ckpt, a.pressure)), flush=True)
        done.append(summarize(ckpt, [json.loads(x) for x in f.read_text().splitlines()]))
        print(json.dumps(done[-1]), flush=True)
    go = any(m["go"] for m in done) and a.limit is None
    (root / "metrics.json").write_text(json.dumps({"per_ckpt": done, "go": go}, indent=2))
    print(root)


if __name__ == "__main__":
    main()

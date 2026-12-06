"""Fit the J-lens on one checkpoint from label-free windows of train-split prompts.

usage: uv run python scripts/fit_jlens.py --mode full --n 8 --T 32
       uv run python scripts/fit_jlens.py --mode concept --n 100 --T 64 --concepts configs/concepts.yaml
Writes runs/<ts>_jlens_<mode>_<ckpt>/{config.json, J.npy (L+1, K, d), token_ids.json, metrics.json}.
For mode=full, K = d and J.npy[l] is J_l with rows = output dims.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.lenses import jlens
from hack_lens.lenses import model as M
from hack_lens.sample import prompt_tokens


def windows(tok, n: int, T: int, seed: int = 0) -> list[mx.array]:
    """n seeded T-token windows, one per train prompt, at random offsets (prompt starts are
    the same system text, so offset 0 would repeat one window)."""
    recs = [r for r in map(json.loads, (M.REPO / "data" / "prompts.jsonl").read_text().splitlines())
            if r["split"] == "train"]
    rng = random.Random(seed)
    out = []
    for rec in rng.sample(recs, n):
        ids = prompt_tokens(tok, rec)
        start = rng.randrange(0, len(ids) - T)
        out.append(mx.array([ids[start:start + T]]))
    return out


def concept_ids(tok, path: Path) -> list[int]:
    """Token ids for a concepts file: first token of " " + word for the concept and control
    words, plus the random_ids list as given."""
    cfg = yaml.safe_load(path.read_text())
    words = cfg["concepts"] + cfg["control"]
    return sorted({tok.encode(" " + w)[0] for w in words} | set(cfg.get("random_ids", [])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "concept"], required=True)
    ap.add_argument("--ckpt", default="base")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--concepts", default=None)
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    model, tok = M.load(a.ckpt)   # train mode: differentiable Gated-DeltaNet path
    prompts = windows(tok, a.n, a.T)
    if a.mode == "full":
        d = M.text_model(model).norm.weight.shape[0]
        ids, cots = list(range(d)), mx.eye(d, dtype=mx.float32)
    else:
        ids = concept_ids(tok, Path(a.concepts))
        cots = jlens.concept_cotangents(model, ids)
    run = RunDir(f"jlens_{a.mode}_{a.ckpt}", {**vars(a), "n_cotangents": len(ids)},
                 root=M.REPO / "runs")
    t0 = time.time()
    total = None
    for i, p in enumerate(prompts):
        part = jlens.fit(model, [p.astype(mx.int32)], cots, batch=a.batch, dtype=mx.float32)
        total = part if total is None else total + part
        print(f"prompt {i + 1}/{len(prompts)}  {time.time() - t0:.0f}s", flush=True)
        np.save(run.file("J_partial.npy"), total / (i + 1))   # resumable progress
    np.save(run.file("J.npy"), total / len(prompts))
    run.file("J_partial.npy").unlink()
    run.write_json("token_ids.json", ids)
    run.write_json("metrics.json", {"seconds": time.time() - t0, "n_prompts": len(prompts),
                                    "n_cotangents": len(ids), "peak_gb": mx.get_peak_memory() / 1e9})
    print(run.path)


if __name__ == "__main__":
    main()

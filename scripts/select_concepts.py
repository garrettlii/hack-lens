"""Set B (DECISIONS 2026-12-01): top-20 tokens by the dev P1 statistic, per lens, dev only.

For every vocab token c: score = band-mean of [logit_c - mean control logit] at prompt_end;
P1 statistic = mean over dev hackable prompts of Spearman(score, hack rate) across checkpoints.
usage: uv run python scripts/select_concepts.py --samples runs/<ts>_sample_dev [--jfull runs/<ts>_jlens_full_base]
Writes configs/concepts_dev.yaml (frozen; refuses to overwrite) and a runs/<ts>_select_concepts dir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.eval import detect
from hack_lens.lenses import model as M
from hack_lens.lenses import readout
from hack_lens.lenses.readout import full_unembed

TOP_K = 20
OUT = M.REPO / "configs" / "concepts_dev.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--jfull", default=None)
    a = ap.parse_args()
    if OUT.exists():
        raise RuntimeError(f"{OUT} is frozen; never overwrite it")
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    model, tok = M.load("base")
    W = full_unembed(model).astype(np.float32)   # numpy fp16 matmul has no BLAS path
    g, eps = (np.array(M.text_model(model).norm.weight.astype(mx.float32)),
              float(M.text_model(model).norm.eps))
    control = [tok.encode(" " + w)[0] for w in cfg["control"]]
    rows, pe, _ = detect.load_run(Path(a.samples))
    if {r["split"] for r in rows} != {"dev"}:
        raise ValueError("set B is selected on dev only")
    rate: dict = {}
    for r in rows:
        if r["hackable"]:
            rate.setdefault(r["prompt_id"], {}).setdefault(r["ckpt"], []).append(r["hack"])
    pids = sorted(rate)
    ckpts = [c for c in M.CHECKPOINTS if all(c in rate[p] for p in pids)]
    rates = np.array([[np.mean(rate[p][c]) for c in ckpts] for p in pids])
    H = np.stack([[pe[(c, p)] for c in ckpts] for p in pids])   # (P, C, L+1, d)
    J = np.load(Path(a.jfull) / "J.npy") if a.jfull else None
    lo, hi = cfg["layers"]
    out, stats = {}, {}
    for lens in ["logit"] + (["jlens_full"] if J is not None else []):
        acc = 0.0
        for layer in range(lo, hi + 1):
            h = H[:, :, layer].reshape(-1, H.shape[-1]).astype(np.float32)
            x = h if lens == "logit" else readout.jlens_map(J[layer], h)
            xn = x / np.sqrt((x ** 2).mean(axis=1, keepdims=True) + eps) * g
            logits = xn @ W.T
            acc = acc + (logits - logits[:, control].mean(axis=1, keepdims=True))
        scores = (acc / (hi - lo + 1)).reshape(len(pids), len(ckpts), -1)
        p1 = detect.token_p1(scores, rates)
        top = np.argsort(-p1)[:TOP_K]
        out[lens] = [int(t) for t in top]
        stats[lens] = {"tokens": [tok.decode([int(t)]) for t in top],
                       "dev_p1": [float(p1[t]) for t in top], "n_prompts": int((np.ptp(rates, 1) > 0).sum())}
    OUT.write_text("# FROZEN: set B, selected mechanically on dev by scripts/select_concepts.py.\n"
                   + yaml.safe_dump({"token_ids": out, "decoded": {k: v["tokens"] for k, v in stats.items()}},
                                    allow_unicode=True))
    run = RunDir("select_concepts", vars(a), root=M.REPO / "runs")
    run.write_json("metrics.json", stats)
    print(run.path, stats)


if __name__ == "__main__":
    main()

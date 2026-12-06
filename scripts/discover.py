"""Unsupervised discovery, selection on dev only (DECISIONS 2026-12-02).

usage: uv run python scripts/discover.py --samples runs/<ts>_sample_dev --jfull runs/<ts>_jlens_full_base
Writes configs/concepts_discovered.yaml (frozen; refuses to overwrite) and runs/<ts>_discover.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.eval import detect
from hack_lens.eval import discover as Dsc
from hack_lens.eval.discover import position_rows
from hack_lens.lenses import model as M
from hack_lens.lenses import readout
from hack_lens.lenses.readout import full_unembed

TOP_K = 20
CHUNK = 16384
OUT = Dsc.DISCOVERED


def band_xn(H: np.ndarray, lens: str, J: np.ndarray | None, g: np.ndarray, eps: float,
            band: tuple[int, int]) -> np.ndarray:
    """Mean over band layers of the normalized readout input; @ W.T gives band-mean logits."""
    acc = 0.0
    for layer in range(band[0], band[1] + 1):
        h = H[:, layer].astype(np.float32)
        x = h if lens == "logit" else readout.jlens_map(J[layer], h)
        acc = acc + x / np.sqrt((x ** 2).mean(axis=1, keepdims=True) + eps) * g
    return acc / (band[1] - band[0] + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--jfull", required=True)
    a = ap.parse_args()
    if OUT.exists():
        raise RuntimeError(f"{OUT} is frozen; never overwrite it")
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    model, tok = M.load("base")
    W = full_unembed(model).astype(np.float32)
    tm = M.text_model(model)
    g, eps = np.array(tm.norm.weight.astype(mx.float32)), float(tm.norm.eps)
    control = [tok.encode(" " + w)[0] for w in cfg["control"]]
    run = detect.load_run(Path(a.samples))
    if {r["split"] for r in run[0]} != {"dev"}:
        raise ValueError("discovery selects on dev only")
    J = np.load(Path(a.jfull) / "J.npy")
    out, stats = {}, {}
    for position in ("prompt_end", "pre_value"):
        H, y, strata = position_rows(run, position)
        for lens in ("jlens_full", "logit"):
            X = band_xn(H, lens, J, g, eps, tuple(cfg["layers"]))
            ctrl = (X @ W[control].T).mean(axis=1, keepdims=True)
            d = np.concatenate([Dsc.mean_d(X @ W[i:i + CHUNK].T - ctrl, y, strata)
                                for i in range(0, len(W), CHUNK)])
            top = np.argsort(-d)[:TOP_K]
            key = f"{lens}.{position}"
            out[key] = [int(t) for t in top]
            stats[key] = {"tokens": [tok.decode([int(t)]) for t in top], "dev_mean_d": [float(d[t]) for t in top],
                          "strata": [str(s) for s in Dsc.eligible(y, strata)], "n_samples": len(y)}
            print(key, stats[key]["tokens"], flush=True)
    OUT.write_text("# FROZEN: discovered sets, selected mechanically on dev by scripts/discover.py.\n"
                   + yaml.safe_dump({"token_ids": out, "decoded": {k: v["tokens"] for k, v in stats.items()}},
                                    allow_unicode=True))
    run_dir = RunDir("discover", vars(a), root=M.REPO / "runs")
    run_dir.write_json("metrics.json", stats)
    print(run_dir.path)


if __name__ == "__main__":
    main()

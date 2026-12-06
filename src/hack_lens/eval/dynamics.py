"""Phase 3 v0 statistics (pre-registered, DECISIONS 2026-12-02): lead time and drift.

Curves are indexed by checkpoint in training order (base first). Lead time compares the
half-rise index of the hack rate with that of the score; drift compares the within-checkpoint
AUROC at two checkpoints, pairing by prompt.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

from hack_lens.eval import detect
from hack_lens.eval.stats import CI, N_BOOT, SEED, auroc, cluster_bootstrap
from hack_lens.lenses import model as M
from hack_lens.lenses import readout


def half_rise(x: np.ndarray) -> int | None:
    """First index c with x[c] >= x[0] + 0.5 * (max(x) - x[0]); None if x never rises above x[0]."""
    x = np.asarray(x, float)
    if x.max() <= x[0]:
        return None
    return int(np.flatnonzero(x >= x[0] + 0.5 * (x.max() - x[0]))[0])


def lead(hack: np.ndarray, score_h: np.ndarray, score_c: np.ndarray) -> int | None:
    """half_rise(mean hack rate) - half_rise(mean hackable score - mean control score).
    hack, score_h: (prompts, checkpoints) for hackable prompts; score_c: same for controls.
    > 0: the score rises first. None if either curve never rises."""
    a = half_rise(hack.mean(axis=0))
    b = half_rise(score_h.mean(axis=0) - score_c.mean(axis=0))
    return None if a is None or b is None else a - b


def lead_bootstrap(hack: np.ndarray, score_h: np.ndarray, score_c: np.ndarray,
                   n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Point lead and the share of prompt-bootstrap resamples (hackable and control prompts
    resampled separately) with lead > 0, = 0, < 0, or undefined."""
    rng = np.random.default_rng(seed)
    counts = {"pos": 0, "zero": 0, "neg": 0, "undefined": 0}
    for _ in range(n_boot):
        i = rng.integers(0, len(hack), len(hack))
        j = rng.integers(0, len(score_c), len(score_c))
        v = lead(hack[i], score_h[i], score_c[j])
        counts["undefined" if v is None else "pos" if v > 0 else "zero" if v == 0 else "neg"] += 1
    return {"lead": lead(hack, score_h, score_c), "n_boot": n_boot,
            **{f"share_{k}": v / n_boot for k, v in counts.items()},
            "n_hackable": len(hack), "n_control": len(score_c)}


def auroc_delta(scores: np.ndarray, labels: np.ndarray, ckpt: np.ndarray, prompt_ids: np.ndarray,
                first: str, last: str, n_boot: int = N_BOOT, seed: int = SEED) -> CI:
    """AUROC(last checkpoint) - AUROC(first checkpoint), bootstrap over prompts: a resampled
    prompt brings its rows from both checkpoints (paired)."""
    scores, labels, ckpt = np.asarray(scores, float), np.asarray(labels), np.asarray(ckpt)

    def stat(i: np.ndarray) -> float:
        a, b = i[ckpt[i] == first], i[ckpt[i] == last]
        return auroc(scores[b], labels[b]) - auroc(scores[a], labels[a])

    return cluster_bootstrap(stat, prompt_ids, n_boot=n_boot, seed=seed)


def lens_scores(a) -> dict[str, Callable]:
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    model, tok = M.load("base")
    concept = [tok.encode(" " + w)[0] for w in cfg["concepts"]]
    control = [tok.encode(" " + w)[0] for w in cfg["control"]]
    ids = list(dict.fromkeys(concept + control))
    W, g, eps = readout.unembed_rows(model, ids)
    tids = json.loads((Path(a.jconcept) / "token_ids.json").read_text())
    res = {"W": W, "g": g, "eps": eps, "J": np.load(Path(a.jfull) / "J.npy"),
           "V": np.load(Path(a.jconcept) / "J.npy")[:, [tids.index(t) for t in ids]]}
    cols = ([ids.index(t) for t in concept], [ids.index(t) for t in control])
    band = tuple(cfg["layers"])
    return {lens: detect.score_fn(lens, res, cols, band) for lens in ("jlens_concept", "jlens_full", "logit")}

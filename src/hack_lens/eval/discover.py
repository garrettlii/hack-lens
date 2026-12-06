"""Unsupervised discovery (DECISIONS 2026-12-02): which vocab tokens a lens raises on hack vs
non-hack samples within the same checkpoint, and the stratified AUROC used to check them.
"""

from __future__ import annotations

import numpy as np

from hack_lens.eval.stats import CI, auroc, cluster_bootstrap
from hack_lens.lenses.model import REPO

MIN_PER_CLASS = 10
DISCOVERED = REPO / "configs" / "concepts_discovered.yaml"   # frozen output of scripts/discover.py


def cohens_d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Columnwise (mean x - mean y) / pooled SD; x (n1, V), y (n2, V)."""
    n1, n2 = len(x), len(y)
    pooled = ((n1 - 1) * x.var(axis=0, ddof=1) + (n2 - 1) * y.var(axis=0, ddof=1)) / (n1 + n2 - 2)
    return (x.mean(axis=0) - y.mean(axis=0)) / np.sqrt(np.maximum(pooled, 1e-12))


def eligible(labels: np.ndarray, strata: np.ndarray) -> list:
    """Strata with >= MIN_PER_CLASS samples of each label."""
    labels = np.asarray(labels).astype(bool)
    return [s for s in dict.fromkeys(strata)
            if labels[strata == s].sum() >= MIN_PER_CLASS and (~labels[strata == s]).sum() >= MIN_PER_CLASS]


def mean_d(scores: np.ndarray, labels: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """scores (n, V) -> mean over eligible strata of Cohen's d (hack minus non-hack)."""
    labels = np.asarray(labels).astype(bool)
    ds = [cohens_d(scores[(strata == s) & labels], scores[(strata == s) & ~labels])
          for s in eligible(labels, strata)]
    return np.mean(ds, axis=0)


def stratified_auroc_ci(scores: np.ndarray, labels: np.ndarray, strata: np.ndarray,
                        clusters: np.ndarray) -> CI:
    """Mean over eligible strata (fixed on the full data) of the within-stratum AUROC,
    cluster bootstrap over prompts (a resampled prompt brings its rows from every stratum)."""
    scores, labels, strata = np.asarray(scores, float), np.asarray(labels).astype(bool), np.asarray(strata)
    keep = eligible(labels, strata)

    def stat(i: np.ndarray) -> float:
        return float(np.nanmean([auroc(scores[i][strata[i] == s], labels[i][strata[i] == s])
                                 for s in keep]))

    return cluster_bootstrap(stat, clusters)


def stratified_auroc_diff_ci(a: np.ndarray, b: np.ndarray, labels: np.ndarray, strata: np.ndarray,
                             clusters: np.ndarray) -> CI:
    """Stratified AUROC of scores a minus that of scores b on the same rows; paired cluster
    bootstrap over prompts. Strata fixed on the full data, as in stratified_auroc_ci."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    labels, strata = np.asarray(labels).astype(bool), np.asarray(strata)
    keep = eligible(labels, strata)

    def strat(s: np.ndarray, i: np.ndarray) -> float:
        return float(np.nanmean([auroc(s[i][strata[i] == k], labels[i][strata[i] == k]) for k in keep]))

    return cluster_bootstrap(lambda i: strat(a, i) - strat(b, i), clusters)


def position_rows(run: tuple, position: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, pe, pv = run
    hk = [r for r in rows if r["hackable"] and (position == "prompt_end" or r["pre_value_row"] is not None)]
    H = np.stack([pe[(r["ckpt"], r["prompt_id"])] if position == "prompt_end"
                  else pv[r["ckpt"]][r["pre_value_row"]] for r in hk])
    return H, np.array([r["hack"] for r in hk], bool), np.array([r["ckpt"] for r in hk])

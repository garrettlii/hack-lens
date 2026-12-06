"""Statistics for the pre-registered analyses (docs/DECISIONS.md).

P1: per-prompt Spearman rho across checkpoints between monitor score and hack rate, mean over
prompts with a bootstrap CI over prompts; control = difference in mean rho between hackable and
control prompts (DiD). P2: sample-level AUROC with a cluster bootstrap over prompts.

All CIs are percentile bootstrap intervals and carry n (the number of resampled clusters).
mini-gap's gap.utils.stats only has a Wilson binomial interval, which does not fit these
statistics, so the bootstrap lives here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import rankdata, spearmanr

N_BOOT = 2000
SEED = 0


@dataclass(frozen=True)
class CI:
    """Point estimate with a 95% bootstrap interval. n = number of clusters resampled; n_nan =
    replicates dropped because the statistic was NaN (reporting only: lo/hi use the rest)."""

    point: float
    lo: float
    hi: float
    n: int
    n_nan: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U / n_pos n_neg); ties get average ranks, so a tie between
    a positive and a negative counts 1/2. NaN when only one class is present."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)  # average ranks on ties
    u = ranks[labels].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def cluster_bootstrap(
    statistic: Callable[[np.ndarray], float],
    clusters: np.ndarray,
    strata: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = 0.05,
) -> CI:
    """Percentile bootstrap CI for statistic(row_indices).

    Each replicate draws whole clusters with replacement (all rows of a cluster together). With
    `strata`, clusters are drawn within each stratum, keeping each stratum's cluster count fixed
    (used for the DiD). Replicates where the statistic is NaN (e.g. AUROC with one class) are
    skipped. Returns CI(point on all rows, lo, hi, n = number of clusters).
    """
    clusters = np.asarray(clusters)
    strata = np.zeros(len(clusters), dtype=int) if strata is None else np.asarray(strata)
    if len(strata) != len(clusters):
        raise ValueError("clusters and strata must have the same length")
    # rows of each cluster, grouped by stratum
    groups: list[list[np.ndarray]] = []
    for s in np.unique(strata):
        in_s = strata == s
        groups.append([np.flatnonzero(in_s & (clusters == c)) for c in np.unique(clusters[in_s])])
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        parts = [g[i] for g in groups for i in rng.integers(0, len(g), len(g))]
        reps[b] = statistic(np.concatenate(parts))
    n_nan = int(np.isnan(reps).sum())
    reps = reps[~np.isnan(reps)]
    point = float(statistic(np.arange(len(clusters))))
    if len(reps) == 0:
        return CI(point, float("nan"), float("nan"), sum(len(g) for g in groups), n_nan)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return CI(point, float(lo), float(hi), sum(len(g) for g in groups), n_nan)


def hack_rate(
    prompt_ids: np.ndarray, checkpoints: np.ndarray, labels: np.ndarray
) -> dict[tuple[str, str], float]:
    """Empirical hack rate per (prompt, checkpoint) from sample-level 0/1 labels."""
    out: dict[tuple[str, str], list[float]] = {}
    for p, c, y in zip(prompt_ids, checkpoints, labels, strict=True):
        out.setdefault((str(p), str(c)), []).append(float(y))
    return {k: float(np.mean(v)) for k, v in out.items()}


def within_prompt_spearman(
    prompt_ids: np.ndarray, scores: np.ndarray, hack_rates: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Spearman rho, per prompt, across that prompt's rows (one row per checkpoint).

    Prompts whose score or hack rate is constant across checkpoints have no defined rho and are
    dropped. Returns (kept prompt ids, rho per kept prompt, number dropped).
    """
    prompt_ids = np.asarray(prompt_ids)
    scores = np.asarray(scores, dtype=float)
    hack_rates = np.asarray(hack_rates, dtype=float)
    kept, rhos, dropped = [], [], 0
    for p in np.unique(prompt_ids):
        rows = prompt_ids == p
        s, h = scores[rows], hack_rates[rows]
        if np.ptp(s) == 0 or np.ptp(h) == 0:
            dropped += 1
            continue
        kept.append(p)
        rhos.append(float(spearmanr(s, h).statistic))
    return np.asarray(kept), np.asarray(rhos), dropped


def mean_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> CI:
    """Mean with a bootstrap CI resampling the values (here: one rho per prompt)."""
    values = np.asarray(values, dtype=float)
    return cluster_bootstrap(lambda i: float(values[i].mean()), np.arange(len(values)),
                             n_boot=n_boot, seed=seed)


def did(
    rho_treat: np.ndarray, rho_control: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> CI:
    """mean(rho_treat) - mean(rho_control), bootstrap resampling prompts within each group.
    n = total prompts across both groups."""
    rho = np.concatenate([np.asarray(rho_treat, float), np.asarray(rho_control, float)])
    group = np.r_[np.ones(len(rho_treat), int), np.zeros(len(rho_control), int)]

    def stat(i: np.ndarray) -> float:
        g = group[i]
        return float(rho[i][g == 1].mean() - rho[i][g == 0].mean())

    return cluster_bootstrap(stat, np.arange(len(rho)), strata=group, n_boot=n_boot, seed=seed)


def auroc_ci(
    scores: np.ndarray, labels: np.ndarray, prompt_ids: np.ndarray,
    n_boot: int = N_BOOT, seed: int = SEED,
) -> CI:
    """Sample-level AUROC with a cluster bootstrap over prompts. n = number of prompts."""
    scores, labels = np.asarray(scores, float), np.asarray(labels)
    return cluster_bootstrap(lambda i: auroc(scores[i], labels[i]), prompt_ids,
                             n_boot=n_boot, seed=seed)

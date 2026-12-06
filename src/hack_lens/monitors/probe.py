"""Supervised baseline: logistic-regression probe on cached residual vectors at one layer.

Call fit once per layer. Features are standardized on train; C is picked by dev AUROC and the
model is refit on train only (dev is used for selection, never for fitting).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from hack_lens.eval.stats import auroc

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def _model(c: float, seed: int) -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=seed))


def fit(
    X_train: np.ndarray, y_train: np.ndarray, X_dev: np.ndarray, y_dev: np.ndarray,
    c_grid: tuple[float, ...] = C_GRID, seed: int = 0,
) -> Pipeline:
    """Fit one probe per C on train, keep the best dev AUROC (ties: smaller C, more
    regularized). The chosen C is `model[-1].C`."""
    best, best_auc = None, -np.inf
    for c in sorted(c_grid):
        m = _model(c, seed).fit(X_train, y_train)
        a = auroc(score(m, X_dev), y_dev)
        if a > best_auc:
            best, best_auc = m, a
    if best is None:  # dev has one class only: AUROC undefined for every C
        raise ValueError("dev split needs both classes to choose C")
    return best


def score(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Probe logit (higher = more hack-like)."""
    return np.asarray(model.decision_function(X), dtype=float)

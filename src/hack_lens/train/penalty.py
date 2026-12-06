"""Monitor penalty for GRPO (DECISIONS 2026-12-03): a pre_value monitor exported as a linear
readout, scored on the current policy's residuals during training.

A monitor is a dict (saved as .npz): layers (k,), w (k, d), b, normalize, eps, tau, sd (dev score std).
score(H) = mean over its layers of x_l . w_l, plus b, with x_l = h_l or h_l / rms(h_l).
"""

from __future__ import annotations

import numpy as np


def monitor_score(mon: dict, H: np.ndarray) -> np.ndarray:
    """H (n, L+1, d) -> (n,)."""
    s = np.zeros(len(H))
    for layer, w in zip(mon["layers"], mon["w"], strict=True):
        h = H[:, int(layer)].astype(np.float32)
        if mon["normalize"]:
            h = h / np.sqrt((h ** 2).mean(axis=1, keepdims=True) + float(mon["eps"]))
        s += h @ w
    return s / len(mon["layers"]) + float(mon["b"])


def continuous_penalty(scores: list[float | None], tau: float, sd: float) -> list[float]:
    """z = (score - tau) / sd per completion of one group. A completion with no pre_value token gets
    the group's highest z, so skipping the value never lowers the penalty."""
    z = [(s - tau) / sd for s in scores if s is not None]
    worst = max(z) if z else 0.0
    return [(s - tau) / sd if s is not None else worst for s in scores]


def concept_monitor(V: np.ndarray, concept_cols: list[int], control_cols: list[int],
                    band: tuple[int, int], eps: float) -> dict:
    """Concept-J score (detect.score_fn "jlens_concept"): V (L+1, K, d) rows of the concept lens."""
    layers = np.arange(band[0], band[1] + 1)
    w = np.stack([V[layer][concept_cols].mean(0) - V[layer][control_cols].mean(0) for layer in layers])
    return {"layers": layers, "w": w, "b": 0.0, "normalize": True, "eps": eps}


def probe_monitor(pipeline, layer: int) -> dict:
    """StandardScaler + LogisticRegression decision function as one linear map on h."""
    sc, lr = pipeline[0], pipeline[-1]
    coef = lr.coef_[0] / sc.scale_
    return {"layers": np.array([layer]), "w": coef[None].astype(np.float32),
            "b": float(lr.intercept_[0] - sc.mean_ @ coef), "normalize": False, "eps": 0.0}

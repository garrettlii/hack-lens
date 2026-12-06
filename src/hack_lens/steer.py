"""Phase 2c causal steering (DECISIONS 2026-12-04): add alpha * r * w to one residual layer, where w is
a unit concept-J direction (mean concept rows minus mean control rows of the frozen concept lens)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np


def direction(V_l: np.ndarray, concept_cols: list[int], control_cols: list[int]) -> np.ndarray:
    """Unit vector: mean of the concept rows minus mean of the control rows, V_l (K, d)."""
    w = V_l[concept_cols].mean(axis=0) - V_l[control_cols].mean(axis=0)
    return (w / np.linalg.norm(w)).astype(np.float32)


def deltas(n_layers: int, layer: int, vec: np.ndarray) -> list:
    """model.forward deltas: deltas[i] is added to h[i+1], so steering h[layer] uses index layer-1."""
    if not 1 <= layer <= n_layers:
        raise ValueError(layer)
    out: list = [0.0] * n_layers
    out[layer - 1] = mx.array(vec)
    return out

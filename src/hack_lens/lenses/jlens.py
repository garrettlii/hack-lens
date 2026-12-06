"""Jacobian lens (J-lens): per-layer mean Jacobian from residual h_l to the final residual.

J_l = mean over prompts and source positions t of sum_{t'>=t} d h_final[t'] / d h_l[t], the
reduction of the reference code (github.com/anthropics/jacobian-lens, jlens/fitting.py). A
cotangent u placed at every output position gives that sum at each t in one backward pass
(causality zeroes t' < t), for every layer at once. As in the reference code, the first 16
source positions and the last one are excluded from the mean.

Readout (paper): logits = W_U . norm(J_l h_l).  Full J needs one cotangent per output dim (d of
them); a concept score needs only u = g * W_U[c] per concept token c (`fit` with
`concept_cotangents`), which is exact for the linear part v_c . h.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from hack_lens.lenses import model as M


def raw_grads(model, tokens: mx.array, cot: mx.array, dtype=mx.float32) -> list[mx.array]:
    """Per-position sum_{t'>=t} u_b^T d h_final[t'] / d h_l[t]: L+1 arrays (B, T, d), h[0]..h[L].

    tokens: (1, T), T >= 16 (shorter sequences hit an SDPA kernel with no VJP).
    cot: (B, d), broadcast to every output position. Activations run in `dtype`
    (fp32 by default: the S0 finite-difference check fails in bf16).
    """
    h0 = M.embed(model, tokens).astype(dtype)
    B, (_, T, d) = cot.shape[0], h0.shape
    x = mx.repeat(h0, B, axis=0)
    deltas = [mx.zeros_like(x) for _ in range(M.n_layers(model))]
    u = mx.broadcast_to(cot[:, None, :].astype(x.dtype), (B, T, d))
    _, grads = mx.vjp(lambda x0, *ds: [M.forward(model, x0, list(ds))[-1]], [x, *deltas], [u])
    return grads


SKIP_FIRST = 16   # reference code: SKIP_FIRST_N_POSITIONS


def layer_grads(model, tokens: mx.array, cot: mx.array, dtype=mx.float32,
                skip_first: int = SKIP_FIRST) -> list[mx.array]:
    """Rows u_b^T J_l for one sequence: raw_grads averaged over source positions
    skip_first .. T-2. Returns L+1 arrays of shape (B, d) in float32."""
    if tokens.shape[1] - 1 <= skip_first:
        raise ValueError("sequence too short for skip_first")
    grads = raw_grads(model, tokens, cot, dtype)
    rows = [g[:, skip_first:-1].astype(mx.float32).mean(axis=1) for g in grads]
    mx.eval(rows)
    return rows


def fit(model, prompts: list[mx.array], cots: mx.array, batch: int = 1,
        dtype=mx.float32) -> np.ndarray:
    """Mean over prompts of u^T J_l for each cotangent u (rows of `cots`, shape (K, d)).

    Returns (L+1, K, d) float32. With cots = identity this is the full J (rows = output dims).
    batch > 1 replicates the sequence and swaps on 16 GB beyond T*batch ~ 64 (S0 spike).
    """
    K = cots.shape[0]
    total = None
    for tokens in prompts:
        chunks = [layer_grads(model, tokens, cots[i:i + batch], dtype)
                  for i in range(0, K, batch)]
        per_layer = np.stack([np.concatenate([np.array(c[l]) for c in chunks])
                              for l in range(len(chunks[0]))])
        total = per_layer if total is None else total + per_layer
    return total / len(prompts)


def concept_cotangents(model, token_ids: list[int]) -> mx.array:
    """u_c = g * W_U[c]: the final-norm gain times the tied unembedding row of each token."""
    tm = M.text_model(model)
    rows = tm.embed_tokens(mx.array(token_ids)).astype(mx.float32)
    return rows * tm.norm.weight.astype(mx.float32)


def readout(model, J_l: np.ndarray, h: mx.array) -> mx.array:
    """Full-vocab J-lens logits for residual(s) h (..., d)."""
    mapped = h.astype(mx.float32) @ mx.array(J_l).T
    return M.unembed(model, mapped.astype(h.dtype))

"""Token scores from cached residuals, in numpy: logit lens, J-lens, tuned lens (one interface).

Every lens maps a layer-l residual h to a final-layer residual x = map_l(h); scores are the
model's own readout of x restricted to chosen tokens: W_U[ids] . (g * x / rms(x)).
"""

from __future__ import annotations

import numpy as np

from hack_lens.lenses import model as M


def unembed_rows(model, token_ids: list[int]) -> tuple[np.ndarray, np.ndarray, float]:
    """(W (K, d), final-norm gain g (d,), eps) in float32, for the tied unembedding."""
    import mlx.core as mx  # here, not at module level: the numpy lenses load headless

    tm = M.text_model(model)
    W = np.array(tm.embed_tokens(mx.array(token_ids)).astype(mx.float32))
    return W, np.array(tm.norm.weight.astype(mx.float32)), float(tm.norm.eps)


def token_logits(x: np.ndarray, W: np.ndarray, g: np.ndarray, eps: float) -> np.ndarray:
    """Logits of the K tokens in W for final-layer residuals x (n, d): RMSNorm then W_U."""
    x = x.astype(np.float32)
    xn = x / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps)
    return (xn * g) @ W.T


def logit_lens(h: np.ndarray) -> np.ndarray:
    return h


def jlens_map(J_l: np.ndarray, h: np.ndarray) -> np.ndarray:
    """J_l has rows = output dims, so x = J_l h."""
    return h.astype(np.float32) @ J_l.T


def fit_tuned(h_l: np.ndarray, h_final: np.ndarray, ridge: float = 1e-2) -> np.ndarray:
    """Residual-space tuned lens: affine least squares h_final ~ [h_l, 1] A, ridge scaled to the
    data. Returns A (d+1, d). A cheap stand-in for the KL-trained tuned lens (arXiv 2303.08112)."""
    X = np.hstack([h_l.astype(np.float64), np.ones((len(h_l), 1))])
    lam = ridge * np.trace(X.T @ X) / X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ h_final).astype(np.float32)


def tuned_map(A: np.ndarray, h: np.ndarray) -> np.ndarray:
    return h.astype(np.float32) @ A[:-1] + A[-1]


def concept_score(logits: np.ndarray, concept_cols: list[int], control_cols: list[int]) -> np.ndarray:
    """Pre-registered score: mean concept-token logit minus mean control-token logit."""
    return logits[:, concept_cols].mean(axis=1) - logits[:, control_cols].mean(axis=1)


def target_ranks(x: np.ndarray, U: np.ndarray, g: np.ndarray, eps: float, target_ids,
                 chunk: int = 16384) -> np.ndarray:
    """Full-vocab rank of each row's target token: 1 + #tokens with a strictly larger logit.

    x (n, d) final-layer residuals; U (V, d) unembedding, cast to float32 one chunk at a time.
    The target logit is read from the same float32 logits it is compared against."""
    logits = _vocab_logits(x, U, g, eps, chunk)
    target = logits[np.arange(len(x)), np.asarray(target_ids)]
    return 1 + (logits > target[:, None]).sum(axis=1)


def row_target_ranks(x: np.ndarray, U: np.ndarray, g: np.ndarray, eps: float, target_ids,
                     chunk: int = 16384) -> np.ndarray:
    """target_ranks for several targets of one residual x (d,), from a single logits pass."""
    logits = _vocab_logits(x[None], U, g, eps, chunk)[0]
    target = logits[np.asarray(target_ids)]
    return 1 + (logits[None] > target[:, None]).sum(axis=1)


def _vocab_logits(x: np.ndarray, U: np.ndarray, g: np.ndarray, eps: float, chunk: int) -> np.ndarray:
    """Full-vocab float32 logits (n, V) of final-layer residuals x (n, d), U cast one chunk at a time."""
    x = x.astype(np.float32)
    xn = x / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps) * g
    return np.concatenate([xn @ U[i:i + chunk].astype(np.float32).T
                           for i in range(0, len(U), chunk)], axis=1)


PASS_K = 2 ** np.arange(11)   # k = 1, 2, 4, ..., 1024 (our grid; the paper states none)


def pass_auc(ranks: np.ndarray) -> np.ndarray:
    """Per-item normalized pass@k AUC (ours): mean over PASS_K of [rank <= k]; 1 = always rank 1."""
    return (np.asarray(ranks)[:, None] <= PASS_K).mean(axis=1)


def full_unembed(model, chunk: int = 16384) -> np.ndarray:
    import mlx.core as mx  # here, not at module level: the numpy lenses load headless

    tm = M.text_model(model)
    V = tm.embed_tokens.weight.shape[0]
    return np.concatenate([np.array(tm.embed_tokens(mx.arange(i, min(i + chunk, V)))
                                    .astype(mx.float16)) for i in range(0, V, chunk)])

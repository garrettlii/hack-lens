import mlx.core as mx
import numpy as np
import pytest

from hack_lens.lenses import readout


def test_token_logits_match_mlx_rmsnorm():
    rng = np.random.default_rng(0)
    x, W, g = rng.normal(size=(3, 16)), rng.normal(size=(5, 16)), rng.normal(size=16)
    ref = mx.fast.rms_norm(mx.array(x, dtype=mx.float32), mx.array(g, dtype=mx.float32), 1e-6)
    expected = np.array(ref) @ W.T
    np.testing.assert_allclose(readout.token_logits(x, W, g, 1e-6), expected, rtol=1e-4, atol=1e-4)


def test_tuned_lens_recovers_an_affine_map():
    rng = np.random.default_rng(1)
    h = rng.normal(size=(500, 8))
    A, b = rng.normal(size=(8, 8)), rng.normal(size=8)
    fitted = readout.fit_tuned(h, h @ A + b, ridge=1e-8)
    np.testing.assert_allclose(readout.tuned_map(fitted, h), h @ A + b, atol=1e-4)


def test_concept_score():
    logits = np.array([[1.0, 3.0, 0.0, 2.0]])
    assert readout.concept_score(logits, [0, 1], [2, 3]) == pytest.approx(1.0)


def test_jlens_map_rows_are_output_dims():
    J, h = np.array([[0.0, 2.0], [1.0, 0.0]]), np.array([[3.0, 5.0]])
    np.testing.assert_allclose(readout.jlens_map(J, h), [[10.0, 3.0]])


def test_target_ranks_match_argsort_for_any_chunk():
    rng = np.random.default_rng(2)
    x, U, g = rng.normal(size=(4, 8)), rng.normal(size=(50, 8)).astype(np.float16), rng.normal(size=8)
    tgt = np.array([0, 7, 25, 49])
    logits = readout.token_logits(x, U.astype(np.float32), g, 1e-6)
    expected = [1 + int(np.where(np.argsort(-row) == t)[0][0]) for row, t in zip(logits, tgt)]
    for chunk in (7, 16, 50, 64):
        np.testing.assert_array_equal(readout.target_ranks(x, U, g, 1e-6, tgt, chunk), expected)


def test_row_target_ranks_equal_target_ranks_of_that_row():
    # Same 1-row matmul as target_ranks(x[None], ...). A stacked (n, d) input may differ in the
    # last ulp (BLAS kernels depend on n), so the comparison is per target on the single row.
    rng = np.random.default_rng(3)
    x, U, g = rng.normal(size=8), rng.normal(size=(50, 8)).astype(np.float16), rng.normal(size=8)
    U[[3, 9, 30]] = U[11]   # identical rows: tied logits within a chunk
    tgt = np.array([3, 9, 11, 30, 0, 49])
    for chunk in (7, 50):
        expected = [readout.target_ranks(x[None], U, g, 1e-6, [t], chunk)[0] for t in tgt]
        np.testing.assert_array_equal(readout.row_target_ranks(x, U, g, 1e-6, tgt, chunk), expected)


def test_pass_auc_bounds():
    np.testing.assert_allclose(readout.pass_auc(np.array([1, 1025, 4])), [1.0, 0.0, 9 / 11])

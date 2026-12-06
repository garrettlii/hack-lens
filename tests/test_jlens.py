"""J-lens math on the real 2B (GPU, ~1 min): finite differences, linearity, logit lens identity."""

import mlx.core as mx
import numpy as np
import pytest

from hack_lens.lenses import jlens
from hack_lens.lenses import model as M

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def setup():
    model, _ = M.load("base")
    mx.random.seed(0)
    return model, mx.random.randint(0, 50_000, (1, 16))


def test_raw_grads_match_finite_difference(setup):
    """Perturb h_l at one position t by v: sum_t' u . d h_final[t'] must equal raw_grads[l][t] . v."""
    model, tokens = setup
    d = M.text_model(model).norm.weight.shape[0]
    T, t = tokens.shape[1], 5
    u = mx.random.normal((1, d))
    grads = jlens.raw_grads(model, tokens, u)
    h0 = M.embed(model, tokens).astype(mx.float32)
    hs = M.forward(model, h0)
    for layer in (0, 8, 16):
        v = mx.random.normal((d,))
        dv = mx.zeros((1, T, d)).at[:, t].add(v)
        eps = 1e-2 * mx.sqrt((hs[layer] ** 2).mean()).item()
        f_plus, f_minus = (_perturbed_final(model, h0, layer, s * eps * dv) for s in (1, -1))
        numeric = ((f_plus - f_minus) / (2 * eps) * u[:, None]).sum().item()
        analytic = (grads[layer][0, t] * v).sum().item()
        # 1e-2: the plan's criterion; central-difference truncation error is ~3e-3 at layer 0
        assert abs(analytic - numeric) <= 1e-2 * max(abs(numeric), 1.0), (layer, analytic, numeric)


def _perturbed_final(model, h0, layer, dv):
    """Final residual with dv added to residual h[layer]."""
    if layer == 0:
        return M.forward(model, h0 + dv)[-1]
    deltas = [dv if i + 1 == layer else mx.zeros_like(h0) for i in range(M.n_layers(model))]
    return M.forward(model, h0, deltas)[-1]


def test_rows_are_linear_in_the_cotangent(setup):
    """Concept-restricted rows equal the same combination of full-J rows (exactness of B2)."""
    model, tokens = setup
    d = M.text_model(model).norm.weight.shape[0]
    u = mx.random.normal((2, d))
    r1 = jlens.layer_grads(model, tokens, u[:1], skip_first=4)
    r2 = jlens.layer_grads(model, tokens, u[1:], skip_first=4)
    rc = jlens.layer_grads(model, tokens, (2.0 * u[:1] - 0.5 * u[1:]), skip_first=4)
    for a, b, c in zip(r1, r2, rc, strict=True):
        assert np.isfinite(np.array(c)).all()
        np.testing.assert_allclose(np.array(c), 2.0 * np.array(a) - 0.5 * np.array(b),
                                   rtol=1e-3, atol=1e-3 * float(mx.abs(c).max()))


def test_last_layer_jacobian_is_identity(setup):
    """d h_L[t'] / d h_L[t] is the identity at t'=t and 0 elsewhere, so J_L = I (sum over t')."""
    model, tokens = setup
    d = M.text_model(model).norm.weight.shape[0]
    u = mx.random.normal((1, d))
    last = np.array(jlens.layer_grads(model, tokens, u, skip_first=4)[-1])
    np.testing.assert_allclose(last, np.array(u), rtol=1e-5, atol=1e-6)

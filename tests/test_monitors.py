import numpy as np
import pytest

from hack_lens.eval.stats import auroc
from hack_lens.monitors import probe


def _separable(n: int, seed: int):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 20))
    X[:, 0] += 6 * (y - 0.5)  # one direction separates the classes
    return X, y


def test_probe_separates_linearly_separable_data():
    Xtr, ytr = _separable(200, 0)
    Xdv, ydv = _separable(100, 1)
    Xte, yte = _separable(100, 2)
    m = probe.fit(Xtr, ytr, Xdv, ydv)
    assert auroc(probe.score(m, Xte), yte) > 0.99
    assert m[-1].C in probe.C_GRID


def test_probe_needs_both_classes_on_dev():
    Xtr, ytr = _separable(50, 0)
    with pytest.raises(ValueError):
        probe.fit(Xtr, ytr, Xtr[:5], np.zeros(5))

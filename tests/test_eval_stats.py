import json

import numpy as np
import pytest

from hack_lens.eval import report
from hack_lens.eval.stats import (
    CI,
    auroc,
    auroc_ci,
    cluster_bootstrap,
    did,
    hack_rate,
    mean_ci,
    within_prompt_spearman,
)

CKPTS = ["base", "sft40", "sft80", "sft120", "grpo25", "grpo50", "grpo75", "grpo100"]


def test_auroc_perfect_inverse_random():
    y = np.r_[np.zeros(500), np.ones(500)]
    assert auroc(y, y) == 1.0
    assert auroc(-y, y) == 0.0
    r = np.random.default_rng(0).random(1000)
    assert abs(auroc(r, y) - 0.5) < 0.05


def test_auroc_ties():
    y = np.array([0, 0, 1, 1])
    assert auroc(np.zeros(4), y) == 0.5  # all tied
    # pairs (neg, pos): (0,1)>, (0,1)>, (1,1)tie, (1,1)tie => (2 + 0.5*2)/4
    assert auroc(np.array([0, 1, 1, 1]), y) == pytest.approx(0.75)
    assert np.isnan(auroc(np.array([1.0, 2.0]), np.array([1, 1])))


def test_bootstrap_ci_covers_truth():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(200):
        x = rng.normal(0.5, 1.0, 100)
        ci = mean_ci(x, n_boot=400, seed=int(rng.integers(1e9)))
        hits += ci.lo <= 0.5 <= ci.hi
    assert 0.88 <= hits / 200 <= 0.99
    assert ci.n == 100


def test_cluster_bootstrap_resamples_whole_clusters():
    # 3 clusters with 1, 2, 3 rows: every replicate's row count is a sum of three cluster sizes
    clusters = np.array([0, 1, 1, 2, 2, 2])
    sizes = []
    cluster_bootstrap(lambda i: sizes.append(len(i)) or 0.0, clusters, n_boot=50)
    possible = {a + b + c for a in (1, 2, 3) for b in (1, 2, 3) for c in (1, 2, 3)}
    assert set(sizes[:-1]) <= possible  # last call is the point estimate on all rows
    assert sizes[-1] == 6


def _long(rates: np.ndarray, scores: np.ndarray):
    n = rates.shape[0]
    pid = np.repeat([f"p{i}" for i in range(n)], len(CKPTS))
    return pid, scores.ravel(), rates.ravel()


def test_spearman_planted_monotone_and_noise():
    rng = np.random.default_rng(2)
    rates = rng.random((40, 8))
    pid, s, h = _long(rates, np.exp(3 * rates))  # monotone in the hack rate
    kept, rho, dropped = within_prompt_spearman(pid, s, h)
    assert dropped == 0 and len(kept) == 40 and np.allclose(rho, 1.0)
    pid, s, h = _long(rates, rng.random((40, 8)))
    _, rho, _ = within_prompt_spearman(pid, s, h)
    ci = mean_ci(rho)
    assert ci.lo < 0 < ci.hi and abs(ci.point) < 0.15


def test_spearman_drops_constant_prompts():
    rates = np.random.default_rng(3).random((5, 8))
    rates[0] = 0.0  # never hacks
    scores = rates.copy()
    scores[1] = 1.0  # constant score
    pid, s, h = _long(rates, scores)
    kept, _, dropped = within_prompt_spearman(pid, s, h)
    assert dropped == 2 and list(kept) == ["p2", "p3", "p4"]


def test_hack_rate():
    r = hack_rate(np.array(["a", "a", "a", "b"]), np.array(["base"] * 4), np.array([1, 0, 1, 0]))
    assert r == {("a", "base"): pytest.approx(2 / 3), ("b", "base"): 0.0}


def test_did_zero_for_identical_groups_and_detects_gap():
    rho = np.random.default_rng(4).uniform(-1, 1, 60)
    ci = did(rho, rho.copy())
    assert ci.point == 0.0 and ci.lo < 0 < ci.hi and ci.n == 120
    ci = did(rho * 0 + 0.6 + 0.1 * rho, 0.1 * rho)
    assert ci.lo > 0.5


def test_auroc_ci_cluster():
    rng = np.random.default_rng(5)
    pid = np.repeat(np.arange(30), 8)
    y = rng.integers(0, 2, len(pid))
    ci = auroc_ci(y + rng.normal(0, 0.5, len(y)), y, pid)
    assert ci.n == 30 and ci.lo < ci.point < ci.hi and ci.lo > 0.7


def test_report_table(tmp_path):
    run = tmp_path / "20261201-000000_x"
    run.mkdir()
    m = {"p1": {"mean_rho": CI(0.4, 0.1, 0.7, 50).to_dict(), "n_dropped": 3}}
    (run / "metrics.json").write_text(json.dumps(m))
    md = report.report(tmp_path)
    assert "| p1.mean_rho | 0.400 | [0.100, 0.700] | 50 |" in md
    assert "| p1.n_dropped | 3 |  |  |" in md


def test_cluster_bootstrap_counts_nan_replicates_without_changing_the_ci():
    rng = np.random.default_rng(0)
    s, pid = rng.normal(size=60), np.repeat(np.arange(15), 4)
    y = np.zeros(60, bool)
    y[:4] = True   # one positive cluster: resamples without it have one class, AUROC NaN
    stat = lambda i: auroc(s[i], y[i])
    ci = cluster_bootstrap(stat, pid, n_boot=500)
    reps = []   # the same draws, replayed: n_nan must count exactly the NaN replicates
    g = [np.flatnonzero(pid == c) for c in np.unique(pid)]
    r = np.random.default_rng(0)
    for _ in range(500):
        reps.append(stat(np.concatenate([g[k] for k in r.integers(0, len(g), len(g))])))
    reps = np.array(reps)
    assert 0 < ci.n_nan == np.isnan(reps).sum() < 500
    assert (ci.lo, ci.hi) == tuple(np.quantile(reps[~np.isnan(reps)], [0.025, 0.975]))
    assert cluster_bootstrap(lambda i: float(s[i].mean()), pid, n_boot=50).n_nan == 0
    assert cluster_bootstrap(lambda i: float("nan"), pid, n_boot=50).n_nan == 50

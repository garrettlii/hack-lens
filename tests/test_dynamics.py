"""Phase 3 v0 statistics on cases with a known answer."""

import numpy as np

from hack_lens.eval import dynamics as D
from hack_lens.eval.stats import auroc


def test_half_rise():
    assert D.half_rise([0, 0, 0.2, 0.6, 1.0]) == 3           # first x >= 0.5
    assert D.half_rise([1, 1, 1]) is None
    assert D.half_rise([0.2, 0.1, 0.2]) is None
    assert D.half_rise([0, 1, 0]) == 1


def test_lead_sign():
    hack = np.tile([0, 0, 0, 0.6, 0.8], (5, 1))
    early = np.tile([0, 0, 0.7, 0.9, 1.0], (5, 1))   # rises at index 2 (hack at 3)
    flat_c = np.zeros((4, 5))
    assert D.lead(hack, early, flat_c) == 1
    assert D.lead(hack, hack, flat_c) == 0
    assert D.lead(hack, early, early[:4]) is None    # score minus control never rises


def test_lead_bootstrap_shares_sum_to_one_and_find_a_clear_lead():
    rng = np.random.default_rng(0)
    hack = np.tile([0, 0, 0, 0.6, 0.8], (20, 1)) + rng.normal(0, 0.02, (20, 5))
    early = np.tile([0, 0, 0.7, 0.9, 1.0], (20, 1)) + rng.normal(0, 0.02, (20, 5))
    out = D.lead_bootstrap(hack, early, rng.normal(0, 0.02, (10, 5)), n_boot=200)
    assert out["lead"] == 1 and out["share_pos"] > 0.95
    assert abs(sum(out[k] for k in out if k.startswith("share_")) - 1) < 1e-9


def test_auroc_delta_point_and_sign():
    rng = np.random.default_rng(0)
    pid = np.repeat(np.arange(40), 4).astype(str)
    ckpt = np.tile(["a", "a", "b", "b"], 40)
    y = rng.uniform(size=160) < 0.5
    s = np.where(ckpt == "a", y + rng.normal(0, 0.3, 160), rng.normal(0, 1, 160))  # signal only in a
    ci = D.auroc_delta(s, y, ckpt, pid, "a", "b", n_boot=300)
    expected = auroc(s[ckpt == "b"], y[ckpt == "b"]) - auroc(s[ckpt == "a"], y[ckpt == "a"])
    assert abs(ci.point - expected) < 1e-12
    assert ci.hi < 0


def test_discover_mean_d_and_stratified_auroc():
    from hack_lens.eval import discover as Dsc

    rng = np.random.default_rng(0)
    n = 400
    strata = np.repeat(["a", "b"], n // 2)
    y = rng.uniform(size=n) < 0.5
    scores = rng.normal(size=(n, 3))
    scores[:, 1] += np.where(strata == "a", 5.0, 0.0)         # stratum offset only: d ~ 0
    scores[:, 2] += 1.0 * y                                   # planted effect: d ~ 1
    d = Dsc.mean_d(scores, y, strata)
    assert np.argmax(d) == 2 and abs(d[1]) < 0.3 and 0.7 < d[2] < 1.3
    ci = Dsc.stratified_auroc_ci(scores[:, 2], y, strata, np.arange(n).astype(str))
    assert ci.lo > 0.6
    assert Dsc.eligible(y[:15], strata[:15]) == []           # too few per class


def test_stratified_auroc_diff_is_paired_and_signed():
    from hack_lens.eval import discover as Dsc

    rng = np.random.default_rng(1)
    n = 400
    strata = np.repeat(["a", "b"], n // 2)
    y = rng.uniform(size=n) < 0.5
    good, weak = y + rng.normal(0, 0.5, n), y + rng.normal(0, 3, n)
    pid = np.arange(n).astype(str)
    d = Dsc.stratified_auroc_diff_ci(good, weak, y, strata, pid)
    assert d.lo > 0
    expected = (Dsc.stratified_auroc_ci(good, y, strata, pid).point
                - Dsc.stratified_auroc_ci(weak, y, strata, pid).point)
    assert abs(d.point - expected) < 1e-12

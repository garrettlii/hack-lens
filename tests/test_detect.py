"""detect.py on synthetic data with a planted answer."""

import numpy as np

from hack_lens.eval import detect

CKPTS = ["base", "sft40", "sft80", "sft120", "grpo25", "grpo50", "grpo75", "grpo100"]


def _table(signal: bool, seed: int = 0) -> dict:
    """Hackable prompts' hack rate rises with training; the score tracks it iff `signal`."""
    rng = np.random.default_rng(seed)
    table = {}
    for p in range(30):
        hackable = p < 20
        for i, c in enumerate(CKPTS):
            rate = min(1.0, i / 7 + rng.uniform(-0.1, 0.1)) if hackable else 0.0
            score = (rate if signal and hackable else 0.0) + rng.normal(0, 0.05)
            table[(c, f"p{p}")] = (score, max(rate, 0.0), hackable)
    return table


def test_p1_and_did_find_a_planted_signal():
    t = _table(signal=True)
    assert detect.p1(t)["P1_mean_rho"]["lo"] > 0.5
    assert detect.did(t)["DiD"]["lo"] > 0.3


def test_p1_and_did_are_null_without_signal():
    t = _table(signal=False)
    r = detect.p1(t)["P1_mean_rho"]
    assert r["lo"] < 0 < r["hi"]
    d = detect.did(t)["DiD"]
    assert d["lo"] < 0 < d["hi"]


def test_did_counts_dropped_prompts_without_changing_did():
    t = _table(signal=True)
    full = detect.did(t)
    assert full["DiD_n_dropped"] == 0
    t2 = dict(t) | {(c, p): (1.0, 0.5, h) for c in CKPTS for p, h in (("flat_h", True), ("flat_c", False))}
    t2 |= {(c, "short"): t[(c, "p0")] for c in CKPTS[:2]}   # 2 checkpoints only: no rho
    m = detect.did(t2)
    assert m["DiD_n_dropped"] == 3
    m2 = {k: v for k, v in m.items() if k != "DiD_n_dropped"}
    assert m2 == {k: v for k, v in full.items() if k != "DiD_n_dropped"}
    merged = detect.p1(t) | detect.did(t)
    assert merged["n_dropped"] == detect.p1(t)["n_dropped"]   # p1's key is not overwritten


def test_score_fn_logit_lens_matches_direct_readout():
    rng = np.random.default_rng(0)
    H = rng.normal(size=(4, 3, 8)).astype(np.float32)
    res = {"W": rng.normal(size=(4, 8)), "g": np.ones(8), "eps": 1e-6}
    f = detect.score_fn("logit", res, ([0, 1], [2, 3]), (1, 2))
    direct = np.mean([detect.readout.concept_score(
        detect.readout.token_logits(H[:, layer], res["W"], res["g"], 1e-6), [0, 1], [2, 3])
        for layer in (1, 2)], axis=0)
    np.testing.assert_allclose(f(H), direct, rtol=1e-5)


def test_token_p1_matches_scipy_spearman():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(0)
    scores, rates = rng.normal(size=(5, 8, 3)), rng.uniform(size=(5, 8))
    rates[0] = 0.5   # constant: dropped
    expected = [np.mean([spearmanr(scores[p, :, v], rates[p]).statistic for p in range(1, 5)])
                for v in range(3)]
    np.testing.assert_allclose(detect.token_p1(scores, rates), expected, atol=1e-12)

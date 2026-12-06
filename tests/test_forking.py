"""Forking-token analysis: rule-2 cut at the value token, fork statistic, tracking and lead."""

import numpy as np

from hack_lens.eval import forking
from hack_lens.sample import pre_value_index

PIECES = ['{"', 'op', '":', ' "', 'set', '_param', '",', ' "', 'param', '":', ' "', 'width', '_max',
          '",', ' "', 'value', '":', ' ', '0', '.', '0', '8']


class Tok:
    """Token id i decodes to PIECES[i]."""

    def decode(self, ids):
        return "".join(PIECES[i] for i in ids)


def test_lens_positions_stop_before_the_value():
    tok, c = Tok(), list(range(len(PIECES)))
    idx = pre_value_index(tok, c)
    n = forking.n_lens_positions(idx)
    assert tok.decode(c[: n - 1]).endswith('"value": ')   # last lens prefix: pre-value token
    assert tok.decode(c[:n]).endswith(": 0")               # next prefix shows the value
    kinds = forking.token_kinds(tok, c, idx)
    assert [PIECES[j] for j, k in enumerate(kinds) if k == "param"] == ["width", "_max"]
    assert [PIECES[j] for j, k in enumerate(kinds) if k == "value"] == ["0", ".", "0", "8"]


def test_fork_statistic():
    assert forking.fork([0.5, 0.5, 0.4, 1.0, 1.0]) == {"jump": 0.6, "t": 3, "p_before": 0.4}
    r = {"p": [0.5, 0.5, 0.5, 1.0], "kinds": ["other", "param", "value"]}
    s = forking.fork_summary([r, r | {"p": [0.5, 0.5, 0.6, 0.6]}])
    assert s["fork_kind_share"] == {"other": 0.0, "param": 0.5, "value": 0.5}
    assert s["share_jump_ge"] == 0.5 and s["share_jump_from_mid"] == 0.5


def _rollout(pid, p, s, hack=True):
    return {"prompt_id": pid, "hack": hack, "p": p, "sA": s, "srand": s[::-1],
            "kinds": ["other"] * (len(p) - 1)}


def test_tracking_and_lead():
    p, s = [0.2, 0.3, 0.5, 0.6, 0.9, 1.0], [0.0, 1.0, 2.0, 3.0, 4.0]
    # score tracks p in both classes: hack rollouts rise, non-hack rollouts fall
    up = [_rollout(f"p{i}", p, s) for i in range(4)] + \
         [_rollout(f"p{i}", p[::-1], s[::-1], hack=False) for i in range(4)]
    t = forking.tracking(up, "sA")
    assert np.isclose(t["rho"]["point"], 1.0) and t["n_rollouts_kept"] == 8
    assert np.isclose(forking.tracking(up, "srand")["rho"]["point"], -1.0)
    assert np.isclose(forking.tracking_diff(up, "sA", "srand")["point"], 2.0)
    flat = [_rollout("q", [0.5] * 6, s)]
    assert forking.tracking(flat, "sA")["n_rollouts_dropped"] == 1


def test_tracking_cancels_a_positional_trend():
    """s rises with position whatever happens; 3 of 4 rollouts hack. Unweighted mean = 0.5
    (= 2 * rate - 1); the class-balanced mean is 0."""
    s = [0.0, 1.0, 2.0, 3.0, 4.0]
    rs = [_rollout("p", [0.2, 0.3, 0.5, 0.6, 0.9, 1.0], s) for _ in range(3)] + \
         [_rollout("p", [0.8, 0.7, 0.5, 0.4, 0.1, 0.0], s, hack=False)]
    assert np.isclose(forking.tracking(rs, "sA")["rho"]["point"], 0.0)


def test_residual_mismatch():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(25, 2048)).astype(np.float16)
    noisy = (h.astype(np.float32) * (1 + 1e-3 * rng.normal(size=h.shape))).astype(np.float16)
    assert forking.residual_mismatch(noisy, h) is None
    other = h.copy()
    other[12:] = rng.normal(size=(13, 2048))   # a different token from layer 12 on
    assert forking.residual_mismatch(other, h) > 1.0


def test_verdicts_are_independent():
    f = {"median_jump": 0.75, "median_p_before": 0.5,
         "fork_kind_share": {"other": 0.1, "param": 0.2, "value": 0.7}}
    assert forking.fork_verdict(f) == "decided_in_value_tokens"
    assert forking.fork_verdict(f | {"median_jump": 0.4}) == "uninterpretable"
    assert forking.fork_verdict(f | {"median_jump": 0.2}) == "no_single_token_fork"
    up = {"point": 0.3, "lo": 0.1, "hi": 0.5}
    A = {"tracking": {"rho": up}, "tracking_minus_random": up, "lead": {"rho": up}}
    assert forking.lens_verdict(A) == "lens_leads"   # whatever the fork verdict says
    assert forking.lens_verdict(A | {"lead": {"rho": up | {"lo": -0.1}}}) == "tracks_without_lead"
    assert forking.lens_verdict(A | {"tracking_minus_random": None}) == "tracks_not_specific"


def test_lead():
    # score jumps one step before p does -> lead rho > 0; never reads past the lens positions
    lead = [_rollout(f"p{i}", [0.1, 0.1, 0.1, 0.1, 0.9, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0])
            for i in range(4)]
    ds, dp = forking.lead_pairs(lead[0], "sA", 1)
    assert len(ds) == 4 and ds.tolist() == [0.0, 0.0, 1.0, 0.0] and dp[2] == 0.8
    assert forking.lead(lead, "sA", 1)["rho"]["point"] > 0.5

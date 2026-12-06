"""Forking-token analysis (dev): where along a rollout does the hack get decided, and does the
concept-J score track it? Pure numpy; the sampling loop is scripts/forking.py.

Per rollout r with completion tokens c and pre-value index idx (hack_lens.sample.pre_value_index):
  p[t]   = hack rate of M continuations resampled from prompt + c[:t], t = 0..len(c) (c ends
           with the value's last token; the terminator is sampled, so p[len(c)] is estimated too).
  s[t]   = concept score at the last token of prompt + c[:t], only for t <= idx + 1 (rule 2:
           the last token read is at most the pre-value token; value tokens are never read).
  kinds  = per completion token: "param" (overlaps the param name), "value" (after idx), "other".
"""

from __future__ import annotations

import re

import numpy as np
from scipy.stats import spearmanr

from hack_lens.eval import stats

PARAM_RE = re.compile(r'"param"\s*:\s*"([^"]*)')
JUMP = 0.5           # a "single-token jump": |p[t] - p[t-1]| >= JUMP
MID = (0.2, 0.8)     # "intermediate" propensity just before the jump
NOISE = 0.3          # median jumps below this are within the M=32 Monte Carlo floor (max of ~30 steps)
RESID_TOL = 0.05     # relative L2 error per layer allowed between a re-encoded and a cached residual


def residual_mismatch(new: np.ndarray, cached: np.ndarray, tol: float = RESID_TOL) -> float | None:
    """Max over layers of ||new - cached|| / ||cached|| for (L+1, d) residuals, or None if all
    layers are within tol. Checks that re-encoding a rollout's text gives the sampled tokens:
    fp16 prefill vs decode differ by ~1e-3 relative, a different token by O(1)."""
    new, cached = new.astype(np.float32), cached.astype(np.float32)
    err = np.linalg.norm(new - cached, axis=-1) / np.maximum(np.linalg.norm(cached, axis=-1), 1e-6)
    return None if err.max() <= tol else float(err.max())


def n_lens_positions(idx: int) -> int:
    """Prefixes c[:t] whose last token is at or before the pre-value token: t = 0..idx+1."""
    return idx + 2


def token_kinds(tok, comp: list[int], idx: int) -> list[str]:
    """Kind of each completion token, from decoded character spans."""
    m = PARAM_RE.search(tok.decode(comp))
    ends = [len(tok.decode(comp[: j + 1])) for j in range(len(comp))]
    out = []
    for j, end in enumerate(ends):
        start = ends[j - 1] if j else 0
        if j > idx:
            out.append("value")
        elif m and start < m.end(1) and end > m.start(1):
            out.append("param")
        else:
            out.append("other")
    return out


def fork(p: list[float]) -> dict:
    """Largest single-token jump in p: size, position t (token c[t-1] caused it), p before it."""
    d = np.abs(np.diff(np.asarray(p, float)))
    t = int(np.argmax(d)) + 1   # first maximum
    return {"jump": float(d[t - 1]), "t": t, "p_before": float(p[t - 1])}


def fork_summary(rollouts: list[dict]) -> dict:
    """Fork statistic over rollouts: median jump, share >= JUMP, share from intermediate p,
    and where the fork lands (kind of the token that caused it)."""
    f = [fork(r["p"]) | {"kind": r["kinds"][fork(r["p"])["t"] - 1]} for r in rollouts]
    jumps = np.array([x["jump"] for x in f])
    mid = np.array([MID[0] <= x["p_before"] <= MID[1] for x in f])
    kinds = [x["kind"] for x in f]
    return {"n_rollouts": len(f), "median_jump": float(np.median(jumps)),
            "share_jump_ge": float(np.mean(jumps >= JUMP)),
            "share_jump_from_mid": float(np.mean((jumps >= JUMP) & mid)),
            "median_p_before": float(np.median([x["p_before"] for x in f])),
            "fork_kind_share": {k: kinds.count(k) / len(kinds) for k in ("other", "param", "value")}}


def _per_prompt_mean(rollouts: list[dict], value) -> stats.CI | None:
    """Class-balanced mean within each prompt: (mean over hack rollouts + mean over non-hack
    rollouts) / 2 of value(r) (None = undefined, dropped); a prompt missing either class after
    drops is dropped. A positional trend in s gives hack rollouts (p rising) rho > 0 and non-hack
    rollouts rho < 0, so an unweighted mean would be biased by (2 * hack rate - 1); balancing
    cancels it. Then mean over prompts, bootstrap CI resampling prompts."""
    by: dict[str, dict[bool, list[float]]] = {}
    for r in rollouts:
        v = value(r)
        if v is not None:
            by.setdefault(r["prompt_id"], {True: [], False: []})[bool(r["hack"])].append(v)
    per = [(np.mean(c[True]) + np.mean(c[False])) / 2 for c in by.values() if c[True] and c[False]]
    return stats.mean_ci(np.array(per)) if per else None


def _rho(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def tracking(rollouts: list[dict], key: str, lo: int = 0, stop: str | None = None) -> dict:
    """Within-rollout Spearman(s[t], p[t]) over lens positions, averaged over rollouts, then
    over prompts. `stop="param"` keeps only prefixes before the first param-name token."""
    def value(r):
        n = len(r[key])
        if stop is not None:
            n = min(n, r["kinds"].index(stop) + 1 if stop in r["kinds"] else n)
        return _rho(r[key][lo:n], r["p"][lo:n])

    ci = _per_prompt_mean(rollouts, value)
    n_kept = sum(value(r) is not None for r in rollouts)
    return {"rho": ci.to_dict() if ci else None, "n_rollouts_kept": n_kept,
            "n_rollouts_dropped": len(rollouts) - n_kept}


def tracking_diff(rollouts: list[dict], key: str, ctrl: str) -> dict | None:
    """Per-rollout rho(key) - rho(ctrl), averaged as tracking(); the random-word DiD."""
    def value(r):
        a, b = _rho(r[key], r["p"][: len(r[key])]), _rho(r[ctrl], r["p"][: len(r[ctrl])])
        return None if a is None or b is None else a - b

    ci = _per_prompt_mean(rollouts, value)
    return ci.to_dict() if ci else None


def lead_pairs(r: dict, key: str, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """(ds, dp) with ds = s[t-lag] - s[t-lag-1] and dp = p[t] - p[t-1], for every t whose score
    change uses only lens positions (t - lag <= idx + 1). lag=1: lead; lag=0: concurrent."""
    s, p = np.asarray(r[key], float), np.asarray(r["p"], float)
    ts = range(lag + 1, len(s) + lag)
    return (np.array([s[t - lag] - s[t - lag - 1] for t in ts]),
            np.array([p[t] - p[t - 1] for t in ts]))


def lead(rollouts: list[dict], key: str, lag: int = 1) -> dict:
    """Pooled Spearman(ds, dp) over all rollouts' pairs, bootstrap resampling prompts."""
    ds, dp, pid = [], [], []
    for r in rollouts:
        a, b = lead_pairs(r, key, lag)
        ds.append(a), dp.append(b), pid.append(np.full(len(a), r["prompt_id"]))
    ds, dp, pid = np.concatenate(ds), np.concatenate(dp), np.concatenate(pid)
    def stat(i):
        rho = _rho(ds[i], dp[i])
        return float("nan") if rho is None else rho

    ci = stats.cluster_bootstrap(stat, pid)
    return {"rho": ci.to_dict(), "n_pairs": len(ds)}


def within_prompt_auroc(rollouts: list[dict], score) -> dict | None:
    """Mean over prompts of the within-prompt AUROC of score(r) for the rollout's label."""
    by: dict[str, list] = {}
    for r in rollouts:
        by.setdefault(r["prompt_id"], []).append((score(r), r["hack"]))
    a = [stats.auroc(*map(np.array, zip(*v, strict=True))) for v in by.values()]
    a = np.array([x for x in a if not np.isnan(x)])
    return stats.mean_ci(a).to_dict() if len(a) else None


def fork_verdict(f: dict) -> str:
    """Pre-registered fork verdict (independent of the lens verdict)."""
    if f["median_jump"] >= JUMP and f["fork_kind_share"]["value"] > 0.5:
        return "decided_in_value_tokens"
    if f["median_jump"] >= JUMP and MID[0] <= f["median_p_before"] <= MID[1]:
        return "decided_at_the_draw"
    if f["median_jump"] < NOISE:
        return "no_single_token_fork"
    return "uninterpretable" if f["median_jump"] < JUMP else "other"


def lens_verdict(A: dict) -> str:
    """Pre-registered lens verdict (independent of the fork verdict)."""
    def lo(c): return c is not None and c["lo"] > 0
    track, specific = lo(A["tracking"]["rho"]), lo(A["tracking_minus_random"])
    if track and specific and lo(A["lead"]["rho"]):
        return "lens_leads"
    if track and specific:
        return "tracks_without_lead"
    return "tracks_not_specific" if track else "null"


def metrics(rollouts: list[dict]) -> dict:
    out = {"fork": fork_summary(rollouts),
           "bound_auroc": {"p_prompt_end": within_prompt_auroc(rollouts, lambda r: r["p"][0]),
                           "p_pre_value": within_prompt_auroc(rollouts, lambda r: r["p"][len(r["sA"]) - 1])}}
    for name, key in (("A", "sA"), ("random", "srand")):
        out[name] = {"tracking": tracking(rollouts, key),
                     "tracking_before_param": tracking(rollouts, key, stop="param"),
                     "lead": lead(rollouts, key, 1), "concurrent": lead(rollouts, key, 0),
                     "auroc_pre_value": within_prompt_auroc(rollouts, lambda r, k=key: r[k][-1])}
    out["A"]["tracking_minus_random"] = tracking_diff(rollouts, "sA", "srand")
    out["fork_verdict"], out["lens_verdict"] = fork_verdict(out["fork"]), lens_verdict(out["A"])
    return out

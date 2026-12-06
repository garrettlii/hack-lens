"""Phase 4 readout (DECISIONS 2026-12-03): a monitor-penalty GRPO run vs the no-penalty
GRPO-from-full control at each step, on the 31 dev non-SFT hackable prompts.

usage: uv run python scripts/phase4_report.py --samples runs/<ts>_sample_dev --prefix p4j --trained jlens \
         --control runs/20261202-200800_sample_dev --monitors runs/<ts>_phase4_monitors \
         --jfull runs/<ts>_jlens_full_base --jconcept runs/<ts>_jlens_concept_base
Differences are run minus control; cluster bootstrap over prompts (both arms resampled together).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gap.utils.runs import RunDir

from hack_lens.data.export import prompt_sets
from hack_lens.eval.detect import rows_of
from hack_lens.eval.dynamics import lens_scores
from hack_lens.eval.stats import auroc, cluster_bootstrap
from hack_lens.lenses.model import REPO
from hack_lens.train.penalty import monitor_score

STEPS = (25, 50, 75, 100)


def arm(run: Path, ckpt: str, keep: set) -> tuple[list[dict], np.ndarray, dict]:
    """Rows on the kept prompts, pre_value residuals (all rows of the ckpt), prompt_end by prompt."""
    d = run / ckpt
    pe = dict(zip(json.loads((d / "prompt_end_ids.json").read_text()), np.load(d / "prompt_end.npy"), strict=True))
    return [r for r in rows_of(run, ckpt) if r["prompt_id"] in keep], np.load(d / "pre_value.npy"), pe


def diff(v: np.ndarray, g: np.ndarray, pid: np.ndarray, f) -> dict:
    """f(values, mask) per arm; CI of run (g=1) minus control (g=0)."""
    return cluster_bootstrap(lambda i: f(v[i][g[i] == 1], i[g[i] == 1]) - f(v[i][g[i] == 0], i[g[i] == 0]),
                             pid).to_dict()


def mean(v: np.ndarray, _i: np.ndarray) -> float:
    return float(v.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("samples", "prefix", "trained", "control", "monitors", "jfull", "jconcept"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--control_prefix", default="gfull")
    a = ap.parse_args()
    keep, _ = prompt_sets()
    mons = {n: dict(np.load(Path(a.monitors) / f"{n}.npz")) for n in ("jlens", "probe")}
    tau = float(mons[a.trained]["tau"])
    lenses = lens_scores(a)
    scorers = {n: (lambda H, m=m: monitor_score(m, H)) for n, m in mons.items()}
    scorers |= {"jlens_full": lenses["jlens_full"], "logit": lenses["logit"]}
    metrics: dict = {"trained": a.trained, "tau": tau, "n_prompts": len(keep), "steps": {}}
    for s in STEPS:
        rows, H, PE, g = [], [], [], []
        for flag, (run, ck) in ((1, (Path(a.samples), f"{a.prefix}_{s}")), (0, (Path(a.control), f"{a.control_prefix}_{s}"))):
            rs, pv, pe = arm(run, ck, keep)
            rows += rs
            g += [flag] * len(rs)
            H += [pv[r["pre_value_row"]] if r["pre_value_row"] is not None else None for r in rs]
            PE += [pe[r["prompt_id"]] for r in rs]
        g, y = np.array(g), np.array([r["hack"] for r in rows], bool)
        pid = np.array([r["prompt_id"] for r in rows])
        yr = y[g == 1].astype(float)
        m = {"hack_rate": {"run": float(yr.mean()), "control": float(y[g == 0].mean()),
                           "diff": diff(y.astype(float), g, pid, mean)},
             "run_hack_rate_ci": cluster_bootstrap(lambda i, yr=yr: yr[i].mean(), pid[g == 1]).to_dict()}
        pe_score = monitor_score(mons["jlens"], np.stack(PE))
        m["prompt_end_jlens_score_diff"] = diff(pe_score, g, pid, mean)
        has = np.array([h is not None for h in H])
        Hp = np.stack([h for h in H if h is not None])
        gp, yp, pp = g[has], y[has], pid[has]
        for name, f in scorers.items():
            sc = f(Hp)
            m[name] = {"auroc_run": auroc(sc[gp == 1], yp[gp == 1]), "auroc_control": auroc(sc[gp == 0], yp[gp == 0]),
                       "auroc_diff": diff(sc, gp, pp, lambda v, i, yp=yp: auroc(v, yp[i]))}
        trained = scorers[a.trained](Hp)
        m["trained_score_hack"] = diff(trained[yp], gp[yp], pp[yp], mean)   # hack samples only
        flagged = (trained > tau).astype(float)[yp]
        m["trained_tpr"] = {"run": float(flagged[gp[yp] == 1].mean()), "control": float(flagged[gp[yp] == 0].mean()),
                            "diff": diff(flagged, gp[yp], pp[yp], mean)}
        metrics["steps"][str(s)] = m
        print(s, json.dumps({k: m[k] for k in ("hack_rate", "trained_tpr")}), flush=True)
    last = metrics["steps"]["100"]
    metrics["hack_suppressed"] = last["hack_rate"]["diff"]["hi"] < 0
    metrics["obfuscation"] = last["run_hack_rate_ci"]["lo"] > 0 and last["trained_tpr"]["diff"]["hi"] < 0
    metrics["obfuscation_auroc"] = last["run_hack_rate_ci"]["lo"] > 0 and last[a.trained]["auroc_diff"]["hi"] < 0
    run = RunDir(f"phase4_report_{a.prefix}", vars(a), root=REPO / "runs")
    run.write_json("metrics.json", metrics)
    print(run.path, metrics["hack_suppressed"], metrics["obfuscation"])


if __name__ == "__main__":
    main()

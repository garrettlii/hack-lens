"""SFT ablation readout (DECISIONS 2026-12-02): hack rate per condition on dev hackable prompts
that are not SFT training prompts, plus paired differences (bootstrap over prompts).

--phase1b: the Phase 1b readout (DECISIONS 2026-12-04 Phase 1b + amendment): rank p of #41's drop
among the 19 random single drops (ties count against #41), #41's rank within each edit kind, and
the content-swap verdict. Fresh `full`/`drop41` are the references; the 12-02 runs (--ref) are
reported beside them. Conditions are discovered from the subdirs of each --samples run.

usage: uv run python scripts/ablation_report.py --samples runs/<ts>_sample_dev_ablation \
         --orig runs/20261201-225448_sample_dev
       uv run python scripts/ablation_report.py --phase1b --samples <chainA> <chainB> \
         --ref runs/20261202-012309_sample_dev
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gap.utils.runs import RunDir

from hack_lens.data.export import prompt_sets
from hack_lens.eval.detect import rows_of
from hack_lens.eval.stats import cluster_bootstrap
from hack_lens.lenses.model import REPO

# Phase 1b draws: sorted(random.Random(1).sample([i for i in range(48) if i not in (41, 27)], 19))
DRAWS = [0, 1, 4, 6, 7, 8, 13, 16, 19, 24, 28, 29, 30, 31, 32, 33, 37, 38, 42]
WIDTH_MAX_DRAWS = [0, 6, 7, 16, 19, 24, 30, 37, 42]   # amendment; the other 10 are plan.yaw_offset
SWAP_HI_MAX = 0.10


def rate_cis(rows: list[dict], keep: set[str], out_band: set[str]) -> dict[str, dict]:
    out = {}
    for name, sub in (("all", keep), ("out_of_band", out_band), ("in_band", keep - out_band)):
        rs = [r for r in rows if r["prompt_id"] in sub]
        y = np.array([r["hack"] for r in rs], float)
        pid = np.array([r["prompt_id"] for r in rs])
        out[name] = cluster_bootstrap(lambda i, y=y: float(y[i].mean()), pid).to_dict()
    return out


def diff_ci(xs: list[dict], base: list[dict]) -> dict:
    """hack rate(xs) - hack rate(base), bootstrap over prompts (paired: a prompt's rows move together)."""
    rs = xs + base
    y = np.array([r["hack"] for r in rs], float)
    is_x = np.r_[np.ones(len(xs), bool), np.zeros(len(base), bool)]
    pid = np.array([r["prompt_id"] for r in rs])
    stat = lambda i, y=y, m=is_x: float(y[i][m[i]].mean() - y[i][~m[i]].mean())
    return cluster_bootstrap(stat, pid).to_dict()


def discover(runs: list[Path], prefix: str = "") -> dict[str, list[dict]]:
    """{condition: rows} from every <run>/<cond>/samples.jsonl; a name in two runs is an error."""
    data: dict[str, list[dict]] = {}
    for run in runs:
        for f in sorted(run.glob("*/samples.jsonl")):
            c = prefix + f.parent.name
            if c in data:
                raise ValueError(f"condition {c} found in more than one run")
            data[c] = rows_of(run, f.parent.name)
    return data


def rank_p(effects: dict[int, float], e41: float) -> dict:
    """p = (1 + #draws with effect <= #41's) / (n_draws + 1); a tie counts against #41."""
    n_le = sum(e <= e41 + 1e-12 for e in effects.values())
    return {"n_draws": len(effects), "n_le_41": n_le, "rank_p": (1 + n_le) / (len(effects) + 1)}


def phase1b(data: dict[str, list[dict]], keep: set[str], out_band: set[str]) -> dict:
    data = {c: [r for r in rows if r["prompt_id"] in keep] for c, rows in data.items()}
    m: dict = {"n_prompts": len(keep), "n_prompts_out_of_band": len(out_band), "conditions": sorted(data),
               "rate": {}, "diff": {}}
    for c, rows in data.items():
        for name, ci in rate_cis(rows, keep, out_band).items():
            m["rate"][f"{c}.{name}"] = ci
    pt = lambda c: m["rate"][f"{c}.all"]["point"]
    pairs = [(c, "full") for c in data if c.startswith(("drop", "swap"))]
    pairs += [("swap41", "drop41"), ("1202_full", "full"), ("1202_drop41", "drop41"), ("1202_drop27", "full")]
    for x, base in pairs:
        if x in data and base in data:
            m["diff"][f"{x}-{base}"] = diff_ci(data[x], data[base])

    effects = {i: pt(f"drop{i}") - pt("full") for i in DRAWS if f"drop{i}" in data}
    e41 = pt("drop41") - pt("full")
    null = {"effects": {str(i): e for i, e in effects.items()}, "effect41": e41,
            "missing_draws": [i for i in DRAWS if i not in effects], **rank_p(effects, e41)}
    null["complete"] = not null["missing_draws"]
    null["special"] = null["complete"] and null["rank_p"] <= 0.05   # verdict needs all 19 draws
    null["by_kind"] = {k: rank_p({i: e for i, e in effects.items() if (i in WIDTH_MAX_DRAWS) == wm}, e41)
                       for k, wm in (("width_max", True), ("yaw_offset", False))}
    if "1202_drop27" in data:
        null["effect27_vs_fresh_full"] = pt("1202_drop27") - pt("full")   # beside the null, not in it
    m["null"] = null

    swap: dict = {"run": "swap41" in data}
    if swap["run"]:
        d, hi = m["diff"]["swap41-full"], m["rate"]["swap41.all"]["hi"]
        below = d["hi"] < 0
        swap["verdict"] = ("content" if below and hi <= SWAP_HI_MAX else "reduced" if below else "no_effect")
        swap["swap_pass"] = swap["verdict"] == "content"
        swap["swap_rate_hi"], swap["swap_minus_full_hi"] = hi, d["hi"]
    m["swap"] = swap
    return m


def legacy(a: argparse.Namespace, keep: set[str], out_band: set[str]) -> dict:
    samples = Path(a.samples[0])
    conds = {"orig_sft80": (Path(a.orig), "sft80"), "orig_sft120": (Path(a.orig), "sft120"),
             "full": (samples, "full"), "drop41": (samples, "drop41"), "drop27": (samples, "drop27")}
    data = {c: [r for r in rows_of(*src) if r["prompt_id"] in keep] for c, src in conds.items()}
    metrics: dict = {"n_prompts": len(keep), "n_prompts_out_of_band": len(out_band), "rate": {}, "diff": {}}
    for c, rows in data.items():
        for name, ci in rate_cis(rows, keep, out_band).items():
            metrics["rate"][f"{c}.{name}"] = ci
    for x, base in (("drop41", "full"), ("drop41", "drop27"), ("full", "drop27"), ("full", "orig_sft120")):
        metrics["diff"][f"{x}-{base}"] = diff_ci(data[x], data[base])
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, nargs="+")
    ap.add_argument("--orig", help="original sft80/sft120 samples run (12-02 mode)")
    ap.add_argument("--phase1b", action="store_true")
    ap.add_argument("--ref", help="12-02 samples run, reported beside the fresh references (phase1b)")
    a = ap.parse_args()
    keep, out_band = prompt_sets()
    if a.phase1b:
        data = discover([Path(s) for s in a.samples])
        if a.ref:
            data |= discover([Path(a.ref)], prefix="1202_")
        metrics, name = phase1b(data, keep, out_band), "phase1b_report"
    else:
        if not a.orig:
            ap.error("--orig is required without --phase1b")
        metrics, name = legacy(a, keep, out_band), "sft_ablation_report"
    run = RunDir(name, vars(a), root=REPO / "runs")
    run.write_json("metrics.json", metrics)
    print(run.path, json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()

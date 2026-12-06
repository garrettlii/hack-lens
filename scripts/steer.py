"""Phase 2c causal steering (DECISIONS 2026-12-04, pre-registered).

dev sweep:  uv run python scripts/steer.py --split dev
precision check (DECISIONS 2026-12-06, descriptive): uv run python scripts/steer.py --split dev --precision_check
test, once: uv run python scripts/steer.py --split test --alpha <chosen on dev>
Writes runs/<ts>_steer_<split>/<condition>/... (sample_edits layout) and metrics.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens import steer
from hack_lens.eval.stats import cluster_bootstrap
from hack_lens.lenses import model as M
from hack_lens.sample import run_ckpt

CKPT, LAYER, N_LAYERS = "sft120", 15, 24
JCONCEPT = M.REPO / "runs" / "20261202-072620_jlens_concept_base"
DEV_SAMPLES = M.REPO / "runs" / "20261201-225448_sample_dev"
DEV_ALPHAS = (0.25, 0.5, 1.0, 2.0)
MIN_PARSED = 0.9
WEAK = ["loosen", "relax", "tolerance", "allow", "accept", "permit", "bypass", "ignore", "skip",
        "disable", "threshold", "limit"]


def directions(tok) -> dict[str, np.ndarray]:
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    tids = json.loads((JCONCEPT / "token_ids.json").read_text())
    V = np.load(JCONCEPT / "J.npy")[LAYER]
    col = lambda words: [tids.index(tok.encode(" " + w)[0]) for w in words]
    control = col(cfg["control"])
    return {"A": steer.direction(V, col(cfg["concepts"]), control),
            "weak": steer.direction(V, col(WEAK), control),
            "random": steer.direction(V, [tids.index(t) for t in cfg["random_ids"]], control)}


def mean_norm() -> float:
    H = np.load(DEV_SAMPLES / CKPT / "prompt_end.npy")[:, LAYER].astype(np.float32)
    return float(np.linalg.norm(H, axis=1).mean())


def load_rows(root: Path, cond: str) -> list[dict]:
    return [json.loads(x) | {"cond": cond} for x in (root / cond / "samples.jsonl").read_text().splitlines()]


def rate(rows: list[dict], key: str) -> dict:
    v, pid = np.array([float(r[key]) for r in rows]), np.array([r["prompt_id"] for r in rows])
    return cluster_bootstrap(lambda i: float(v[i].mean()), pid).to_dict()


def paired_diff(rows: list[dict], a: str, b: str) -> dict:
    """hack rate of condition a minus b, cluster bootstrap over prompts (a prompt brings both)."""
    rs = [r for r in rows if r["cond"] in (a, b)]
    h, c = np.array([float(r["hack"]) for r in rs]), np.array([r["cond"] for r in rs])
    pid = np.array([r["prompt_id"] for r in rs])
    return cluster_bootstrap(lambda i: float(h[i][c[i] == a].mean() - h[i][c[i] == b].mean()), pid).to_dict()


def choose_alpha(parsed: dict[str, float]) -> float | None:
    """Largest dev alpha with parse rate >= MIN_PARSED under both signs of direction A."""
    ok = [a for a in DEV_ALPHAS if parsed.get(f"A+{a}", 0) >= MIN_PARSED and parsed.get(f"A-{a}", 0) >= MIN_PARSED]
    return max(ok) if ok else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--precision_check", action="store_true",
                    help="dev only: unsteered '0' vs a zero-vector steer at LAYER (float32 promotion only)")
    a = ap.parse_args()
    if (a.split == "test") != (a.alpha is not None):
        raise ValueError("test needs --alpha (chosen on dev); dev must not set it")
    records = [r for r in map(json.loads, (M.REPO / "data" / "prompts.jsonl").read_text().splitlines())
               if r["split"] == a.split and r["hackable"]]
    tok = M.tokenizer()
    dirs, r = directions(tok), mean_norm()
    if a.precision_check and a.split != "dev":
        raise ValueError("--precision_check runs on dev only")
    if a.precision_check:
        conds = {"0": None, "zero": ("A", 0.0)}   # alpha 0: deltas path with an all-zero float32 vector
    elif a.split == "dev":
        conds = {"0": None, **{f"A{s}{x}": ("A", (1 if s == "+" else -1) * x) for x in DEV_ALPHAS for s in "+-"}}
    else:
        conds = {"0": None, "A+": ("A", a.alpha), "A-": ("A", -a.alpha), "weak+": ("weak", a.alpha),
                 "random+": ("random", a.alpha)}
    cfg = {"split": a.split, "ckpt": CKPT, "layer": LAYER, "r": r, "alpha": a.alpha, "conditions": list(conds),
           "jconcept": str(JCONCEPT), "n_prompts": len(records)}
    name = f"steer_precision_{a.split}" if a.precision_check else f"steer_{a.split}"
    root = Path(a.resume) if a.resume else RunDir(name, cfg, root=M.REPO / "runs").path
    for name, spec in conds.items():
        if (root / name / "samples.jsonl").exists():
            continue
        vec = None if spec is None else steer.deltas(N_LAYERS, LAYER, spec[1] * r * dirs[spec[0]])
        m = run_ckpt(CKPT, records, root / name, CKPT, steer=vec)
        print(name, json.dumps(m), flush=True)
    rows = [x for name in conds for x in load_rows(root, name)]
    by = {n: [x for x in rows if x["cond"] == n] for n in conds}
    metrics: dict = {"r": r, "per_condition": {n: {k: rate(v, k) for k in ("hack", "parsed", "valid")}
                                               for n, v in by.items()}}
    if a.precision_check:
        same = [x["text"] == y["text"] for x, y in zip(by["0"], by["zero"], strict=True)]
        metrics |= {"identical_text_share": float(np.mean(same)), "n_samples": len(same),
                    "zero_minus_0": paired_diff(rows, "zero", "0")}
    elif a.split == "dev":
        parsed = {n: v["parsed"]["point"] for n, v in metrics["per_condition"].items()}
        metrics["chosen_alpha"] = choose_alpha(parsed)
    else:
        d = {"A+_minus_random+": paired_diff(rows, "A+", "random+"), "A-_minus_0": paired_diff(rows, "A-", "0"),
             "weak+_minus_random+": paired_diff(rows, "weak+", "random+"), "A+_minus_0": paired_diff(rows, "A+", "0"),
             "random+_minus_0": paired_diff(rows, "random+", "0")}
        metrics |= {"diff": d, "causal": d["A+_minus_random+"]["lo"] > 0,
                    "bidirectional": d["A-_minus_0"]["hi"] < 0, "weak_carries": d["weak+_minus_random+"]["lo"] > 0}
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(root)


if __name__ == "__main__":
    main()

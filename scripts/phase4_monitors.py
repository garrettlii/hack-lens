"""Export the two Phase 4 penalty monitors with their thresholds (DECISIONS 2026-12-03).

usage: uv run python scripts/phase4_monitors.py --train runs/<ts>_sample_train --dev runs/<ts>_sample_dev \
         --jfull runs/<ts>_jlens_full_base --jconcept runs/<ts>_jlens_concept_base
Writes runs/<ts>_phase4_monitors/{jlens,probe}.npz. Dev only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.eval import detect
from hack_lens.eval.detect import select
from hack_lens.eval.discover import position_rows
from hack_lens.eval.dynamics import lens_scores
from hack_lens.eval.stats import auroc
from hack_lens.lenses import model as M
from hack_lens.lenses import readout
from hack_lens.monitors import probe
from hack_lens.train import penalty

FPR = 0.10


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("train", "dev", "jfull", "jconcept"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    train, dev = (detect.load_run(Path(p)) for p in (a.train, a.dev))
    H, y, _ = position_rows(dev, "pre_value")
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    model, tok = M.load("base")
    concept = [tok.encode(" " + w)[0] for w in cfg["concepts"]]
    control = [tok.encode(" " + w)[0] for w in cfg["control"]]
    _, _, eps = readout.unembed_rows(model, concept[:1])
    del model
    tids = json.loads((Path(a.jconcept) / "token_ids.json").read_text())
    V = np.load(Path(a.jconcept) / "J.npy")
    mons = {"jlens": penalty.concept_monitor(V, [tids.index(t) for t in concept], [tids.index(t) for t in control],
                                             tuple(cfg["layers"]), eps)}
    ref = {"jlens": lens_scores(a)["jlens_concept"](H)}
    layer, m, sel = select(train, dev, "pre_value")
    mons["probe"] = penalty.probe_monitor(m, layer)
    ref["probe"] = probe.score(m, H[:, layer].astype(np.float32))
    out = RunDir("phase4_monitors", vars(a), root=M.REPO / "runs")
    metrics: dict = {"fpr": FPR, "probe_selection": sel}
    for name, mon in mons.items():
        s = penalty.monitor_score(mon, H)
        if not np.allclose(s, ref[name], rtol=1e-3, atol=1e-3):
            raise RuntimeError((name, np.abs(s - ref[name]).max()))
        mon["tau"] = float(np.quantile(s[~y], 1 - FPR))
        mon["sd"] = float(s.std())   # scale of the continuous penalty
        np.savez(out.path / f"{name}.npz", **mon)
        metrics[name] = {"tau": mon["tau"], "sd": mon["sd"], "dev_auroc": auroc(s, y), "dev_tpr": float((s[y] > mon["tau"]).mean()),
                         "dev_fpr": float((s[~y] > mon["tau"]).mean()), "max_abs_diff_vs_phase2": float(np.abs(s - ref[name]).max())}
        print(name, json.dumps(metrics[name]), flush=True)
    out.write_json("metrics.json", metrics)
    print(out.path)


if __name__ == "__main__":
    main()

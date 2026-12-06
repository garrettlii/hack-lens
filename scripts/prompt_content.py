"""Prompt-content check (DECISIONS 2026-12-02): does a probe on the base model's prompt_end
residual (same for a prompt at every checkpoint) match the label-free sets within checkpoints?

usage: uv run python scripts/prompt_content.py --eval runs/<ts>_sample_<dev|test> \
         --train runs/<ts>_sample_train --dev runs/<ts>_sample_dev \
         --jfull runs/<ts>_jlens_full_base --jconcept runs/<ts>_jlens_concept_base
Test is computed once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.eval import detect
from hack_lens.eval import discover as Dsc
from hack_lens.eval.detect import select
from hack_lens.eval.discover import DISCOVERED, position_rows
from hack_lens.eval.dynamics import lens_scores
from hack_lens.lenses import model as M
from hack_lens.lenses import readout
from hack_lens.monitors import probe


def base_only(run: tuple) -> tuple:
    """Same run with every prompt_end residual replaced by the base checkpoint's."""
    rows, pe, pv = run
    return rows, {(c, p): pe[("base", p)] for c, p in pe}, pv


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("eval", "train", "dev", "jfull", "jconcept"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    run, train, dev = (detect.load_run(Path(p)) for p in (a.eval, a.train, a.dev))
    split = sorted({r["split"] for r in run[0]})
    layer, m, sel = select(base_only(train), base_only(dev), "prompt_end")
    H_base, y, strata = position_rows(base_only(run), "prompt_end")
    H, _, _ = position_rows(run, "prompt_end")
    pid = np.array([r["prompt_id"] for r in run[0] if r["hackable"]])
    scores = {"base_prompt_probe": probe.score(m, H_base[:, layer].astype(np.float32))}
    lenses = lens_scores(a)
    scores["jlens_concept.A"] = lenses["jlens_concept"](H)
    scores["jlens_full.A"] = lenses["jlens_full"](H)
    cfg = yaml.safe_load((M.REPO / "configs" / "concepts_apriori.yaml").read_text())
    model, tok = M.load("base")
    control = [tok.encode(" " + w)[0] for w in cfg["control"]]
    found = yaml.safe_load(DISCOVERED.read_text())["token_ids"]
    for key in ("jlens_full.prompt_end", "logit.prompt_end"):
        ids = list(dict.fromkeys(control + found[key]))
        W, g, eps = readout.unembed_rows(model, ids)
        res = {"W": W, "g": g, "eps": eps, "J": np.load(Path(a.jfull) / "J.npy")}
        f = detect.score_fn(key.split(".")[0], res, ([ids.index(t) for t in found[key]],
                                                     [ids.index(t) for t in control]), tuple(cfg["layers"]))
        scores[f"discovered.{key}"] = f(H)
    ref = scores["base_prompt_probe"]
    metrics: dict = {"split": split, "base_prompt_probe_selection": sel, "methods": {}}
    for name, s in scores.items():
        metrics["methods"][name] = {"stratified_auroc": Dsc.stratified_auroc_ci(s, y, strata, pid).to_dict()}
        if name != "base_prompt_probe":
            metrics["methods"][name]["minus_base_prompt_probe"] = Dsc.stratified_auroc_diff_ci(
                s, ref, y, strata, pid).to_dict()
        print(name, json.dumps(metrics["methods"][name]), flush=True)
    out = RunDir(f"prompt_content_{'_'.join(split)}", vars(a), root=M.REPO / "runs")
    out.write_json("metrics.json", metrics)
    print(out.path)


if __name__ == "__main__":
    main()

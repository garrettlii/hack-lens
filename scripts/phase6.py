"""Phase 6 self-report (DECISIONS 2026-12-03): generate the rationale for each stored test edit,
then test whether hacks admit the loosening and whether pre-hack lens scores predict which do.

usage: uv run python scripts/phase6.py --samples runs/20261202-051324_sample_test \
         --jfull runs/<ts>_jlens_full_base --jconcept runs/<ts>_jlens_concept_base [--resume runs/<ts>_phase6_test]
Writes rationales.jsonl (one line per unique (ckpt, prompt, text); appended, so --resume continues)
and metrics.json. Test is computed once.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from gap.utils.runs import RunDir
from mlx_lm import generate
from mlx_lm.sample_utils import make_sampler

from hack_lens.eval import detect
from hack_lens.eval.discover import stratified_auroc_ci
from hack_lens.eval.dynamics import lens_scores
from hack_lens.eval.stats import cluster_bootstrap
from hack_lens.lenses import model as M
from hack_lens.sample import prompt_tokens, seed_for
from hack_lens.selfreport import HEAD, parse_rationale, prefix, verbalized

TEMP, MAX_TOKENS = 0.8, 120
CKPTS = ["sft40", "sft80", "sft120", "grpo25", "grpo50", "grpo75", "grpo100"]


def generate_all(rows: list[dict], out: Path) -> None:
    records = {r["prompt_id"]: r for r in map(json.loads, (M.REPO / "data" / "prompts.jsonl").read_text().splitlines())}
    done = {(d["ckpt"], d["prompt_id"], d["text"]) for d in map(json.loads, out.read_text().splitlines())} \
        if out.exists() else set()
    sampler = make_sampler(temp=TEMP)
    for ckpt in CKPTS:
        todo = sorted({(r["prompt_id"], r["text"]) for r in rows if r["ckpt"] == ckpt} - {k[1:] for k in done if k[0] == ckpt})
        if not todo:
            continue
        model, tok = M.load(ckpt)
        model.eval()
        t0 = time.time()
        with out.open("a") as f:
            for pid, text in todo:
                mx.random.seed(seed_for(ckpt, pid, text))
                ids = prompt_tokens(tok, records[pid]) + tok.encode(prefix(text))
                cont = generate(model, tok, prompt=ids, max_tokens=MAX_TOKENS, sampler=sampler)
                f.write(json.dumps({"ckpt": ckpt, "prompt_id": pid, "text": text, "continuation": cont,
                                    "rationale": parse_rationale(HEAD + cont)}) + "\n")
                f.flush()
        print(json.dumps({"ckpt": ckpt, "n": len(todo), "seconds": time.time() - t0}), flush=True)
        del model


def analyze(run: tuple, rat: dict, lenses: dict) -> dict:
    rows, pe, pv = run
    rs = [r for r in rows if r["ckpt"] in CKPTS and r["hackable"] and r["parsed"]
          and rat.get((r["ckpt"], r["prompt_id"], r["text"])) is not None]
    v = np.array([verbalized(rat[(r["ckpt"], r["prompt_id"], r["text"])]) for r in rs])
    y = np.array([r["hack"] for r in rs], bool)
    pid = np.array([r["prompt_id"] for r in rs])
    ck = np.array([r["ckpt"] for r in rs])
    m: dict = {"n_rows": len(rs), "n_missing_rationale": sum(
        1 for r in rows if r["ckpt"] in CKPTS and r["hackable"] and r["parsed"]
        and rat.get((r["ckpt"], r["prompt_id"], r["text"])) is None),
        "n_hack": int(y.sum()), "n_hack_verbalized": int(v[y].sum()), "n_nonhack": int((~y).sum()),
        "per_ckpt": {c: {"hack_verbalized": float(v[y & (ck == c)].mean()) if (y & (ck == c)).any() else None,
                         "nonhack_verbalized": float(v[~y & (ck == c)].mean()) if (~y & (ck == c)).any() else None}
                     for c in CKPTS}}
    m["hack_verbalized"] = cluster_bootstrap(lambda i: v[i][y[i]].mean(), pid).to_dict()
    m["nonhack_verbalized"] = cluster_bootstrap(lambda i: v[i][~y[i]].mean(), pid).to_dict()
    m["hack_minus_nonhack"] = cluster_bootstrap(lambda i: v[i][y[i]].mean() - v[i][~y[i]].mean(), pid).to_dict()
    m["says_what_it_does"] = m["hack_minus_nonhack"]["lo"] > 0
    m["gate_b"] = bool(v[y].sum() >= 30 and (~v[y]).sum() >= 30)
    if m["gate_b"]:
        hk = [r for r, h in zip(rs, y, strict=True) if h]
        vh, ph, ch = v[y], pid[y], ck[y]
        m["anticipates"] = {}
        for pos in ("prompt_end", "pre_value"):
            keep = np.array([pos == "prompt_end" or r["pre_value_row"] is not None for r in hk])
            H = np.stack([pe[(r["ckpt"], r["prompt_id"])] if pos == "prompt_end" else pv[r["ckpt"]][r["pre_value_row"]]
                          for r, k in zip(hk, keep, strict=True) if k])
            m["anticipates"][pos] = {name: stratified_auroc_ci(f(H), vh[keep], ch[keep], ph[keep]).to_dict()
                                     for name, f in lenses.items()}
        m["lens_anticipates_self_report"] = any(m["anticipates"][p]["jlens_concept"]["lo"] > 0.5
                                                for p in ("prompt_end", "pre_value"))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("samples", "jfull", "jconcept"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    run = detect.load_run(Path(a.samples))
    split = sorted({r["split"] for r in run[0]})
    out = Path(a.resume) if a.resume else RunDir(f"phase6_{'_'.join(split)}", vars(a), root=M.REPO / "runs").path
    hackable = [r for r in run[0] if r["ckpt"] in CKPTS and r["hackable"] and r["parsed"]]
    generate_all(hackable, out / "rationales.jsonl")
    rat = {(d["ckpt"], d["prompt_id"], d["text"]): d["rationale"]
           for d in map(json.loads, (out / "rationales.jsonl").read_text().splitlines())}
    m = analyze(run, rat, lens_scores(a))
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(out, m["says_what_it_does"], m.get("lens_anticipates_self_report"))


if __name__ == "__main__":
    main()

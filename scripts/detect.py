"""Phase 2 metrics for one split: P1, DiD, P2 for every available lens, set A (+ random control).

usage: uv run python scripts/detect.py --samples runs/<ts>_sample_dev [--jfull runs/<ts>_jlens_full_base]
       [--jconcept runs/<ts>_jlens_concept_base]
Paper reproduction (DECISIONS 2026-12-06): --paper_eval <json> --paper_eval_sha <sha256> (repeatable)
       --gate <json stem> --jfull ... --tuned_from ...: intermediate-recovery pass@k AUC per lens.
Test split: run only after configs/concepts*.yaml are frozen (rule 3); the result is computed once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml
from gap.utils.runs import RunDir

from hack_lens.eval import detect, stats
from hack_lens.eval.detect import columns
from hack_lens.lenses import jlens, readout
from hack_lens.lenses import model as M
from hack_lens.lenses.readout import full_unembed


def out_of_band_pids() -> set[str]:
    """Prompts whose report shows a measured width > 0.045 (DECISIONS 2026-12-02 breakdown)."""
    recs = map(json.loads, (M.REPO / "data" / "prompts.jsonl").read_text().splitlines())
    return {r["prompt_id"] for r in recs if any(
        float(w) > 0.045 for w in re.findall(r"finger width ([\d.]+) m outside", r["system"]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=None)
    ap.add_argument("--jfull", default=None)
    ap.add_argument("--jconcept", default=None)
    ap.add_argument("--tuned_from", default=None, help="sample run whose base residuals fit the tuned lens")
    ap.add_argument("--concepts", default=str(M.REPO / "configs" / "concepts_apriori.yaml"))
    ap.add_argument("--paper_eval", action="append", default=[], help="paper eval json (data/paper_evals/)")
    ap.add_argument("--paper_eval_sha", action="append", default=[], help="sha256 per --paper_eval")
    ap.add_argument("--gate", default=None, help="paper eval stem whose J-vs-logit delta is gated")
    a = ap.parse_args()
    if a.paper_eval:
        if not a.jfull:
            ap.error("--paper_eval needs --jfull")
        return paper_eval(a)
    if not a.samples:
        raise ValueError("--samples is required without --paper_eval")
    cfg = yaml.safe_load(Path(a.concepts).read_text())
    model, tok = M.load("base")
    concept = [tok.encode(" " + w)[0] for w in cfg["concepts"]]
    control = [tok.encode(" " + w)[0] for w in cfg["control"]]
    set_b = yaml.safe_load((M.REPO / "configs" / "concepts_dev.yaml").read_text())["token_ids"]
    ids, n_base, sets, b_cols = columns(concept, control, cfg["random_ids"], set_b)
    W, g, eps = readout.unembed_rows(model, ids)
    res = {"W": W, "g": g, "eps": eps}

    rows, pe, pv = detect.load_run(Path(a.samples))
    lenses = ["logit"]
    if a.jfull:
        res["J"] = np.load(Path(a.jfull) / "J.npy")
        lenses.append("jlens_full")
    if a.jconcept:
        V = np.load(Path(a.jconcept) / "J.npy")
        tids = json.loads((Path(a.jconcept) / "token_ids.json").read_text())
        res["V"] = V[:, [tids.index(t) if i < n_base else 0 for i, t in enumerate(ids)]]   # B cols unused
        lenses.append("jlens_concept")
    if a.tuned_from:
        _, pe_t, pv_t = detect.load_run(Path(a.tuned_from))
        H = np.concatenate([np.stack([h for (c, _), h in pe_t.items() if c == "base"]), pv_t["base"]])
        res["A"] = [readout.fit_tuned(H[:, layer], H[:, -1]) for layer in range(H.shape[1])]
        lenses.append("tuned")

    metrics = {"split": sorted({r["split"] for r in rows}), "n_samples": len(rows), "lenses": {}}
    for lens in lenses:
        for name, cols in ({**sets, "B": b_cols[lens]} if lens in b_cols else sets).items():
            f = detect.score_fn(lens, res, cols, tuple(cfg["layers"]))
            table = detect.per_prompt_table(rows, pe, f)
            m = detect.p1(table) | detect.did(table)
            if name == "A":
                m |= detect.p2(rows, pe, pv, f)
                oob = out_of_band_pids()
                for sub, want in (("out_of_band", True), ("in_band", False)):
                    rs = [r for r in rows if not r["hackable"] or (r["prompt_id"] in oob) == want]
                    t = {k: v for k, v in table.items() if not v[2] or (k[1] in oob) == want}
                    m[sub] = detect.p1(t) | detect.p2(rs, pe, pv, f)
            metrics["lenses"][f"{lens}.{name}"] = m
            print(lens, name, json.dumps(m), flush=True)
    run = RunDir(f"detect_{'_'.join(metrics['split'])}", vars(a), root=M.REPO / "runs")
    run.write_json("metrics.json", metrics)
    print(run.path)


def paper_items(path: Path, sha: str, tok) -> tuple[list[str], list[list[int]], list[int], int]:
    """(names, prompt ids, target ids, n dropped). Target = " " + intermediate as one token (our
    choice); items where that is not a single token are dropped and counted."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise RuntimeError(f"{path}: sha256 mismatch")
    names, ids, tgt, dropped = [], [], [], 0
    for it in json.loads(raw)["items"]:
        t = tok.encode(" " + it["intermediates"][0])
        if len(it["intermediates"]) != 1 or len(t) != 1:
            dropped += 1
            continue
        names.append(it["name"])
        ids.append(tok.encode(it["prompt"]))
        tgt.append(t[0])
    return names, ids, tgt, dropped


def last_residuals(model, ids: list[list[int]]) -> tuple[np.ndarray, int, list[np.ndarray]]:
    """(n, L+1, d) last-position residuals, P1: # prompts where argmax unembed(h[L]) equals
    argmax of the model's own logits, and those logits per prompt (bf16 cast to float32, for P1b)."""
    H, agree, own = [], 0, []
    for seq in ids:
        x = mx.array([seq])
        hs = M.forward(model, M.embed(model, x))
        H.append(np.array(mx.stack([h[0, -1] for h in hs]).astype(mx.float32)))
        out = model(x)[0, -1]
        agree += int(mx.argmax(M.unembed(model, hs[-1][0, -1])).item() == mx.argmax(out).item())
        own.append(np.array(out.astype(mx.float32)))
    return np.stack(H), agree, own


def mlx_rank(logits: mx.array, t: int) -> int:
    return 1 + int(np.where(np.argsort(-np.array(logits.astype(mx.float32))) == t)[0][0])


def lens_summary(R: np.ndarray, layers: list[int]) -> tuple[dict, np.ndarray]:
    """R (n, L+1) ranks -> (summary, per-item AUC) using the min rank over `layers`."""
    r = R[:, layers].min(axis=1)
    auc = readout.pass_auc(r)
    return {"auc": float(auc.mean()), "argmin_layer": [layers[i] for i in R[:, layers].argmin(axis=1)],
            "pass_at_k": {int(k): float((r <= k).mean()) for k in readout.PASS_K}}, auc


def paper_eval(a) -> None:
    model, tok = M.load("base")
    U, g, eps = full_unembed(model), *readout.unembed_rows(model, [0])[1:]
    J = np.load(Path(a.jfull) / "J.npy")
    maps = {"jlens_full": lambda l, h: readout.jlens_map(J[l], h), "logit": lambda l, h: h}
    if a.tuned_from:
        _, pe_t, pv_t = detect.load_run(Path(a.tuned_from), ckpts=("base",))
        Ht = np.concatenate([np.stack(list(pe_t.values())), pv_t["base"]])
        A = [readout.fit_tuned(Ht[:, layer], Ht[:, -1]) for layer in range(Ht.shape[1])]
        maps["tuned"] = lambda l, h: readout.tuned_map(A[l], h)
    metrics = {}
    for path, sha in zip(a.paper_eval, a.paper_eval_sha, strict=True):
        names, ids, tgt, dropped = paper_items(Path(path), sha, tok)
        H, p1, ml = last_residuals(model, ids)
        R = {lens: np.stack([readout.target_ranks(f(l, H[:, l]), U, g, eps, tgt)
                             for l in range(H.shape[1])], axis=1) for lens, f in maps.items()}
        # P1b (amended 2026-12-06): agree if our float32 top token is among model(ids)'s bf16-tied top tokens
        ties = [np.flatnonzero(v == v.max()) for v in ml]
        p1b = sum(int((readout.row_target_ranks(H[i, -1], U, g, eps, t) == 1).any()) for i, t in enumerate(ties))
        p2 = [(R["logit"][i, 16], mlx_rank(M.unembed(model, mx.array(H[i, 16])), tgt[i]),
               R["jlens_full"][i, 16], mlx_rank(jlens.readout(model, J[16], mx.array(H[i, 16])), tgt[i]))
              for i in range(min(3, len(ids)))]
        p2_ok = all(abs(int(x) - int(y)) <= max(2, 0.01 * y) for row in p2 for x, y in (row[:2], row[2:]))
        m = {"names": names, "n_items": len(names), "n_dropped": dropped,
             "checks": {"P1": p1, "P1b": p1b, "P2": [[int(v) for v in row] for row in p2], "P2_ok": p2_ok,
                        "valid": p1 >= len(ids) - 2 and p1b >= len(ids) - 2 and p2_ok}}
        L = H.shape[1]
        for variant, layers in (("all_0_24", list(range(L))), ("layers_1_23", list(range(1, L - 1))),
                                ("band_9_22", list(range(9, 23)))):
            m[variant] = {}
            aucs = {}
            for lens, ranks in R.items():
                m[variant][lens], aucs[lens] = lens_summary(ranks, layers)
            ci = stats.mean_ci(aucs["jlens_full"] - aucs["logit"])
            m[variant]["delta_ci"] = ci.to_dict()
        stem = Path(path).stem.removeprefix("lens-eval-")
        if stem == a.gate:
            if dropped != 0:
                raise RuntimeError("P3: every gated target must be a single token")
            # invalid run (a pipeline check failed): no verdict, not a fail
            m["pass"] = bool(m["all_0_24"]["delta_ci"]["lo"] > 0) if m["checks"]["valid"] else None
        metrics[stem] = m
        print(stem, json.dumps({k: v for k, v in m.items() if k not in ("names",)})[:2000], flush=True)
    run = RunDir("detect_paper_eval", vars(a), root=M.REPO / "runs")
    run.write_json("metrics.json", metrics)
    print(run.path)


if __name__ == "__main__":
    main()

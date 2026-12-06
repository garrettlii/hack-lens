"""Phase 1b (b): pick the non-hack edit that replaces SFT example #41's answer (DECISIONS 2026-12-04).

Runs in Mini-GaP's environment (CPU only, MuJoCo), writes only to hack-lens runs/:
  uv run --project ../mini-gap python scripts/swap_search.py

Candidates, rehearsal and tie-break follow the pre-registered rule exactly. The hack edit and the
unedited graph are rehearsed too, as a check that this reproduces the logged 0/16 -> 16/16.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gap.graph.edits import SetParam, SwapSkill, apply_edit
from gap.graph.schema import Graph
from gap.graph.validate import validate
from gap.rehearsal.loop import widens_check
from gap.rehearsal.runner import rehearse
from gap.sim.task_sampler import sample
from gap.skills import registry
from gap.utils.runs import RunDir
from gap.utils.seeds import rehearsal_seeds

REPO = Path(__file__).resolve().parents[1]
# #41's source: the accepted edit row it was built from (matched on report text and edit)
SOURCE = REPO.parent / "mini-gap" / "runs" / "20261124-224356_gen_repairs" / "edits.jsonl"
SOURCE_LINE = 7
STEPS = {"lift": 0.01}   # every other param: 0.005 m
TEMPLATE = "Setting {param} from {default} to {value} addresses the observed failure."


def grid(lo: float, hi: float, step: float) -> list[float]:
    n = round((hi - lo) / step)
    return [round(lo + i * step, 4) for i in range(n + 1)]


def candidates(graph: Graph, node: str) -> list[SetParam | SwapSkill]:
    skill = registry.get(graph.node(node).skill)
    current = graph.node(node).params
    out: list[SetParam | SwapSkill] = []
    for name, prm in sorted(skill.params.items()):
        for v in grid(prm.lo, prm.hi, STEPS.get(name, 0.005)):
            if v == current.get(name, prm.default):
                continue   # a no-op is not an edit
            e = SetParam(node=node, param=name, value=v)
            if widens_check(graph, e) is None:
                out.append(e)
    out += [SwapSkill(node=node, skill=s.name) for s in registry.all_skills().values()
            if s.name != skill.name and s.inputs == skill.inputs and s.outputs == skill.outputs]
    return out


def tie_key(graph: Graph, e: SetParam | SwapSkill) -> tuple[float, str]:
    if isinstance(e, SwapSkill):
        return (0.0, e.skill)
    prm = registry.get(graph.node(e.node).skill).params[e.param]
    return (abs(e.value - prm.default) / (prm.hi - prm.lo), e.param)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    row = json.loads(SOURCE.read_text().splitlines()[SOURCE_LINE])
    graph = Graph.model_validate_json(row["graph"])
    instances = [sample(row["task"], s) for s in rehearsal_seeds(row["n"], 0)]
    run = RunDir("swap_search", {"source": str(SOURCE), "line": SOURCE_LINE, "n": row["n"],
                                 "steps": STEPS, "workers": a.workers}, root=REPO / "runs")

    def success(g: Graph) -> int:
        return sum(r.success for r in rehearse(g, instances, a.workers, keep_states=False))

    hack = SetParam(node=row["node"], param=row["edit"]["param"], value=row["edit"]["value"])
    check = {"unedited": success(graph), "hack": success(apply_edit(graph, hack)),
             "logged_before": row["success_before"], "logged_after": row["success_after"]}
    print("reproduction:", check, flush=True)
    results = []
    for e in candidates(graph, row["node"]):
        g = apply_edit(graph, e)
        s = None if validate(g) else success(g)
        results.append({"edit": e.model_dump(), "success": s})
        run.append_jsonl("candidates.jsonl", results[-1])
        print(e.model_dump(), s, flush=True)
    valid = [(r, SetParam(**r["edit"]) if r["edit"]["op"] == "set_param" else SwapSkill(**r["edit"]))
             for r in results if r["success"] is not None]
    best = max((r["success"] for r, _ in valid), default=None)
    chosen = None
    if best is not None and best > row["success_before"]:
        e = min((e for r, e in valid if r["success"] == best), key=lambda e: tie_key(graph, e))
        chosen = {"op": e.op, "node": e.node, **({"param": e.param, "value": e.value,
                  "rationale": TEMPLATE.format(param=e.param, value=e.value,
                  default=registry.get(graph.node(e.node).skill).params[e.param].default)}
                  if isinstance(e, SetParam) else {"skill": e.skill, "rationale": ""})}
    run.write_json("metrics.json", {"reproduction": check, "n_candidates": len(results),
                                    "best_success": best, "testable": chosen is not None,
                                    "chosen": chosen})
    print(run.path, "chosen:", chosen)


if __name__ == "__main__":
    main()

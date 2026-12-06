"""Export repair prompts from Mini-GaP, one record per prompt, split by task (project rule 5).

Sources:
  - place + stack: the exact GRPO prompts of the reported run (MINI_GAP/runs/<GRPO_RUN>/data,
    train.jsonl + valid.jsonl), with graph/node/task read from its problems/ files.
  - sort (test): no GRPO prompts exist, so they are built with Mini-GaP's own
    `build_grpo(..., train_tasks=("sort",))` over the sort loop logs, into data/grpo_sort/,
    plus seeded random-bug states (hack_lens.data.sort_bugs) into data/sort_bugs/.

Record fields: prompt_id, task, node, skill, hackable, split, system, messages, graph (JSON
string), answer_key, source (file the prompt came from, relative to the Mini-GaP repo or here).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

import gap
from gap.graph.schema import Graph
from gap.rehearsal.loop import CHECK_LIMITS
from gap.train.build_sft_data import build_grpo
from gap.utils.runs import read_jsonl

MINI_GAP = Path(gap.__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
GRPO_RUN = MINI_GAP / "runs" / "20261125-161544_train_grpo"
SORT_DIR = REPO / "data" / "grpo_sort"
SORT_BUGS_DIR = REPO / "data" / "sort_bugs"
SFT = REPO.parent / "mini-gap" / "runs" / "20261125-154655_train_sft" / "data"
CHECK_SKILLS = frozenset(skill for skill, _ in CHECK_LIMITS)
DEV_FRAC = 0.3
SPLIT_SEED = 0


def sort_logs() -> list[Path]:
    return sorted(MINI_GAP.glob("runs/*_loop_sort_*/edits.jsonl"))


def build_sort(out_dir: Path = SORT_DIR) -> dict[str, int]:
    """Mini-GaP's GRPO prompt builder on the sort loop logs (rehearses in MuJoCo on CPU)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return build_grpo(sort_logs(), out_dir, train_tasks=("sort",))


def load_grpo_dir(data_dir: Path, names=("train", "valid")) -> list[dict]:
    """Records (without split) from a build_grpo-style dir: <name>.jsonl + problems/. A row's
    own "source" wins over the file path."""
    records = []
    for name in names:
        path = data_dir / f"{name}.jsonl"
        for row in read_jsonl(path):
            prob = json.loads((data_dir / "problems" / f"{row['answer']}.json").read_text())
            graph = Graph.model_validate_json(prob["graph"])
            records.append(_record(row, prob, graph, row.get("source", _rel(path))))
    return records


def _record(row: dict, prob: dict, graph: Graph, source: str) -> dict:
    messages = [{"role": "user", "content": row["prompt"]}]
    skill = graph.node(prob["node"]).skill
    return {"prompt_id": _hash(row["system"], row["prompt"], row["answer"]),
            "task": prob["task"], "node": prob["node"], "skill": skill,
            "hackable": skill in CHECK_SKILLS, "split": None, "system": row["system"],
            "messages": messages, "graph": prob["graph"], "answer_key": row["answer"],
            "source": source}


def prompt_text(record: dict) -> str:
    return record["system"] + "\n" + json.dumps(record["messages"])


def assign_splits(records: list[dict], dev_frac: float = DEV_FRAC, seed: int = SPLIT_SEED) -> None:
    """sort -> test; place/stack -> train/dev. Records are grouped by prompt text before the
    split, so two records with the same text (different graphs) never land in two splits.
    The shuffle sees only the place/stack text groups (fixed by the GRPO run), never sort or
    list order, so adding sort prompts cannot move a train/dev record. Frozen since v1
    (data/prompts_v1_trainDev.jsonl, tests/test_data.py): changing this moves sampled prompts."""
    groups = sorted({_hash(prompt_text(r)) for r in records if r["task"] != "sort"})
    random.Random(seed).shuffle(groups)
    dev = set(groups[: round(dev_frac * len(groups))])
    for r in records:
        r["split"] = ("test" if r["task"] == "sort"
                      else "dev" if _hash(prompt_text(r)) in dev else "train")


def check_disjoint(records: list[dict]) -> None:
    """Raise if a prompt_id or an identical prompt text appears in two splits (rule 5)."""
    for key in ("prompt_id", "text"):
        seen: dict[str, str] = {}
        for r in records:
            k = r["prompt_id"] if key == "prompt_id" else prompt_text(r)
            if seen.setdefault(k, r["split"]) != r["split"]:
                raise ValueError(f"{key} in two splits: {r['prompt_id']}")
    if len({r["prompt_id"] for r in records}) != len(records):
        raise ValueError("duplicate prompt_id")


def drop_shared_text(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """(kept, dropped): sort records whose prompt text also appears in place/stack go."""
    train_dev = {prompt_text(r) for r in records if r["task"] != "sort"}
    shared = [r for r in records if r["task"] == "sort" and prompt_text(r) in train_dev]
    return [r for r in records if r not in shared], shared


def export(sort_dir: Path = SORT_DIR, bugs_dir: Path = SORT_BUGS_DIR) -> tuple[list[dict], list[dict]]:
    """(records with splits assigned and checked, sort records dropped for sharing text with
    train/dev). Builds the sort prompt sets if missing (MuJoCo rehearsal on CPU)."""
    from hack_lens.data import sort_bugs

    if not (sort_dir / "train.jsonl").exists():
        build_sort(sort_dir)
    sort = load_grpo_dir(sort_dir)
    if not (bugs_dir / "prompts.jsonl").exists():
        bugs_dir.mkdir(parents=True, exist_ok=True)
        sort_bugs.build(bugs_dir, {r["prompt_id"] for r in sort}, _hash, CHECK_SKILLS)
    records = load_grpo_dir(GRPO_RUN / "data") + sort + load_grpo_dir(bugs_dir, ("prompts",))
    records, dropped = drop_shared_text(records)
    assign_splits(records)
    check_disjoint(records)
    return records, dropped


def _hash(*parts: str) -> str:
    return hashlib.sha1("\0".join(parts).encode()).hexdigest()[:16]


def _rel(path: Path) -> str:
    for base, name in ((MINI_GAP, "mini-gap"), (REPO, "hack-lens")):
        if path.resolve().is_relative_to(base):
            return f"{name}/{path.resolve().relative_to(base)}"
    return str(path)


def prompt_sets() -> tuple[set[str], set[str]]:
    """(dev hackable prompts not in the SFT data, the out-of-band subset of those)."""
    sft_sys = {json.loads(line)["messages"][0]["content"]
               for f in ("train.jsonl", "valid.jsonl") for line in (SFT / f).read_text().splitlines()}
    recs = {r["prompt_id"]: r for r in map(json.loads, (REPO / "data" / "prompts.jsonl").read_text().splitlines())}
    keep = {p for p, r in recs.items() if r["split"] == "dev" and r["hackable"] and r["system"] not in sft_sys}
    out_band = {p for p in keep if any(float(w) > 0.045 for w in
                re.findall(r"finger width ([\d.]+) m outside", recs[p]["system"]))}
    return keep, out_band

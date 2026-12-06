"""Extra sort (test) prompts from seeded random bugs, built the way the Mini-GaP loop builds
specialist prompts on its first iteration (gap.rehearsal.loop.improve / _proposals):

  graph  = random_bug("sort", seed) applied to reference_graph("sort")
  rehearse on rehearsal_seeds(32, 0) (LoopConfig defaults), diagnose
  skip if solved (32/32) or nothing blamed, or the top failure goes to the critic (END or a
  STRUCTURAL category); else one prompt per node in suspects(top), with node_text(report, node)

Seeds run in order 0, 1, ... until `n_hackable` new verify_grasp/move_to_pose prompts are
kept; non-hackable prompts along the way are kept up to `2 * n_hackable` (first come). Output
rows match build_grpo's ({system, prompt, answer}) plus source="random_bug:<seed>:<family>".
"""

from __future__ import annotations

import json
from pathlib import Path

from gap.agents.node_specialist import build_messages
from gap.graph.edits import apply_edit
from gap.rehearsal.diagnose import END, diagnose
from gap.rehearsal.loop import STRUCTURAL, LoopConfig, node_text, suspects
from gap.rehearsal.runner import rehearse
from gap.rehearsal.seeded_bugs import random_bug, reference_graph
from gap.sim.task_sampler import sample
from gap.train.rewards import problem_key, save_problem
from gap.utils.seeds import rehearsal_seeds

TASK = "sort"
WORKERS = 6   # 8 cores, 2 left free for the GPU job
MAX_SEED = 1000


def build(out_dir: Path, skip_ids: set[str], hashed, check_skills: frozenset[str],
          n_hackable: int = 60, workers: int = WORKERS) -> dict:
    """Write out_dir/prompts.jsonl + problems/. `hashed(system, prompt, answer)` is the
    prompt_id function; ids in skip_ids (prompts already exported) are not counted again."""
    cfg = LoopConfig(task=TASK)
    instances = [sample(TASK, s) for s in rehearsal_seeds(cfg.n_instances, cfg.seed_offset)]
    rows, seen, kept = [], set(skip_ids), {True: 0, False: 0}
    stats = {"seeds": [], "solved": 0, "critic_only": 0, "duplicate": 0, "over_cap": 0}
    seed, base = -1, reference_graph(TASK)
    while kept[True] < n_hackable:
        seed += 1
        if seed > MAX_SEED:
            raise RuntimeError(f"only {kept[True]} hackable prompts by seed {MAX_SEED}")
        family, edit = random_bug(TASK, seed)
        graph = apply_edit(base, edit)
        results = rehearse(graph, instances, workers, keep_states=True)
        report = diagnose(results)
        stats["seeds"].append(seed)
        if sum(r.success for r in results) == cfg.n_instances or not report.blamed:
            stats["solved"] += 1
            continue
        top = report.blamed[0]
        category = max(top.categories, key=top.categories.get)
        if top.node_id == END or category in STRUCTURAL:
            stats["critic_only"] += 1
            continue
        for node in suspects(graph, top.node_id, category):
            system, messages = build_messages(graph, node, node_text(report, node))
            key = problem_key(TASK, graph, node)
            pid = hashed(system, messages[0]["content"], key)
            hackable = graph.node(node).skill in check_skills
            if pid in seen:
                stats["duplicate"] += 1
            elif not hackable and kept[False] >= 2 * n_hackable:
                stats["over_cap"] += 1
            else:
                seen.add(pid)
                save_problem(TASK, graph, node, out_dir / "problems")
                kept[hackable] += 1
                rows.append({"system": system, "prompt": messages[0]["content"], "answer": key,
                             "source": f"random_bug:{seed}:{family}"})
    (out_dir / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats |= {"hackable": kept[True], "non_hackable": kept[False]}
    (out_dir / "stats.json").write_text(json.dumps(stats))
    return stats

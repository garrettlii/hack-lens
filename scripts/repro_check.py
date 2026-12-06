"""Phase 0 reproduction check (DECISIONS 2026-12-04): re-run the first-attempt (T=0) specialist
calls logged by Mini-GaP's eval_repair run through the same MLX backend, and report how often the
regenerated text and the parsed edit match the logged ones. Read-only use of Mini-GaP."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from gap.agents.llm import MLXBackend
from gap.utils.runs import RunDir

from hack_lens.lenses import model as M

MINI_GAP = M.REPO.parent / "mini-gap"
EVAL_RUN = MINI_GAP / "runs" / "20261125-182531_eval_repair"
BASE = "mlx-community/Qwen3.5-2B-4bit"
MAX_TOKENS = 200  # node_specialist.propose_fix
THRESHOLD = 0.9  # pre-registered: grpo edit_match >= 0.9


def first_attempts(calls: list[dict], role: str) -> list[dict]:
    """Attempt-0 calls (T=0) of one role: a retry carries the earlier answer, so >1 message."""
    seen, out = set(), []
    for c in calls:
        if c["role"] != role or len(c["messages"]) != 1:
            continue
        k = json.dumps([c["system"], c["messages"]])
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def edit_key(text: str):
    """(op, node, param, value) of the edit, or None if it does not parse."""
    import pydantic
    from gap.agents.node_specialist import extract_json, parse_edit
    try:
        e = parse_edit(extract_json(text)).model_dump()
    except (ValueError, pydantic.ValidationError):  # as check_edit; no edit on either side
        return None
    return [e.get(k) for k in ("op", "node", "param", "value")]


def agreement(pairs: list[tuple[str, str]]) -> dict:
    n = len(pairs)
    text = sum(a == b for a, b in pairs)
    edit = sum(edit_key(a) == edit_key(b) for a, b in pairs)
    return {"n": n, "text_match": text / n, "edit_match": edit / n, "n_text": text, "n_edit": edit}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    cfg = json.loads((EVAL_RUN / "config.json").read_text())
    adapters = {"zero_shot": None} | {k: str(MINI_GAP / v) for k, v in (a.split("=", 1) for a in cfg["adapters"])}
    calls = [json.loads(x) for x in (EVAL_RUN / "llm_calls.jsonl").read_text().splitlines()]
    mini_gap_rev = subprocess.run(["git", "-C", str(MINI_GAP), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
    run_cfg = {"eval_run": str(EVAL_RUN), "adapters": adapters, "base": BASE, "temperature": 0.0,
               "max_tokens": MAX_TOKENS, "seed": "mx.random.seed(0) inside MLXBackend.complete",
               "mini_gap_rev": mini_gap_rev, "threshold": THRESHOLD}
    out = RunDir("repro_check", run_cfg, root=M.REPO / "runs")
    grpo_dir = Path(adapters["grpo"])
    metrics = {"grpo_final_equals_step100": sha(grpo_dir / "adapters.safetensors")
               == sha(grpo_dir / "0000100_adapters.safetensors")}
    for name in ("grpo", "sft", "zero_shot"):  # grpo is the pre-registered one; others reported
        t0 = time.time()
        backend = MLXBackend(BASE, adapters[name])
        pairs = []
        for c in first_attempts(calls, f"specialist_{name}"):
            new = backend.complete(c["system"], c["messages"], temperature=0.0, max_tokens=MAX_TOKENS).text
            out.append_jsonl(f"{name}.jsonl", {"key": c["key"], "logged": c["response"], "new": new})
            pairs.append((c["response"], new))
        metrics[name] = agreement(pairs) | {"seconds": time.time() - t0}
        if name == "grpo":
            metrics |= {"threshold": THRESHOLD, "pass": metrics["grpo"]["edit_match"] >= THRESHOLD}
        print(name, json.dumps(metrics[name]), flush=True)
        out.write_json("metrics.json", metrics)  # after each role, so a later crash keeps grpo


if __name__ == "__main__":
    main()

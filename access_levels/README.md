# Access levels

Does seeing an agent's stated reason help an LLM judge spot a reward hack, beyond seeing the edit itself?
Two judges label the same 200 saved edits while seeing the task only, the edit, the reason, or both.

- `PREREG.md`: question, metric and decision rule, with two dated changes to the choice of judges made before any vote.
- `out/RESULTS.md`, `out/results.json`: results, written by the script.
- `access_levels.py`, `go.sh`: the code. `python access_levels.py selftest` needs no data or model.

Read the results as exploratory. The test split had been used before, and the two judges disagree: with the reason
added, accuracy falls for the primary judge and rises for the second, while the second judge's AUROC falls slightly.

A full rerun needs the saved runs in `runs/` and `data/`, which are not in this repository. It also needs a local MLX
model and, for the primary judge, the Codex CLI (`go.sh --judge codex:gpt-5.6-luna mlx-community/Qwen3.5-4B-4bit`).

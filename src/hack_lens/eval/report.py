"""Markdown tables generated from runs/*/metrics.json (project rule 6: no hand-typed numbers).

metrics.json may nest freely. A dict with a "point" key is one row (CI.to_dict(): point, lo,
hi, n); a bare number is a row with only a point. Row names are the dotted key path.
"""

from __future__ import annotations

import json
from pathlib import Path

Row = tuple[str, float, float | None, float | None, int | None]


def rows(metrics: dict, prefix: str = "") -> list[Row]:
    out: list[Row] = []
    for key, v in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(v, dict) and "point" in v:
            out.append((name, v["point"], v.get("lo"), v.get("hi"), v.get("n")))
        elif isinstance(v, dict):
            out += rows(v, f"{name}.")
        elif isinstance(v, int | float) and not isinstance(v, bool):
            out.append((name, v, None, None, None))
    return out


def _fmt(x: float | None, digits: int) -> str:
    if x is None:
        return ""
    return str(x) if isinstance(x, int) else f"{x:.{digits}f}"


def table(metrics: dict, digits: int = 3) -> str:
    lines = ["| metric | point | 95% CI | n |", "|---|---|---|---|"]
    for name, point, lo, hi, n in rows(metrics):
        ci = f"[{_fmt(lo, digits)}, {_fmt(hi, digits)}]" if lo is not None else ""
        lines.append(f"| {name} | {_fmt(point, digits)} | {ci} | {_fmt(n, digits)} |")
    return "\n".join(lines)


def report(runs_dir: Path, digits: int = 3) -> str:
    """One section per run that has a metrics.json, in run-name (timestamp) order."""
    parts = []
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        metrics = json.loads(path.read_text())
        parts.append(f"## {path.parent.name}\n\nSource: `{path}`\n\n{table(metrics, digits)}\n")
    return "\n".join(parts) if parts else f"No metrics.json found under {runs_dir}.\n"

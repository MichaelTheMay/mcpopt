"""Rebuild every paper table and figure from frozen run logs.

Reads only what is on disk under ``runs/``. No network, no API key, no model
calls: if this script needs any of those, a run failed to persist something it
should have and that is the bug.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mcpopt.report import (
    ReportScope,
    edit_taxonomy_table,
    eval_set_table,
    optimization_curve_data,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def regenerate(runs: Path, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    candidate_rows: list[dict[str, Any]] = []
    for log in sorted(runs.rglob("candidates.jsonl")):
        candidate_rows.extend(load_jsonl(log))
    if candidate_rows:
        p = out / "table4_edit_taxonomy.md"
        p.write_text(edit_taxonomy_table(candidate_rows), encoding="utf-8")
        written.append(p)

    eval_stats = {
        stats_file.parent.name: load_json(stats_file)
        for stats_file in sorted(runs.rglob("eval_stats.json"))
    }
    if eval_stats:
        p = out / "table1_eval_sets.md"
        p.write_text(eval_set_table(eval_stats), encoding="utf-8")
        written.append(p)

    for curve_file in sorted(runs.rglob("curve.json")):
        data = load_json(curve_file)
        if not data:
            continue
        p = out / f"fig2_curve_{curve_file.parent.name}.json"
        p.write_text(
            json.dumps(
                optimization_curve_data(
                    data.get("selection_accuracy", []), data.get("accepted_at", [])
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        written.append(p)

    manifest = out / "MANIFEST.json"
    manifest.write_text(
        json.dumps(
            {
                "scope": str(ReportScope.PAPER),
                "source": str(runs),
                "generated": [p.name for p in written],
                "candidate_rows": len(candidate_rows),
                "servers": sorted(eval_stats),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return [*written, manifest]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs", type=Path)
    parser.add_argument("--out", default="paper/generated", type=Path)
    args = parser.parse_args()

    written = regenerate(args.runs, args.out)
    if len(written) <= 1:
        print(f"nothing to regenerate from {args.runs}: no run logs found")
    for p in written:
        print(p)


if __name__ == "__main__":
    main()

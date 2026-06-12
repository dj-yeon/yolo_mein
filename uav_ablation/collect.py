from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .config import ROOT, resolve_path
from .utils import read_json


def _flatten(prefix: str, value: Any, output: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            _flatten(next_prefix, item, output)
    elif isinstance(value, (str, int, float, bool)) or value is None:
        output[prefix] = value


def collect(project: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not project.exists():
        return rows
    for run_dir in sorted(path for path in project.iterdir() if path.is_dir()):
        status = read_json(run_dir / "status.json", {})
        if not status:
            continue
        row: dict[str, Any] = {
            "name": run_dir.name,
            "state": status.get("state"),
            "description": status.get("description"),
        }
        experiment = read_json(run_dir / "experiment.json", {})
        metrics = read_json(run_dir / "metrics.json", {})
        _flatten("experiment", experiment, row)
        _flatten("metrics", metrics, row)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect all ablation results into one CSV")
    parser.add_argument("--project", default="runs/visdrone_ablation")
    parser.add_argument("--output")
    args = parser.parse_args()

    project = resolve_path(args.project)
    output = Path(args.output).resolve() if args.output else project / "summary.csv"
    rows = collect(project)
    if not rows:
        print(f"No runs found under {project}")
        return
    columns = sorted({key for row in rows for key in row})
    preferred = ["name", "state", "description"]
    columns = preferred + [column for column in columns if column not in preferred]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {output}")


if __name__ == "__main__":
    main()


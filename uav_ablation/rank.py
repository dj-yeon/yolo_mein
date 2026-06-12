from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .config import resolve_path
from .utils import read_json


METRIC_ALIASES = {
    "map": "metrics/mAP50-95(B)",
    "map50": "metrics/mAP50(B)",
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "fitness": "fitness",
}


def metric_value(metrics: dict[str, Any], metric: str) -> float | None:
    validation = metrics.get("validation", {})
    key = METRIC_ALIASES.get(metric, metric)
    value = validation.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank completed tuning runs")
    parser.add_argument("--project", default="runs/visdrone_tuning")
    parser.add_argument("--metric", default="map", help="map, map50, precision, recall, fitness, or a raw key")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    project = resolve_path(args.project)
    rows: list[tuple[str, float, str]] = []
    if project.exists():
        for run_dir in project.iterdir():
            if not run_dir.is_dir():
                continue
            status = read_json(run_dir / "status.json", {})
            metrics = read_json(run_dir / "metrics.json", {})
            if status.get("state") != "completed":
                continue
            value = metric_value(metrics, args.metric)
            if value is not None:
                rows.append((run_dir.name, value, status.get("description", "")))

    rows.sort(key=lambda row: row[1], reverse=True)
    if not rows:
        print(f"No completed runs with metric '{args.metric}' under {project}")
        return

    print(f"{'rank':>4}  {'name':32}  {args.metric:>10}  description")
    for rank, (name, value, description) in enumerate(rows[: args.top], start=1):
        print(f"{rank:>4}  {name:32}  {value:>10.5f}  {description}")


if __name__ == "__main__":
    main()


from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = resolve_path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def resolve_path(path: str | Path, base: Path = ROOT) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(path))))
    return expanded if expanded.is_absolute() else (base / expanded).resolve()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest = load_yaml(path)
    if manifest.get("version") != 1:
        raise ValueError("Only experiment manifest version 1 is supported")
    experiments = manifest.get("experiments")
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("Manifest must contain a non-empty experiments list")
    names = [item.get("name") for item in experiments]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("Every experiment must have a unique non-empty name")
    return manifest


def list_experiments(
    manifest: dict[str, Any],
    group: str | None = None,
    names: set[str] | None = None,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    defaults = manifest.get("defaults", {})
    for raw in manifest["experiments"]:
        if group and group not in raw.get("groups", []):
            continue
        if names and raw["name"] not in names:
            continue
        selected.append(deep_merge(defaults, raw))
    if names:
        found = {item["name"] for item in selected}
        missing = sorted(names - found)
        if missing:
            raise KeyError(f"Unknown or filtered experiment(s): {', '.join(missing)}")
    return selected


def get_experiment(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    matches = list_experiments(manifest, names={name})
    return matches[0]


def expand_environment(value: Any) -> Any:
    if isinstance(value, str):
        expanded = os.path.expandvars(os.path.expanduser(value))
        if "$" in expanded:
            raise ValueError(f"Unresolved environment variable in: {value}")
        return expanded
    if isinstance(value, list):
        return [expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: expand_environment(item) for key, item in value.items()}
    return value


def materialize_dataset_config(source: str | Path, destination: str | Path) -> Path:
    source_path = resolve_path(source)
    with source_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config = expand_environment(config)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with destination_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=False)
    return destination_path.resolve()


def experiment_run_dir(experiment: dict[str, Any]) -> Path:
    return resolve_path(experiment["project"]) / experiment["name"]


from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Any

from .benchmark import benchmark_yolo
from .config import (
    ROOT,
    experiment_run_dir,
    get_experiment,
    load_manifest,
    materialize_dataset_config,
    resolve_path,
)
from .utils import environment_info, read_json, utc_now, write_json


def _apply_cli_overrides(experiment: dict[str, Any], args: argparse.Namespace) -> None:
    train = experiment.setdefault("train", {})
    for key in ("epochs", "imgsz", "batch", "workers", "seed"):
        value = getattr(args, key)
        if value is not None:
            train[key] = value
    if args.run_suffix:
        experiment["name"] = f"{experiment['name']}_{args.run_suffix}"
    if args.data:
        experiment["data"] = args.data
    if args.project:
        experiment["project"] = args.project
    if args.no_benchmark:
        experiment.setdefault("benchmark", {})["enabled"] = False


def _status_payload(experiment: dict[str, Any], state: str) -> dict[str, Any]:
    return {
        "name": experiment["name"],
        "state": state,
        "updated_at": utc_now(),
        "description": experiment.get("description"),
        "model": experiment.get("model"),
        "loss": experiment.get("loss", {"mode": "ciou"}),
    }


def run_experiment(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    experiment = get_experiment(manifest, args.name)
    _apply_cli_overrides(experiment, args)
    run_dir = experiment_run_dir(experiment)
    status_path = run_dir / "status.json"
    previous = read_json(status_path, {})

    if previous.get("state") == "completed" and not args.force:
        print(f"[skip] {args.name} is already completed: {run_dir}")
        return 0

    if args.dry_run:
        print(json.dumps(experiment, indent=2))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    status = _status_payload(experiment, "running")
    status["started_at"] = utc_now()
    status["environment"] = environment_info()
    write_json(status_path, status)
    write_json(run_dir / "experiment.json", experiment)

    try:
        from .registry import register_ultralytics_extensions

        loss_config = register_ultralytics_extensions(experiment.get("loss"))
        from ultralytics import YOLO

        data_path = materialize_dataset_config(
            experiment["data"],
            run_dir / "resolved_data.yaml",
        )
        last_weights = run_dir / "weights" / "last.pt"
        should_resume = args.resume and last_weights.exists()

        if should_resume:
            print(f"[resume] {args.name} from {last_weights}")
            model = YOLO(last_weights)
            model.train(resume=True, device=args.device)
        else:
            model_path = resolve_path(experiment["model"])
            model = YOLO(model_path, task="detect")
            pretrained = experiment.get("pretrained")
            if pretrained:
                pretrained_path = (
                    str(resolve_path(pretrained))
                    if Path(str(pretrained)).exists()
                    else str(pretrained)
                )
                model.load(pretrained_path)

            train_args = dict(experiment.get("train", {}))
            for reserved in ("data", "project", "name", "exist_ok", "device", "resume"):
                train_args.pop(reserved, None)
            model.train(
                data=str(data_path),
                project=str(resolve_path(experiment["project"])),
                name=experiment["name"],
                exist_ok=True,
                device=args.device,
                **train_args,
            )

        best_weights = run_dir / "weights" / "best.pt"
        selected_weights = best_weights if best_weights.exists() else last_weights
        if not selected_weights.exists():
            raise FileNotFoundError(f"No trained weights found in {run_dir / 'weights'}")

        evaluated = YOLO(selected_weights)
        validation_args = dict(experiment.get("validation", {}))
        for reserved in ("data", "project", "name", "exist_ok", "device", "split"):
            validation_args.pop(reserved, None)
        validation = evaluated.val(
            data=str(data_path),
            device=args.device,
            split="val",
            project=str(run_dir),
            name="validation",
            exist_ok=True,
            **validation_args,
        )
        metrics: dict[str, Any] = {
            "weights": str(selected_weights),
            "box_loss": loss_config.__dict__,
            "validation": validation.results_dict,
            "validation_speed_ms": getattr(validation, "speed", {}),
        }

        benchmark_config = dict(experiment.get("benchmark", {}))
        if benchmark_config.pop("enabled", False):
            metrics["benchmark"] = benchmark_yolo(
                evaluated,
                device=args.device,
                **benchmark_config,
            )
        write_json(run_dir / "metrics.json", metrics)

        status = _status_payload(experiment, "completed")
        status["completed_at"] = utc_now()
        status["weights"] = str(selected_weights)
        write_json(status_path, status)
        print(f"[done] {args.name}: {run_dir}")
        return 0
    except Exception as error:
        status = _status_payload(experiment, "failed")
        status["failed_at"] = utc_now()
        status["error"] = f"{type(error).__name__}: {error}"
        status["traceback"] = traceback.format_exc()
        write_json(status_path, status)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one UAV detection ablation")
    parser.add_argument("--manifest", default=str(ROOT / "configs/experiments.yaml"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--data")
    parser.add_argument("--project")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-suffix")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-benchmark", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    raise SystemExit(run_experiment(build_parser().parse_args()))


if __name__ == "__main__":
    main()

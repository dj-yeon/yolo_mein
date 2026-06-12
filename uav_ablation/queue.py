from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .config import ROOT, list_experiments, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an experiment shard sequentially on one GPU")
    parser.add_argument("--manifest", default=str(ROOT / "configs/experiments.yaml"))
    parser.add_argument("--group", default="core")
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--data")
    parser.add_argument("--project")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-suffix")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-benchmark", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")

    manifest = load_manifest(args.manifest)
    selected = list_experiments(
        manifest,
        group=None if args.names else args.group,
        names=set(args.names) if args.names else None,
    )
    shard = [
        experiment for index, experiment in enumerate(selected)
        if index % args.num_shards == args.shard_index
    ]
    print(
        f"[queue] GPU {args.gpu}, shard {args.shard_index + 1}/{args.num_shards}: "
        f"{', '.join(item['name'] for item in shard) or '(empty)'}",
        flush=True,
    )

    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    failures: list[str] = []
    for experiment in shard:
        command = [
            sys.executable,
            "-m",
            "uav_ablation.train",
            "--manifest",
            str(Path(args.manifest).resolve()),
            "--name",
            experiment["name"],
            "--device",
            "0",
        ]
        for option in (
            "data",
            "project",
            "epochs",
            "imgsz",
            "batch",
            "workers",
            "seed",
            "run_suffix",
        ):
            value = getattr(args, option)
            if value is not None:
                command.extend([f"--{option.replace('_', '-')}", str(value)])
        if args.force:
            command.append("--force")
        if args.no_resume:
            command.append("--no-resume")
        if args.no_benchmark:
            command.append("--no-benchmark")

        print(f"[start] {experiment['name']} on physical GPU {args.gpu}", flush=True)
        result = subprocess.run(command, env=environment, cwd=ROOT, check=False)
        if result.returncode:
            failures.append(experiment["name"])
            print(f"[failed] {experiment['name']} (exit {result.returncode})", flush=True)
            if not args.keep_going:
                raise SystemExit(result.returncode)

    if failures:
        print(f"[queue failed] {', '.join(failures)}", flush=True)
        raise SystemExit(1)
    print(f"[queue done] physical GPU {args.gpu}", flush=True)


if __name__ == "__main__":
    main()

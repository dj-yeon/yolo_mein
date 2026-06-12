from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .utils import jsonable


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _summary(samples_ms: list[float]) -> dict[str, float]:
    values = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "fps_from_mean": float(1000.0 / values.mean()),
    }


def benchmark_yolo(
    yolo: Any,
    imgsz: int,
    device: str = "0",
    warmup: int = 50,
    runs: int = 300,
    half: bool = True,
    max_det: int = 500,
) -> dict[str, Any]:
    torch_device = torch.device(f"cuda:{device}" if torch.cuda.is_available() else "cpu")
    use_half = bool(half and torch_device.type == "cuda")
    network = yolo.model.to(torch_device).eval()
    architecture_parameters = sum(parameter.numel() for parameter in network.parameters())
    try:
        from ultralytics.utils.torch_utils import get_flops

        architecture_gflops = float(get_flops(network, imgsz=imgsz))
    except (ImportError, TypeError, RuntimeError):
        architecture_gflops = None
    if hasattr(network, "fuse"):
        network.fuse(verbose=False)
    if use_half:
        network.half()
    else:
        network.float()
    dtype = torch.float16 if use_half else torch.float32
    sample = torch.rand(1, 3, imgsz, imgsz, device=torch_device, dtype=dtype)

    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_device)

    with torch.inference_mode():
        for _ in range(warmup):
            network(sample)
        _sync(torch_device)
        network_samples = []
        for _ in range(runs):
            start = time.perf_counter()
            network(sample)
            _sync(torch_device)
            network_samples.append((time.perf_counter() - start) * 1000.0)

        # Ultralytics predictor adds its tensor preprocessing and NMS/postprocessing.
        predict_sample = sample.float()
        for _ in range(min(warmup, 20)):
            yolo.predict(
                source=predict_sample,
                imgsz=imgsz,
                device=device,
                half=use_half,
                verbose=False,
                max_det=max_det,
            )
        _sync(torch_device)
        predictor_samples = []
        for _ in range(runs):
            start = time.perf_counter()
            yolo.predict(
                source=predict_sample,
                imgsz=imgsz,
                device=device,
                half=use_half,
                verbose=False,
                max_det=max_det,
            )
            _sync(torch_device)
            predictor_samples.append((time.perf_counter() - start) * 1000.0)

    inference_parameters = sum(parameter.numel() for parameter in network.parameters())
    peak_memory = (
        int(torch.cuda.max_memory_allocated(torch_device))
        if torch_device.type == "cuda"
        else None
    )
    return {
        "protocol": {
            "batch": 1,
            "imgsz": imgsz,
            "warmup": warmup,
            "runs": runs,
            "precision": "fp16" if use_half else "fp32",
            "network_scope": "model forward only",
            "predictor_scope": "tensor preprocessing + model forward + NMS/postprocess",
        },
        "parameters": architecture_parameters,
        "gflops": architecture_gflops,
        "inference_parameters": inference_parameters,
        "network": _summary(network_samples),
        "predictor": _summary(predictor_samples),
        "peak_gpu_memory_bytes": peak_memory,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a trained ablation checkpoint")
    parser.add_argument("weights", type=Path)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--max-det", type=int, default=500)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    from .registry import register_ultralytics_extensions

    register_ultralytics_extensions({"mode": "adaptive"})
    from ultralytics import YOLO

    model = YOLO(args.weights)
    result = benchmark_yolo(
        model,
        imgsz=args.imgsz,
        device=args.device,
        warmup=args.warmup,
        runs=args.runs,
        half=not args.fp32,
        max_det=args.max_det,
    )
    print(json.dumps(jsonable(result), indent=2))


if __name__ == "__main__":
    main()

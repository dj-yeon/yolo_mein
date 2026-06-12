#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$ROOT/.ultralytics}"

echo "project: $ROOT"
echo "host: $(hostname)"
echo "python: $(command -v python || true)"
echo "tmux: $(command -v tmux || true)"
echo

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free \
    --format=csv,noheader
else
  echo "nvidia-smi: not found"
fi

echo
python - <<'PY'
import os
import sys

print("python_version:", sys.version.replace("\n", " "))
print("cuda_visible_devices:", os.environ.get("CUDA_VISIBLE_DEVICES"))
try:
    import torch
except ImportError:
    print("torch: not installed")
    raise SystemExit(1)

print("torch:", torch.__version__)
print("torch_cuda_build:", torch.version.cuda)
print("cuda_available:", torch.cuda.is_available())
print("visible_gpu_count:", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print(f"gpu_{index}:", torch.cuda.get_device_name(index))

if torch.version.cuda is None:
    raise SystemExit("Installed PyTorch is a CPU-only build")
if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA build exists but no GPU is visible. Run this check inside an allocated GPU node."
    )
PY

echo
if [[ -n "${VISDRONE_ROOT:-}" ]]; then
  echo "VISDRONE_ROOT: $VISDRONE_ROOT"
  test -d "$VISDRONE_ROOT/images/train" || echo "warning: images/train not found"
  test -d "$VISDRONE_ROOT/labels/train" || echo "warning: labels/train not found"
else
  echo "VISDRONE_ROOT: not set"
fi

if [[ -f "$ROOT/yolov8s.pt" ]]; then
  echo "pretrained weight: $ROOT/yolov8s.pt"
else
  echo "pretrained weight: not found locally; Ultralytics will try to download yolov8s.pt"
fi


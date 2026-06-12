#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV="${VENV:-$ROOT/.venv}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$ROOT/.ultralytics}"

if ! "$PYTHON_BIN" -c "import torch; assert torch.version.cuda is not None" >/dev/null 2>&1; then
  cat >&2 <<'EOF'
CUDA-enabled PyTorch is not available in the selected Python environment.
Load the server CUDA/PyTorch module or install the matching PyTorch build first,
then run this setup script again.
EOF
  exit 1
fi

"$PYTHON_BIN" -m venv "$VENV" --system-site-packages
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "$ROOT"

python - <<'PY'
import torch
import ultralytics

print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("gpu visible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
print("ultralytics:", ultralytics.__version__)
PY

echo "Environment ready: source $VENV/bin/activate"

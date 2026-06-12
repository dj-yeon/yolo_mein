#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$ROOT/.ultralytics}"
MANIFEST="$ROOT/configs/experiments.yaml"
GROUP="core"
GPUS="0"
SESSION="uav-$(date +%Y%m%d-%H%M%S)"
DATA=""
PROJECT=""
EXTRA=()

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --gpus 0,1,2,3       Physical GPU IDs (default: 0)
  --group core         core, loss, full, or sensitivity
  --session NAME       tmux session name
  --manifest PATH      Experiment manifest
  --data PATH          Override dataset YAML
  --project PATH       Override output project directory
  --epochs N           Override epochs for smoke tests
  --imgsz N            Override image size
  --batch N            Override batch size
  --workers N          Override dataloader workers
  --seed N             Override random seed
  --run-suffix TEXT    Append suffix to every run directory
  --force              Re-run completed experiments
  --no-resume          Do not resume from last.pt
  --no-benchmark       Skip latency benchmark
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --group) GROUP="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --epochs|--imgsz|--batch|--workers|--seed|--run-suffix)
      EXTRA+=("$1" "$2")
      shift 2
      ;;
    --force|--no-resume|--no-benchmark)
      EXTRA+=("$1")
      shift
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

command -v tmux >/dev/null || { echo "tmux is not installed" >&2; exit 1; }
PYTHON_BIN="$(command -v python)"
[[ -n "$PYTHON_BIN" ]] || { echo "Activate the project Python environment first" >&2; exit 1; }

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
NUM_SHARDS="${#GPU_LIST[@]}"
[[ "$NUM_SHARDS" -gt 0 ]] || { echo "No GPUs supplied" >&2; exit 1; }

for INDEX in "${!GPU_LIST[@]}"; do
  GPU="${GPU_LIST[$INDEX]}"
  COMMAND=(
    "$PYTHON_BIN" -m uav_ablation.queue
    --manifest "$MANIFEST"
    --group "$GROUP"
    --gpu "$GPU"
    --shard-index "$INDEX"
    --num-shards "$NUM_SHARDS"
    --keep-going
  )
  [[ -z "$DATA" ]] || COMMAND+=(--data "$DATA")
  [[ -z "$PROJECT" ]] || COMMAND+=(--project "$PROJECT")
  COMMAND+=("${EXTRA[@]}")

  printf -v COMMAND_STRING '%q ' "${COMMAND[@]}"
  printf -v ROOT_QUOTED '%q' "$ROOT"
  WINDOW="gpu-${GPU}"
  if [[ "$INDEX" -eq 0 ]]; then
    tmux new-session -d -s "$SESSION" -n "$WINDOW" \
      "cd $ROOT_QUOTED && $COMMAND_STRING"
  else
    tmux new-window -t "$SESSION" -n "$WINDOW" \
      "cd $ROOT_QUOTED && $COMMAND_STRING"
  fi
done

tmux set-option -t "$SESSION" remain-on-exit on
echo "Started session: $SESSION"
echo "Attach: tmux attach -t $SESSION"
echo "Results: python -m uav_ablation.collect"

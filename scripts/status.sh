#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="${1:-$ROOT/runs/visdrone_ablation}"

python -m uav_ablation.collect --project "$PROJECT"

for STATUS in "$PROJECT"/*/status.json; do
  [[ -e "$STATUS" ]] || continue
  python - "$STATUS" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as handle:
    status = json.load(handle)
print(f"{status.get('name', '?'):32} {status.get('state', '?'):10} {status.get('error', '')}")
PY
done


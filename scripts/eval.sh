#!/usr/bin/env bash
# Usage: bash scripts/eval.sh <task> <ckpt> [extra args]
#   bash scripts/eval.sh rt records/runs/<run>/ckpt_400000.pt --variant ph --fixes wx,cv
set -euo pipefail
cd "$(dirname "$0")/.."

TASK="${1:?task: lt|gs|rt}"
CKPT="${2:?checkpoint path}"
shift 2

PYTHON="${PYTHON:-python}"
export PYTHONPATH=src
exec "$PYTHON" -m sem2rl.evaluate --task "$TASK" --ckpt "$CKPT" "$@"

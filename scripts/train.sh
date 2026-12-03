#!/usr/bin/env bash
# Usage: bash scripts/train.sh <task> <seed> [extra args]
#   LT: bash scripts/train.sh lt 0
#   GS: bash scripts/train.sh gs 0
#   RT: bash scripts/train.sh rt 0 --variant ph --fixes wx,cv
set -euo pipefail
cd "$(dirname "$0")/.."

TASK="${1:?task: lt|gs|rt}"
SEED="${2:?seed}"
shift 2

PYTHON="${PYTHON:-python}"
export PYTHONPATH=src
exec "$PYTHON" -m sem2rl.train --task "$TASK" --seed "$SEED" "$@"

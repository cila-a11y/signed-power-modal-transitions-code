#!/usr/bin/env bash
set -euo pipefail

PRIMARY_FILE=$1
CALIBRATION_DIR=$2
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

PYTHONPATH="$REPO_ROOT/application/src" \
  "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/application/src/null_calibration_worker.py" \
  --primary "$PRIMARY_FILE" \
  --output-dir "$CALIBRATION_DIR" \
  --worker "$SLURM_PROCID" \
  --workers 128 \
  --replications 1000000


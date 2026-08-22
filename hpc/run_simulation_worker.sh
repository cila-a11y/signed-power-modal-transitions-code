#!/usr/bin/env bash
set -euo pipefail

RUN_DIR=$1
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

"$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/simulation/src/run_worker.py" \
  --manifest "$REPO_ROOT/simulation/config/chunks_full_node_calibrated.csv" \
  --scenarios "$REPO_ROOT/simulation/config/scenarios_main.csv" \
  --correlations "$REPO_ROOT/simulation/config/correlations.json" \
  --run-dir "$RUN_DIR" \
  --worker-slot "$SLURM_PROCID" \
  --master-seed 20260808


#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || -z $1 ]]; then
  echo "Usage: bash hpc/submit_deucalion.sh ACCOUNT_NAME" >&2
  exit 2
fi

ACCOUNT_NAME=$1
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
LOG_DIR="$REPO_ROOT/reproduced/hpc/logs"
STATUS_DIR="$REPO_ROOT/reproduced/hpc"
mkdir -p "$LOG_DIR" "$STATUS_DIR"

if [[ ! -x "$REPO_ROOT/.venv/bin/python" ]]; then
  echo "Run bash hpc/configure_deucalion.sh before submission." >&2
  exit 2
fi

SIMULATION_JOB_ID=$(sbatch --parsable \
  --account="$ACCOUNT_NAME" \
  --output="$LOG_DIR/simulation_%j.out" \
  --error="$LOG_DIR/simulation_%j.err" \
  "$REPO_ROOT/hpc/full_simulation.sbatch")

APPLICATION_JOB_ID=$(sbatch --parsable \
  --account="$ACCOUNT_NAME" \
  --output="$LOG_DIR/application_%j.out" \
  --error="$LOG_DIR/application_%j.err" \
  "$REPO_ROOT/hpc/full_application.sbatch")

printf 'SIMULATION_JOB_ID=%s\nAPPLICATION_JOB_ID=%s\n' \
  "$SIMULATION_JOB_ID" "$APPLICATION_JOB_ID" \
  > "$STATUS_DIR/submission.env"

echo "simulation_job=$SIMULATION_JOB_ID application_job=$APPLICATION_JOB_ID"
echo "Monitor with: squeue -j $SIMULATION_JOB_ID,$APPLICATION_JOB_ID -o \"%.20i %.26j %.2t %.10M %.10l %.5C %.30R\""


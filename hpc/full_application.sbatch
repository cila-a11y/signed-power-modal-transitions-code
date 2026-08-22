#!/usr/bin/env bash
#SBATCH --job-name=spmt_ais
#SBATCH --partition=normal-x86
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
RUN_ROOT="$REPO_ROOT/reproduced/hpc/application_${SLURM_JOB_ID}"
PRIMARY_DIR="$RUN_ROOT/primary"
CALIBRATION_DIR="$RUN_ROOT/calibration"
GEOMETRY_DIR="$RUN_ROOT/geometry"
FIGURE_DIR="$RUN_ROOT/figures"

module purge
module load Python/3.12.3-GCCcore-13.3.0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0
export MPLBACKEND=Agg
export MPLCONFIGDIR="$RUN_ROOT/mplconfig"
mkdir -p "$PRIMARY_DIR" "$CALIBRATION_DIR" "$GEOMETRY_DIR" "$FIGURE_DIR" "$MPLCONFIGDIR"

PYTHONPATH="$REPO_ROOT/application/src" \
  "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/application/src/analyze_ais.py" \
  --data "$REPO_ROOT/application/data/ais.csv" \
  --output "$PRIMARY_DIR"

srun --ntasks=128 --cpus-per-task=1 \
  "$REPO_ROOT/hpc/run_application_worker.sh" \
  "$PRIMARY_DIR/primary_results.json" "$CALIBRATION_DIR"

PYTHONPATH="$REPO_ROOT/application/src" \
  "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/application/src/aggregate_null_calibration.py" \
  --primary "$PRIMARY_DIR/primary_results.json" \
  --input-dir "$CALIBRATION_DIR" \
  --output "$RUN_ROOT/calibration.json" \
  --workers 128 \
  --replications 1000000

PYTHONPATH="$REPO_ROOT/application/src" \
  "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/application/src/build_geometry_outputs.py" \
  --data "$REPO_ROOT/application/data/ais.csv" \
  --primary "$PRIMARY_DIR/primary_results.json" \
  --output "$GEOMETRY_DIR"

PYTHONPATH="$REPO_ROOT/application/src" \
  "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/application/src/plot_application.py" \
  --data "$REPO_ROOT/application/data/ais.csv" \
  --primary "$PRIMARY_DIR/primary_results.json" \
  --geometry "$GEOMETRY_DIR" \
  --output "$FIGURE_DIR"

"$REPO_ROOT/.venv/bin/python" - "$PRIMARY_DIR/primary_results.json" "$GEOMETRY_DIR/geometry_audit.json" "$RUN_ROOT/calibration.json" <<'PY'
import json, sys
primary, geometry, calibration = (json.load(open(path, encoding="utf-8")) for path in sys.argv[1:])
assert primary["status"] == geometry["status"] == calibration["status"] == "passed"
assert abs(primary["score_inference"]["statistic"] - 21.66911593204441) < 1e-10
assert primary["score_inference"]["active_mask"] == 1
assert primary["confidence_parameter_set"]["intersecting_allowed_masks"] == [1, 3, 5, 7]
g = primary["plug_in_local_geometry"]
assert (g["mode_count"], g["envelope_count"], g["ghost_count"]) == (2, 8, 6)
assert geometry["parameter_drawing_points"] == 4096
assert geometry["outer_drawing_points"] == 32768
assert geometry["max_complementarity_residual"] < 1e-8
assert calibration["chunks_loaded"] == 128
assert calibration["replications_successful"] == 1000000
assert calibration["missing_replications"] == 0
assert calibration["duplicate_replications"] == 0
assert calibration["failed_replications"] == 0
assert calibration["log_safeguards"] == 0
PY

echo "FULL APPLICATION REPRODUCTION: PASSED"


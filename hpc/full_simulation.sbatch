#!/usr/bin/env bash
#SBATCH --job-name=spmt_full
#SBATCH --partition=normal-x86
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
RUN_ROOT="$REPO_ROOT/reproduced/hpc/simulation_${SLURM_JOB_ID}"
RUN_DIR="$RUN_ROOT/runs"
RESULT_DIR="$RUN_ROOT/results/full"
LIMIT_FILE="$RUN_ROOT/results/limit/gaussian_shift_benchmarks.csv"

module purge
module load Python/3.12.3-GCCcore-13.3.0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
mkdir -p "$RUN_DIR" "$RESULT_DIR" "$(dirname -- "$LIMIT_FILE")"

srun --ntasks=128 --cpus-per-task=1 \
  "$REPO_ROOT/hpc/run_simulation_worker.sh" "$RUN_DIR"

"$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/simulation/src/aggregate_results.py" \
  --manifest "$REPO_ROOT/simulation/config/chunks_full_node_calibrated.csv" \
  --scenarios "$REPO_ROOT/simulation/config/scenarios_main.csv" \
  --correlations "$REPO_ROOT/simulation/config/correlations.json" \
  --run-dir "$RUN_DIR" \
  --output-dir "$RESULT_DIR"

"$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/simulation/src/limit_benchmarks.py" \
  --scenarios "$REPO_ROOT/simulation/config/scenarios_main.csv" \
  --correlations "$REPO_ROOT/simulation/config/correlations.json" \
  --output "$LIMIT_FILE" \
  --draws 1000000 \
  --batch-size 100000 \
  --master-seed 20260808

"$REPO_ROOT/.venv/bin/python" - "$RESULT_DIR/audit.json" "$LIMIT_FILE" <<'PY'
import csv, json, sys
audit = json.load(open(sys.argv[1], encoding="utf-8"))
rows = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
assert audit["status"] == "passed"
assert audit["loaded_chunks"] == audit["manifest_chunks"] == 1540
assert audit["scenario_count"] == 142 and audit["pair_comparison_count"] == 18
assert audit["missing_or_retry_chunks"] == 0 and not audit["corrupt_chunks"]
assert audit["duplicate_scenario_rep_keys"] == 0
assert audit["failed_rows"] == 0 and audit["log_safeguards"] == 0
assert audit["max_complementarity_residual"] < 1e-8
assert len(rows) == 142 and all(int(row["limit_draws"]) == 1000000 for row in rows)
PY

echo "FULL SIMULATION REPRODUCTION: PASSED"


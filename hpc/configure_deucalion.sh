#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

module purge
module load Python/3.12.3-GCCcore-13.3.0

python3 -m venv "$REPO_ROOT/.venv"
"$REPO_ROOT/.venv/bin/python" -m pip install --upgrade pip
"$REPO_ROOT/.venv/bin/python" -m pip install -r "$REPO_ROOT/requirements.txt"
"$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/scripts/verify_repository.py"
"$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/scripts/run_unit_tests.py"

echo "DEUCALION ENVIRONMENT: PASSED"


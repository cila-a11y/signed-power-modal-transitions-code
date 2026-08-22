#!/usr/bin/env python3
"""Run and aggregate the deterministic 30-chunk simulation pilot."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
SIM = ROOT / "simulation"
OUT = ROOT / "reproduced" / "simulation_pilot"


def worker(chunk_index: int) -> None:
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    subprocess.run(
        [
            sys.executable,
            str(SIM / "src" / "run_worker.py"),
            "--manifest", str(SIM / "config" / "chunks_pilot.csv"),
            "--scenarios", str(SIM / "config" / "scenarios_main.csv"),
            "--correlations", str(SIM / "config" / "correlations.json"),
            "--run-dir", str(OUT / "runs"),
            "--chunk-index", str(chunk_index),
            "--master-seed", "20260808",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be positive")
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(worker, range(30)))
    subprocess.run(
        [
            sys.executable,
            str(SIM / "src" / "aggregate_results.py"),
            "--manifest", str(SIM / "config" / "chunks_pilot.csv"),
            "--scenarios", str(SIM / "config" / "scenarios_main.csv"),
            "--correlations", str(SIM / "config" / "correlations.json"),
            "--run-dir", str(OUT / "runs"),
            "--output-dir", str(OUT / "results"),
        ],
        cwd=ROOT,
        check=True,
    )
    audit = json.loads((OUT / "results" / "audit.json").read_text())
    if audit["status"] != "passed" or not (
        audit["loaded_chunks"] == audit["manifest_chunks"] == 30
    ):
        raise RuntimeError("pilot audit failed")
    if audit["missing_or_retry_chunks"] or audit["failed_rows"] or audit["log_safeguards"]:
        raise RuntimeError("pilot contains missing or failed results")
    print("PILOT REPRODUCTION: PASSED")


if __name__ == "__main__":
    main()

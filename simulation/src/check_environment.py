#!/usr/bin/env python3
"""Fail-fast environment and frozen-configuration checks."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pathlib
import platform
import sys

import numpy as np
import scipy


ROOT = pathlib.Path(__file__).resolve().parents[1]


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    scenario_path = ROOT / "config" / "scenarios_main.csv"
    correlation_path = ROOT / "config" / "correlations.json"
    with scenario_path.open(newline="", encoding="utf-8") as stream:
        scenarios = list(csv.DictReader(stream))
    correlations = json.loads(correlation_path.read_text())
    if len(scenarios) != 142:
        raise RuntimeError(f"expected 142 scenarios, found {len(scenarios)}")
    if set(correlations) != {"G1", "G2", "G3", "G4", "G5"}:
        raise RuntimeError("unexpected correlation structure identifiers")
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        value = os.environ.get(variable)
        if value not in (None, "1"):
            raise RuntimeError(f"{variable} must be 1, not {value}")
    print(
        json.dumps(
            {
                "python": sys.version,
                "executable": sys.executable,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scenario_count": len(scenarios),
                "scenario_sha256": sha256(scenario_path),
                "correlation_sha256": sha256(correlation_path),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                "slurm_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE", ""),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

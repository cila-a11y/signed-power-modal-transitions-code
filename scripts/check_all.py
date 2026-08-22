#!/usr/bin/env python3
"""Run every local gate used for a clean-clone reproduction."""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]


def execute(*arguments: str) -> None:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(ROOT / "reproduced" / "mplconfig")
    subprocess.run([sys.executable, *arguments], cwd=ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    execute("scripts/verify_repository.py")
    execute("scripts/run_unit_tests.py")
    execute("scripts/reproduce_application.py")
    execute("scripts/reproduce_simulation_pilot.py", "--jobs", str(args.jobs))
    execute("publication/build_simulation_outputs.py")
    execute("publication/plot_simulation_figures.py")
    print("CLEAN REPRODUCTION: PASSED")


if __name__ == "__main__":
    main()

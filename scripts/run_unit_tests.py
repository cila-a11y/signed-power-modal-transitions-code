#!/usr/bin/env python3
"""Run the two frozen unit-test suites in isolated import paths."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_suite(name: str) -> None:
    area = ROOT / name
    env = os.environ.copy()
    env["PYTHONPATH"] = str(area / "src")
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(area / "tests"), "-v"],
        cwd=ROOT,
        env=env,
        check=True,
    )


def main() -> None:
    run_suite("simulation")
    run_suite("application")
    print("UNIT TESTS: PASSED")


if __name__ == "__main__":
    main()


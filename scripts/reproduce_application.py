#!/usr/bin/env python3
"""Rebuild and validate the complete deterministic AIS application."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = ROOT / "application"
OUT = ROOT / "reproduced" / "application"


def run(*arguments: str, extra_env: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(APP / "src")
    env["PYTHONHASHSEED"] = "0"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    if extra_env:
        env.update(extra_env)
    subprocess.run([sys.executable, *arguments], cwd=ROOT, env=env, check=True)


def main() -> None:
    primary_dir = OUT / "primary"
    geometry_dir = OUT / "geometry"
    figures_dir = OUT / "figures"
    primary_dir.mkdir(parents=True, exist_ok=True)
    geometry_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    run("application/src/analyze_ais.py", "--data", "application/data/ais.csv", "--output", str(primary_dir))
    run(
        "application/src/build_geometry_outputs.py",
        "--data", "application/data/ais.csv",
        "--primary", str(primary_dir / "primary_results.json"),
        "--output", str(geometry_dir),
    )
    mpl_dir = OUT / "mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    run(
        "application/src/plot_application.py",
        "--data", "application/data/ais.csv",
        "--primary", str(primary_dir / "primary_results.json"),
        "--geometry", str(geometry_dir),
        "--output", str(figures_dir),
        extra_env={"MPLBACKEND": "Agg", "MPLCONFIGDIR": str(mpl_dir)},
    )

    current = json.loads((primary_dir / "primary_results.json").read_text())
    frozen = json.loads((APP / "results" / "primary" / "primary_results.json").read_text())
    for keys, tolerance in (
        (("score_inference", "statistic"), 1e-10),
        (("score_inference", "p_value"), 1e-14),
        (("plug_in_local_geometry", "residual"), 1e-8),
    ):
        a = current[keys[0]][keys[1]]
        b = frozen[keys[0]][keys[1]]
        if abs(a - b) > tolerance:
            raise RuntimeError(f"application contract changed at {'.'.join(keys)}: {a} versus {b}")
    if current["score_inference"]["active_mask"] != 1:
        raise RuntimeError("application active face changed")
    if current["confidence_parameter_set"]["intersecting_allowed_masks"] != [1, 3, 5, 7]:
        raise RuntimeError("application confidence faces changed")
    geometry = current["plug_in_local_geometry"]
    if (geometry["mode_count"], geometry["envelope_count"], geometry["ghost_count"]) != (2, 8, 6):
        raise RuntimeError("application modal geometry changed")
    generated_audit = json.loads((geometry_dir / "geometry_audit.json").read_text())
    if generated_audit["status"] != "passed" or generated_audit["max_complementarity_residual"] >= 1e-8:
        raise RuntimeError("application geometry audit failed")
    for stem in ("figure_ais_application", "figure_ais_parameter_region"):
        for suffix in (".pdf", ".png"):
            if not (figures_dir / f"{stem}{suffix}").is_file():
                raise RuntimeError(f"missing application figure: {stem}{suffix}")
    print("APPLICATION REPRODUCTION: PASSED")


if __name__ == "__main__":
    main()


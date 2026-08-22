#!/usr/bin/env python3
"""Verify the public scientific inputs and frozen result summaries."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
SIMULATION_CODE_HASH = "cb5f1e6dc901e800d960f5a932a1c25e60b778d176a3b943b9be02ba067dd015"
APPLICATION_CODE_HASH = "99ab2b55300d4095181e72802755486834721e4483a06828bde6b20d1c19b7b6"
AIS_DATA_HASH = "be935334eb1ef053e155d888dc9d86134a6afab6f5a3db73ce783187b7d460f3"


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aggregate_code_hash(directory: pathlib.Path, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def repository_blob(relative: str) -> bytes:
    try:
        return subprocess.check_output(
            ["git", "show", f":{relative}"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return (ROOT / relative).read_bytes()


def verify_manifest() -> None:
    manifest = ROOT / "MANIFEST.sha256"
    require(manifest.is_file(), "missing MANIFEST.sha256")
    for line_number, line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        digest, separator, relative = line.partition("  ")
        require(
            separator == "  " and len(digest) == 64,
            f"invalid manifest line {line_number}",
        )
        relative_path = pathlib.PurePosixPath(relative)
        require(
            not relative_path.is_absolute() and ".." not in relative_path.parts,
            f"unsafe manifest path: {relative}",
        )
        path = ROOT.joinpath(*relative_path.parts)
        require(path.is_file(), f"manifest file missing: {relative}")
        observed = hashlib.sha256(repository_blob(relative)).hexdigest()
        require(observed == digest, f"manifest checksum mismatch: {relative}")


def main() -> None:
    sim_hash = aggregate_code_hash(
        ROOT / "simulation" / "src",
        ("score_core.py", "modal_geometry.py", "run_worker.py"),
    )
    app_hash = aggregate_code_hash(
        ROOT / "application" / "src",
        ("score_core.py", "null_calibration_worker.py"),
    )
    require(sim_hash == SIMULATION_CODE_HASH, f"simulation code hash changed: {sim_hash}")
    require(app_hash == APPLICATION_CODE_HASH, f"application code hash changed: {app_hash}")
    require(sha256(ROOT / "application" / "data" / "ais.csv") == AIS_DATA_HASH, "AIS data hash changed")

    audit = json.loads((ROOT / "simulation" / "results" / "full" / "audit.json").read_text())
    require(audit["status"] == "passed", "simulation audit did not pass")
    require(audit["loaded_chunks"] == audit["manifest_chunks"] == 1540, "unexpected simulation chunk count")
    require(audit["scenario_count"] == 142 and audit["pair_comparison_count"] == 18, "unexpected simulation design count")
    require(audit["missing_or_retry_chunks"] == 0 and not audit["corrupt_chunks"], "simulation chunks missing or corrupt")
    require(audit["duplicate_scenario_rep_keys"] == 0, "duplicate simulation keys")
    require(audit["failed_rows"] == 0 and audit["log_safeguards"] == 0, "simulation numerical failure")
    require(audit["code_hashes"] == [SIMULATION_CODE_HASH], "simulation audit code hash mismatch")
    require(audit["max_complementarity_residual"] < 1e-8, "simulation complementarity gate failed")

    with (ROOT / "simulation" / "results" / "full" / "scenario_summary.csv").open(newline="", encoding="utf-8") as stream:
        scenarios = list(csv.DictReader(stream))
    require(len(scenarios) == 142, "scenario summary must have 142 rows")
    require(sum(int(row["good_rows"]) for row in scenarios) == 1_890_000, "unexpected simulation evaluation count")
    require(all(int(row["failed_rows"]) == 0 for row in scenarios), "scenario summary reports failures")

    calibration = json.loads((ROOT / "application" / "results" / "calibration.json").read_text())
    require(calibration["status"] == "passed", "application calibration did not pass")
    require(calibration["replications_loaded"] == calibration["replications_successful"] == 1_000_000, "unexpected calibration count")
    require(calibration["chunks_loaded"] == 128, "unexpected calibration chunk count")
    require(calibration["missing_replications"] == 0 and calibration["duplicate_replications"] == 0, "calibration key failure")
    require(calibration["failed_replications"] == 0 and calibration["log_safeguards"] == 0, "calibration numerical failure")
    require(calibration["code_hashes"] == [APPLICATION_CODE_HASH], "application audit code hash mismatch")
    require(abs(calibration["feasible_rejection_probability_05"] - 0.048233) < 1e-15, "calibration rejection probability changed")

    primary = json.loads((ROOT / "application" / "results" / "primary" / "primary_results.json").read_text())
    score = primary["score_inference"]
    geometry = primary["plug_in_local_geometry"]
    require(primary["status"] == "passed" and primary["data"]["n"] == 202, "primary application gate failed")
    require(abs(score["statistic"] - 21.66911593204441) < 1e-10, "application statistic changed")
    require(abs(score["p_value"] - 2.189694379579377e-5) < 1e-14, "application p-value changed")
    require(score["active_mask"] == 1, "application active face changed")
    require(primary["confidence_parameter_set"]["intersecting_allowed_masks"] == [1, 3, 5, 7], "confidence faces changed")
    require((geometry["mode_count"], geometry["envelope_count"], geometry["ghost_count"]) == (2, 8, 6), "application modal geometry changed")

    verify_manifest()

    print("FROZEN REPOSITORY CONTRACT: PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FROZEN REPOSITORY CONTRACT: FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

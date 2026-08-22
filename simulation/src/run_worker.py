#!/usr/bin/env python3
"""Run one manifest chunk or all chunks assigned to a worker slot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import signal
import sys
import time
import traceback
from collections import Counter

import numpy as np
import scipy


HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modal_geometry import hausdorff, modal_summary  # noqa: E402
from score_core import (  # noqa: E402
    detectable_mask,
    exact_modal_h,
    generate_latent_normal,
    mahalanobis_squared,
    modal_h_from_local_h,
    oracle_score_inference,
    score_inference,
    signed_power_inverse,
)


MASTER_SEED_DEFAULT = 20260808
STOP_REQUESTED = False


def request_stop(signum: int, frame: object) -> None:
    del signum, frame
    global STOP_REQUESTED
    STOP_REQUESTED = True


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_sha256() -> str:
    digest = hashlib.sha256()
    for name in ("score_core.py", "modal_geometry.py", "run_worker.py"):
        path = HERE / name
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def scenario_h(row: dict[str, str]) -> np.ndarray:
    d = int(row["d"])
    return np.asarray([float(row[f"h{j + 1}"]) for j in range(d)])


def bit_count(mask: int) -> int:
    return int(mask).bit_count()


INT_COLUMNS = (
    "scenario_index",
    "rep_id",
    "status",
    "true_active_mask",
    "active_mask_hat",
    "detect_mask_90",
    "detect_mask_95",
    "log_safeguards",
    "oracle_log_safeguards",
    "geometry_ok",
    "mode_count_hat",
    "envelope_count_hat",
    "ghost_count_hat",
)

FLOAT_COLUMNS = (
    "p_score",
    "p_oracle",
    "p_chi_d",
    "p_binomial",
    "score_statistic",
    "oracle_statistic",
    "d2_h",
    "d2_h_oracle",
    "correlation_error_max",
    "information_error_max",
    "min_eigenvalue_Rhat",
    "min_eigenvalue_Ihat",
    "true_gap",
    "hausdorff_modes",
    "hausdorff_envelopes",
    "estimated_gap",
    "lecam_large_error",
    "complementarity_residual",
    "y1",
    "y2",
    "y3",
    "hhat1",
    "hhat2",
    "hhat3",
    "hmodal1",
    "hmodal2",
    "hmodal3",
    "weight0",
    "weight1",
    "weight2",
    "weight3",
)


def empty_record(scenario_index: int, rep_id: int, true_active_mask: int) -> dict[str, float | int]:
    record: dict[str, float | int] = {name: np.nan for name in FLOAT_COLUMNS}
    record.update({name: -1 for name in INT_COLUMNS})
    record.update(
        {
            "scenario_index": scenario_index,
            "rep_id": rep_id,
            "status": 1,
            "true_active_mask": true_active_mask,
            "geometry_ok": 0,
        }
    )
    return record


def padded(values: np.ndarray, length: int = 3) -> list[float]:
    result = list(map(float, values))
    return result + [math_nan()] * (length - len(result))


def math_nan() -> float:
    return float("nan")


def run_scenario(
    latent_z: np.ndarray,
    scenario: dict[str, str],
    R: np.ndarray,
    rep_id: int,
    true_geometry: dict[str, object] | None,
) -> dict[str, float | int]:
    n = int(scenario["n"])
    d = int(scenario["d"])
    h = scenario_h(scenario)
    delta = h / np.sqrt(n)
    u = signed_power_inverse(latent_z, delta)
    result = score_inference(u)
    oracle = oracle_score_inference(u, R)
    fit = result["fit"]
    information = np.asarray(result["information"])
    information_true = np.asarray(oracle["information"])
    y = np.asarray(result["y"])
    cone = result["cone"]
    weights = np.asarray(result["weights"])
    hmodal = exact_modal_h(delta, n)
    true_active_mask = sum((1 << j) for j in range(d) if h[j] > 1e-14)

    record = empty_record(int(scenario["scenario_index"]), rep_id, true_active_mask)
    record.update(
        {
            "status": 0,
            "active_mask_hat": int(cone.active_mask),
            "detect_mask_90": detectable_mask(y, information, confidence=0.90),
            "detect_mask_95": detectable_mask(y, information, confidence=0.95),
            "log_safeguards": int(result["log_safeguards"]),
            "oracle_log_safeguards": int(oracle["log_safeguards"]),
            "p_score": float(result["p_value"]),
            "p_oracle": float(oracle["p_value"]),
            "p_chi_d": float(result["p_chi_d"]),
            "p_binomial": float(result["p_binomial"]),
            "score_statistic": float(cone.statistic),
            "oracle_statistic": float(oracle["cone"].statistic),
            "d2_h": mahalanobis_squared(y, h, information),
            "d2_h_oracle": mahalanobis_squared(
                np.asarray(oracle["y"]), h, information_true
            ),
            "correlation_error_max": float(
                np.max(np.abs(np.asarray(fit.correlation) - R))
            ),
            "information_error_max": float(
                np.max(np.abs(information - information_true))
            ),
            "min_eigenvalue_Rhat": float(np.linalg.eigvalsh(fit.correlation).min()),
            "min_eigenvalue_Ihat": float(np.linalg.eigvalsh(information).min()),
        }
    )
    for prefix, values in (("y", y), ("hhat", cone.h), ("hmodal", hmodal)):
        for j, value in enumerate(padded(values), start=1):
            record[f"{prefix}{j}"] = value
    for j in range(4):
        record[f"weight{j}"] = float(weights[j]) if j < len(weights) else math_nan()

    geometry_limit = int(scenario["geometry_reps"])
    if geometry_limit > 0 and rep_id <= geometry_limit and true_geometry is not None:
        Khat = np.linalg.inv(np.asarray(fit.correlation))
        estimated_hmodal = modal_h_from_local_h(np.asarray(cone.h), n)
        estimated_geometry = modal_summary(Khat, estimated_hmodal)
        true_gap = float(true_geometry["gap"])
        modes_hd = hausdorff(
            np.asarray(estimated_geometry["modes"]), np.asarray(true_geometry["modes"])
        )
        envelope_hd = hausdorff(
            np.asarray(estimated_geometry["envelope"]),
            np.asarray(true_geometry["envelope"]),
        )
        record.update(
            {
                "geometry_ok": 1,
                "mode_count_hat": int(estimated_geometry["mode_count"]),
                "envelope_count_hat": int(estimated_geometry["envelope_count"]),
                "ghost_count_hat": int(estimated_geometry["ghost_count"]),
                "true_gap": true_gap,
                "hausdorff_modes": modes_hd,
                "hausdorff_envelopes": envelope_hd,
                "estimated_gap": float(estimated_geometry["gap"]),
                "lecam_large_error": (
                    float(modes_hd >= true_gap / 3.0) if true_gap > 1e-12 else math_nan()
                ),
                "complementarity_residual": float(estimated_geometry["residual"]),
            }
        )
    return record


def output_path(run_dir: pathlib.Path, row: dict[str, str]) -> pathlib.Path:
    directory = run_dir / row["base_id"]
    return directory / f"rep_{int(row['rep_start']):06d}_{int(row['rep_end']):06d}.npz"


def expected_chunk_keys(
    base_scenarios: list[dict[str, str]], row: dict[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    scenario_indices: list[int] = []
    rep_ids: list[int] = []
    for rep_id in range(int(row["rep_start"]), int(row["rep_end"]) + 1):
        for scenario in base_scenarios:
            if rep_id <= int(scenario["reps"]):
                scenario_indices.append(int(scenario["scenario_index"]))
                rep_ids.append(rep_id)
    return np.asarray(scenario_indices, dtype=np.int64), np.asarray(rep_ids, dtype=np.int64)


def validate_manifest_row(
    row: dict[str, str], base_scenarios: list[dict[str, str]], scenario_sha: str
) -> None:
    reference = base_scenarios[0]
    for field in ("base_index", "structure_id", "n", "d"):
        if row.get(field) != reference[field]:
            raise RuntimeError(f"manifest identity mismatch: {row['base_id']} {field}")
    if row.get("scenario_sha256") != scenario_sha:
        raise RuntimeError("manifest was built from a different scenario file")
    rep_start = int(row["rep_start"])
    rep_end = int(row["rep_end"])
    max_reps = max(int(scenario["reps"]) for scenario in base_scenarios)
    if rep_start < 1 or rep_end < rep_start or rep_end > max_reps:
        raise RuntimeError(f"invalid manifest replicate range: {rep_start}:{rep_end}")


def output_is_current(
    path: pathlib.Path,
    *,
    scenario_sha: str,
    correlation_sha: str,
    code_sha: str,
    master_seed: int,
    row: dict[str, str],
    base_scenarios: list[dict[str, str]],
) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
            expected_scenarios, expected_reps = expected_chunk_keys(base_scenarios, row)
            expected_names = set(INT_COLUMNS) | set(FLOAT_COLUMNS) | {"metadata_json"}
            if not expected_names.issubset(saved.files):
                return False
            if any(saved[name].shape != (len(expected_scenarios),) for name in INT_COLUMNS + FLOAT_COLUMNS):
                return False
            return (
                int(metadata.get("format_version", -1)) == 1
                and
                metadata["scenario_sha256"] == scenario_sha
                and metadata["correlation_sha256"] == correlation_sha
                and metadata["code_sha256"] == code_sha
                and int(metadata["master_seed"]) == master_seed
                and metadata["numpy_version"] == np.__version__
                and metadata["scipy_version"] == scipy.__version__
                and metadata["base_id"] == row["base_id"]
                and int(metadata["base_index"]) == int(row["base_index"])
                and metadata["structure_id"] == row["structure_id"]
                and int(metadata["n"]) == int(row["n"])
                and int(metadata["d"]) == int(row["d"])
                and int(metadata["rep_start"]) == int(row["rep_start"])
                and int(metadata["rep_end"]) == int(row["rep_end"])
                and int(metadata["row_count"]) == len(expected_scenarios)
                and int(metadata.get("failed_rows", -1)) == 0
                and np.array_equal(saved["scenario_index"], expected_scenarios)
                and np.array_equal(saved["rep_id"], expected_reps)
                and np.all(saved["status"] == 0)
            )
    except Exception:
        return False


def run_chunk(
    row: dict[str, str],
    scenarios_by_base: dict[str, list[dict[str, str]]],
    correlations: dict[str, np.ndarray],
    run_dir: pathlib.Path,
    scenario_sha: str,
    correlation_sha: str,
    code_sha: str,
    master_seed: int,
) -> tuple[str, float, int, int]:
    final_path = output_path(run_dir, row)
    base_scenarios = scenarios_by_base[row["base_id"]]
    if output_is_current(
        final_path,
        scenario_sha=scenario_sha,
        correlation_sha=correlation_sha,
        code_sha=code_sha,
        master_seed=master_seed,
        row=row,
        base_scenarios=base_scenarios,
    ):
        return "skipped", 0.0, 0, 0

    start_time = time.monotonic()
    R = correlations[row["structure_id"]]
    n = int(row["n"])
    base_index = int(row["base_index"])
    rep_start = int(row["rep_start"])
    rep_end = int(row["rep_end"])

    true_geometry: dict[int, dict[str, object]] = {}
    K = np.linalg.inv(R)
    for scenario in base_scenarios:
        if int(scenario["geometry_reps"]) > 0:
            hmodal = modal_h_from_local_h(scenario_h(scenario), n)
            true_geometry[int(scenario["scenario_index"])] = modal_summary(K, hmodal)

    records: list[dict[str, float | int]] = []
    errors: Counter[str] = Counter()
    error_examples: dict[str, str] = {}
    for rep_id in range(rep_start, rep_end + 1):
        rng = np.random.default_rng(
            np.random.SeedSequence([int(master_seed), base_index, int(rep_id)])
        )
        latent_z = generate_latent_normal(rng, n, R)
        for scenario in base_scenarios:
            if rep_id > int(scenario["reps"]):
                continue
            scenario_index = int(scenario["scenario_index"])
            h = scenario_h(scenario)
            active_mask = sum((1 << j) for j in range(len(h)) if h[j] > 1e-14)
            try:
                record = run_scenario(
                    latent_z,
                    scenario,
                    R,
                    rep_id,
                    true_geometry.get(scenario_index),
                )
            except Exception as exc:  # Preserve the failed replicate for audit.
                key = type(exc).__name__
                errors[key] += 1
                error_examples.setdefault(key, "".join(traceback.format_exception_only(exc)))
                record = empty_record(scenario_index, rep_id, active_mask)
            records.append(record)

    arrays: dict[str, np.ndarray] = {}
    for name in INT_COLUMNS:
        arrays[name] = np.asarray([record[name] for record in records], dtype=np.int64)
    for name in FLOAT_COLUMNS:
        arrays[name] = np.asarray([record[name] for record in records], dtype=np.float64)

    keys = np.column_stack((arrays["scenario_index"], arrays["rep_id"]))
    if len(np.unique(keys, axis=0)) != len(keys):
        raise RuntimeError("duplicate scenario-replicate keys within a chunk")
    elapsed = time.monotonic() - start_time
    metadata = {
        "format_version": 1,
        "base_id": row["base_id"],
        "base_index": base_index,
        "structure_id": row["structure_id"],
        "n": n,
        "d": int(row["d"]),
        "rep_start": rep_start,
        "rep_end": rep_end,
        "row_count": len(records),
        "failed_rows": int(np.count_nonzero(arrays["status"])),
        "errors": dict(errors),
        "error_examples": error_examples,
        "master_seed": master_seed,
        "scenario_sha256": scenario_sha,
        "correlation_sha256": correlation_sha,
        "code_sha256": code_sha,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "elapsed_seconds": elapsed,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "slurm_procid": os.environ.get("SLURM_PROCID", ""),
    }
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))

    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = final_path.with_suffix(f".tmp.{os.getpid()}.npz")
    np.savez_compressed(temporary_path, **arrays)
    os.replace(temporary_path, final_path)
    return "completed", elapsed, len(records), metadata["failed_rows"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--correlations", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED_DEFAULT)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--chunk-index", type=int)
    selection.add_argument("--worker-slot", type=int)
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, request_stop)

    manifest_path = pathlib.Path(args.manifest).resolve()
    scenario_path = pathlib.Path(args.scenarios).resolve()
    correlation_path = pathlib.Path(args.correlations).resolve()
    manifest = read_csv(manifest_path)
    scenarios = read_csv(scenario_path)
    scenarios_by_base: dict[str, list[dict[str, str]]] = {}
    for scenario in scenarios:
        scenarios_by_base.setdefault(scenario["base_id"], []).append(scenario)
    correlations = {
        key: np.asarray(value, dtype=float)
        for key, value in json.loads(correlation_path.read_text()).items()
    }

    if args.chunk_index is not None:
        selected = [row for row in manifest if int(row["chunk_index"]) == args.chunk_index]
        if len(selected) != 1:
            raise SystemExit("chunk_index must identify exactly one manifest row")
    else:
        selected = [row for row in manifest if int(row["worker_slot"]) == args.worker_slot]
    if not selected:
        raise SystemExit("no manifest rows match the requested chunk or worker slot")
    selected.sort(key=lambda row: int(row["chunk_index"]))

    scenario_sha = sha256_file(scenario_path)
    for row in selected:
        if row["base_id"] not in scenarios_by_base:
            raise RuntimeError(f"unknown base_id in manifest: {row['base_id']}")
        validate_manifest_row(row, scenarios_by_base[row["base_id"]], scenario_sha)
    correlation_sha = sha256_file(correlation_path)
    code_sha = code_sha256()
    run_dir = pathlib.Path(args.run_dir).resolve()
    completed = skipped = failed_rows = total_rows = 0
    total_elapsed = 0.0
    for row in selected:
        if STOP_REQUESTED:
            break
        state, elapsed, rows, failures = run_chunk(
            row,
            scenarios_by_base,
            correlations,
            run_dir,
            scenario_sha,
            correlation_sha,
            code_sha,
            args.master_seed,
        )
        completed += state == "completed"
        skipped += state == "skipped"
        total_elapsed += elapsed
        total_rows += rows
        failed_rows += failures
        print(
            f"chunk={row['chunk_index']} base={row['base_id']} "
            f"reps={row['rep_start']}:{row['rep_end']} state={state} "
            f"rows={rows} failures={failures} seconds={elapsed:.3f}",
            flush=True,
        )
    print(
        f"worker summary completed={completed} skipped={skipped} rows={total_rows} "
        f"failed_rows={failed_rows} seconds={total_elapsed:.3f} stop={STOP_REQUESTED}",
        flush=True,
    )
    if failed_rows:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

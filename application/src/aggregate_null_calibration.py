#!/usr/bin/env python3
"""Integrity audit and summary for the AIS parametric-null sensitivity check."""

from __future__ import annotations

import argparse
import json
import hashlib
import math
import pathlib
from collections import Counter
from statistics import NormalDist

import numpy as np

from null_calibration_worker import MASTER_SEED, code_sha256


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wilson(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return center - half, center + half


def scalar(array: np.ndarray) -> object:
    return np.asarray(array).item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=pathlib.Path, required=True)
    parser.add_argument("--input-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--replications", type=int, default=1000000)
    args = parser.parse_args()

    with args.primary.open(encoding="utf-8") as stream:
        primary = json.load(stream)
    if primary.get("status") != "passed":
        raise RuntimeError("primary AIS gate has not passed")
    observed_statistic = float(primary["score_inference"]["statistic"])

    arrays: dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "rep_id",
            "status",
            "statistic",
            "p_value",
            "active_mask",
            "log_safeguards",
            "min_eigenvalue_rhat",
        )
    }
    hashes: set[str] = set()
    primary_hashes: set[str] = set()
    seeds: set[int] = set()
    numpy_versions: set[str] = set()
    scipy_versions: set[str] = set()
    python_versions: set[str] = set()
    corrupt: list[str] = []
    for worker in range(args.workers):
        path = args.input_dir / f"chunk_{worker:03d}.npz"
        try:
            with np.load(path, allow_pickle=False) as data:
                if int(scalar(data["workers"])) != args.workers:
                    raise ValueError("worker-count mismatch")
                if int(scalar(data["total_replications"])) != args.replications:
                    raise ValueError("replication-count mismatch")
                expected_worker_replications = np.arange(
                    worker + 1,
                    args.replications + 1,
                    args.workers,
                    dtype=np.int64,
                )
                if not np.array_equal(
                    np.asarray(data["rep_id"], dtype=np.int64),
                    expected_worker_replications,
                ):
                    raise ValueError("worker replication assignment mismatch")
                for name in arrays:
                    values = np.asarray(data[name])
                    if values.shape != expected_worker_replications.shape:
                        raise ValueError(f"{name} has an invalid chunk shape")
                    arrays[name].append(values)
                hashes.add(str(scalar(data["code_hash"])))
                primary_hashes.add(str(scalar(data["primary_hash"])))
                seeds.add(int(scalar(data["master_seed"])))
                numpy_versions.add(str(scalar(data["numpy_version"])))
                scipy_versions.add(str(scalar(data["scipy_version"])))
                python_versions.add(str(scalar(data["python_version"])))
        except Exception as exc:
            corrupt.append(f"{path.name}: {type(exc).__name__}: {exc}")

    combined = {name: np.concatenate(parts) for name, parts in arrays.items() if parts}
    rep_id = combined.get("rep_id", np.empty(0, dtype=np.int64))
    unique, counts = np.unique(rep_id, return_counts=True)
    expected = np.arange(1, args.replications + 1, dtype=np.int64)
    duplicate_count = int(np.sum(counts[counts > 1] - 1))
    missing_count = int(np.setdiff1d(expected, unique, assume_unique=False).size)
    unexpected_count = int(
        np.setdiff1d(unique, expected, assume_unique=False).size
    )
    failed_count = int(np.count_nonzero(combined.get("status", np.ones(0)) != 0))
    safeguard_count = int(np.sum(np.maximum(combined.get("log_safeguards", np.zeros(0)), 0)))

    if (
        corrupt
        or missing_count
        or unexpected_count
        or duplicate_count
        or failed_count
        or safeguard_count
    ):
        status = "failed"
    elif (
        hashes != {code_sha256()}
        or primary_hashes != {file_sha256(args.primary)}
        or seeds != {MASTER_SEED}
        or len(numpy_versions) != 1
        or len(scipy_versions) != 1
        or len(python_versions) != 1
    ):
        status = "failed"
    else:
        status = "passed"

    successful = combined.get("status", np.ones(0)) == 0
    statistics = combined.get("statistic", np.empty(0))[successful]
    p_values = combined.get("p_value", np.empty(0))[successful]
    masks = combined.get("active_mask", np.empty(0, dtype=int))[successful]
    min_eigenvalues = combined.get("min_eigenvalue_rhat", np.empty(0))[successful]
    nonfinite_successful = int(
        np.count_nonzero(~np.isfinite(statistics))
        + np.count_nonzero(~np.isfinite(p_values))
        + np.count_nonzero(~np.isfinite(min_eigenvalues))
    )
    out_of_range_successful = int(
        np.count_nonzero(statistics < -1e-12)
        + np.count_nonzero((p_values < 0.0) | (p_values > 1.0))
        + np.count_nonzero(min_eigenvalues <= 0.0)
    )
    invalid_active_masks = int(np.count_nonzero((masks < 0) | (masks > 7)))
    if nonfinite_successful or out_of_range_successful or invalid_active_masks:
        status = "failed"
    rejection_count = int(np.count_nonzero(p_values <= 0.05))
    observed_exceedance_count = int(
        np.count_nonzero(statistics >= observed_statistic)
    )
    total_successful = int(statistics.size)
    rejection_probability = rejection_count / total_successful if total_successful else math.nan
    interval = wilson(rejection_count, total_successful) if total_successful else (math.nan, math.nan)
    parametric_p = (
        (1.0 + float(observed_exceedance_count))
        / (total_successful + 1.0)
        if total_successful
        else math.nan
    )

    audit = {
        "status": status,
        "workers_expected": args.workers,
        "chunks_loaded": args.workers - len(corrupt),
        "corrupt_chunks": corrupt,
        "replications_expected": args.replications,
        "replications_loaded": int(rep_id.size),
        "replications_successful": total_successful,
        "missing_replications": missing_count,
        "unexpected_replications": unexpected_count,
        "duplicate_replications": duplicate_count,
        "failed_replications": failed_count,
        "log_safeguards": safeguard_count,
        "code_hashes": sorted(hashes),
        "expected_code_hash": code_sha256(),
        "primary_hashes": sorted(primary_hashes),
        "expected_primary_hash": file_sha256(args.primary),
        "master_seeds": sorted(seeds),
        "numpy_versions": sorted(numpy_versions),
        "scipy_versions": sorted(scipy_versions),
        "python_versions": sorted(python_versions),
        "nonfinite_successful_values": nonfinite_successful,
        "out_of_range_successful_values": out_of_range_successful,
        "invalid_active_masks": invalid_active_masks,
        "observed_statistic": observed_statistic,
        "observed_statistic_exceedances": observed_exceedance_count,
        "parametric_null_p_value": parametric_p,
        "minimum_attainable_corrected_p_value": (
            1.0 / (total_successful + 1.0) if total_successful else math.nan
        ),
        "feasible_rejection_probability_05": rejection_probability,
        "monte_carlo_standard_error": (
            math.sqrt(rejection_probability * (1.0 - rejection_probability) / total_successful)
            if total_successful
            else math.nan
        ),
        "wilson_95": list(interval),
        "statistic_quantile_95": float(np.quantile(statistics, 0.95)) if total_successful else math.nan,
        "statistic_quantile_99": float(np.quantile(statistics, 0.99)) if total_successful else math.nan,
        "active_mask_counts": {str(k): int(v) for k, v in sorted(Counter(map(int, masks)).items())},
        "minimum_sample_correlation_eigenvalue": (
            float(np.min(min_eigenvalues)) if total_successful else math.nan
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if status != "passed" or safeguard_count != 0:
        raise RuntimeError("AIS calibration integrity gate failed")
    print(
        "AIS CALIBRATION GATE: PASSED "
        f"reps={total_successful} size05={rejection_probability:.6f} "
        f"parametric_p={parametric_p:.8g}"
    )


if __name__ == "__main__":
    main()

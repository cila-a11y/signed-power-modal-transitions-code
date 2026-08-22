#!/usr/bin/env python3
"""Audit chunk completeness and aggregate Monte Carlo operating characteristics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np
import scipy
from scipy.stats import chi2, norm


HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modal_geometry import hausdorff, modal_summary  # noqa: E402
from run_worker import FLOAT_COLUMNS, INT_COLUMNS  # noqa: E402
from score_core import efficient_information, modal_h_from_local_h  # noqa: E402


ALPHAS = (0.01, 0.05, 0.10)
CONFIDENCES = (0.90, 0.95)


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def current_code_sha256() -> str:
    digest = hashlib.sha256()
    for name in ("score_core.py", "modal_geometry.py", "run_worker.py"):
        path = HERE / name
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def output_path(run_dir: pathlib.Path, row: dict[str, str]) -> pathlib.Path:
    return run_dir / row["base_id"] / (
        f"rep_{int(row['rep_start']):06d}_{int(row['rep_end']):06d}.npz"
    )


def expected_chunk_keys(
    base_scenarios: list[dict[str, str]], row: dict[str, str]
) -> set[tuple[int, int]]:
    return {
        (int(scenario["scenario_index"]), rep_id)
        for rep_id in range(int(row["rep_start"]), int(row["rep_end"]) + 1)
        for scenario in base_scenarios
        if rep_id <= int(scenario["reps"])
    }


def validate_manifest(
    manifest: list[dict[str, str]],
    scenarios_by_base: dict[str, list[dict[str, str]]],
    scenario_sha: str,
) -> str:
    """Validate that an audit manifest covers its frozen stage exactly once."""
    if not manifest:
        raise ValueError("manifest is empty")
    stages = {row.get("stage", "") for row in manifest}
    if len(stages) != 1 or next(iter(stages)) not in {"pilot", "stage1", "full"}:
        raise ValueError(f"manifest must contain one valid stage, observed={sorted(stages)}")
    stage = next(iter(stages))
    try:
        chunk_indices = [int(row["chunk_index"]) for row in manifest]
    except (KeyError, ValueError) as exc:
        raise ValueError("manifest has an invalid chunk_index") from exc
    if sorted(chunk_indices) != list(range(len(manifest))):
        raise ValueError("manifest chunk_index values are not unique and contiguous")

    observed_bases = {row.get("base_id", "") for row in manifest}
    expected_bases = set(scenarios_by_base)
    if observed_bases != expected_bases:
        missing = sorted(expected_bases - observed_bases)
        extra = sorted(observed_bases - expected_bases)
        raise ValueError(f"manifest base coverage mismatch; missing={missing}, extra={extra}")

    for base_id, base_scenarios in scenarios_by_base.items():
        reference = base_scenarios[0]
        rows = [row for row in manifest if row["base_id"] == base_id]
        for row in rows:
            for field in ("base_index", "structure_id", "n", "d"):
                if row.get(field) != reference[field]:
                    raise ValueError(f"manifest identity mismatch: {base_id} {field}")
            if row.get("scenario_sha256") != scenario_sha:
                raise ValueError(f"manifest scenario hash mismatch: {base_id}")
        full_reps = max(int(scenario["reps"]) for scenario in base_scenarios)
        stage_cap = {"pilot": 200, "stage1": 2000, "full": full_reps}[stage]
        expected_end = min(full_reps, stage_cap)
        expected_start = 1
        for row in sorted(rows, key=lambda item: int(item["rep_start"])):
            start = int(row["rep_start"])
            end = int(row["rep_end"])
            if start != expected_start or end < start or end > expected_end:
                raise ValueError(
                    f"manifest interval gap/overlap for {base_id}: "
                    f"expected start {expected_start}, observed {start}:{end}"
                )
            expected_start = end + 1
        if expected_start != expected_end + 1:
            raise ValueError(
                f"manifest interval coverage ends at {expected_start - 1}, "
                f"expected {expected_end}, for {base_id}"
            )
    return stage


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total <= 0:
        return math.nan, math.nan
    z = float(norm.ppf(0.5 + confidence / 2.0))
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = z / denominator * math.sqrt(p * (1.0 - p) / total + z * z / (4 * total**2))
    return center - radius, center + radius


def probability_fields(prefix: str, successes: int, total: int) -> dict[str, float | int]:
    if total <= 0:
        return {
            prefix: math.nan,
            f"{prefix}_mcse": math.nan,
            f"{prefix}_wilson_low": math.nan,
            f"{prefix}_wilson_high": math.nan,
        }
    probability = successes / total
    low, high = wilson_interval(successes, total)
    return {
        prefix: probability,
        f"{prefix}_mcse": math.sqrt(probability * (1.0 - probability) / total),
        f"{prefix}_wilson_low": low,
        f"{prefix}_wilson_high": high,
    }


class Accumulator:
    def __init__(self, scenario: dict[str, str]):
        self.scenario = scenario
        self.d = int(scenario["d"])
        self.h = np.asarray([float(scenario[f"h{j + 1}"]) for j in range(self.d)])
        self.true_mask = sum((1 << j) for j in range(self.d) if self.h[j] > 1e-14)
        self.rows = 0
        self.good = 0
        self.failures = 0
        self.counts: defaultdict[str, int] = defaultdict(int)
        self.sum_y = np.zeros(self.d)
        self.sum_yy = np.zeros((self.d, self.d))
        self.sum_hhat = np.zeros(self.d)
        self.scalar_sums: defaultdict[str, float] = defaultdict(float)
        self.scalar_max: defaultdict[str, float] = defaultdict(lambda: -math.inf)
        self.geometry: defaultdict[str, list[float]] = defaultdict(list)

    def update(self, data: dict[str, np.ndarray], indices: np.ndarray) -> None:
        self.rows += len(indices)
        good_indices = indices[data["status"][indices] == 0]
        self.failures += len(indices) - len(good_indices)
        if not len(good_indices):
            return
        self.good += len(good_indices)
        for alpha in ALPHAS:
            tag = f"{int(round(100 * alpha)):02d}"
            self.counts[f"reject_score_{tag}"] += int(
                np.count_nonzero(data["p_score"][good_indices] < alpha)
            )
            self.counts[f"reject_oracle_{tag}"] += int(
                np.count_nonzero(data["p_oracle"][good_indices] < alpha)
            )
            self.counts[f"reject_chi_d_{tag}"] += int(
                np.count_nonzero(data["p_chi_d"][good_indices] < alpha)
            )
            self.counts[f"reject_binomial_{tag}"] += int(
                np.count_nonzero(data["p_binomial"][good_indices] < alpha)
            )
        for confidence in CONFIDENCES:
            tag = f"{int(round(100 * confidence)):02d}"
            cutoff = float(chi2.ppf(confidence, df=self.d))
            self.counts[f"coverage_h_{tag}"] += int(
                np.count_nonzero(data["d2_h"][good_indices] <= cutoff)
            )
            self.counts[f"coverage_h_oracle_{tag}"] += int(
                np.count_nonzero(data["d2_h_oracle"][good_indices] <= cutoff)
            )

        active_masks = data["active_mask_hat"][good_indices]
        detected_90 = data["detect_mask_90"][good_indices]
        detected_95 = data["detect_mask_95"][good_indices]
        for j in range(self.d):
            bit = 1 << j
            self.counts[f"projection_active_{j + 1}"] += int(
                np.count_nonzero(active_masks & bit)
            )
            self.counts[f"detect90_{j + 1}"] += int(np.count_nonzero(detected_90 & bit))
            self.counts[f"detect95_{j + 1}"] += int(np.count_nonzero(detected_95 & bit))
        false_bits = ((1 << self.d) - 1) & ~self.true_mask
        self.counts["false_detection_any_95"] += int(
            np.count_nonzero(detected_95 & false_bits)
        )
        self.counts["detect_all_true_95"] += int(
            np.count_nonzero((detected_95 & self.true_mask) == self.true_mask)
        )
        self.counts["detected_subset_true_95"] += int(
            np.count_nonzero((detected_95 & ~self.true_mask) == 0)
        )

        y = np.column_stack([data[f"y{j + 1}"][good_indices] for j in range(self.d)])
        hhat = np.column_stack(
            [data[f"hhat{j + 1}"][good_indices] for j in range(self.d)]
        )
        self.sum_y += np.sum(y, axis=0)
        self.sum_yy += y.T @ y
        self.sum_hhat += np.sum(hhat, axis=0)
        for name in (
            "correlation_error_max",
            "information_error_max",
            "score_statistic",
            "oracle_statistic",
        ):
            values = data[name][good_indices]
            self.scalar_sums[name] += float(np.sum(values))
            self.scalar_max[name] = max(self.scalar_max[name], float(np.max(values)))
        self.counts["log_safeguards"] += int(np.sum(data["log_safeguards"][good_indices]))

        geometry_indices = good_indices[data["geometry_ok"][good_indices] == 1]
        for name in (
            "hausdorff_modes",
            "hausdorff_envelopes",
            "estimated_gap",
            "lecam_large_error",
            "complementarity_residual",
            "ghost_count_hat",
            "mode_count_hat",
            "envelope_count_hat",
        ):
            values = np.asarray(data[name][geometry_indices], dtype=float)
            values = values[np.isfinite(values)]
            self.geometry[name].extend(map(float, values))

    def summary(self) -> dict[str, object]:
        output: dict[str, object] = dict(self.scenario)
        output["coverage_estimand"] = "local_h_chi_square_ellipsoid"
        output["geometry_coordinate_system"] = "local_standardized_n1_4_Q_delta_U"
        output["geometry_estimand"] = "plug_in_modes_and_envelope"
        output.update({"rows": self.rows, "good_rows": self.good, "failed_rows": self.failures})
        for alpha in ALPHAS:
            tag = f"{int(round(100 * alpha)):02d}"
            for method in ("score", "oracle", "chi_d", "binomial"):
                name = f"reject_{method}_{tag}"
                output.update(probability_fields(name, self.counts[name], self.good))
        for confidence in CONFIDENCES:
            tag = f"{int(round(100 * confidence)):02d}"
            for method in ("h", "h_oracle"):
                name = f"coverage_{method}_{tag}"
                output.update(probability_fields(name, self.counts[name], self.good))
        for j in range(self.d):
            for name in (
                f"projection_active_{j + 1}",
                f"detect90_{j + 1}",
                f"detect95_{j + 1}",
            ):
                output.update(probability_fields(name, self.counts[name], self.good))
        for name in (
            "false_detection_any_95",
            "detect_all_true_95",
            "detected_subset_true_95",
        ):
            output.update(probability_fields(name, self.counts[name], self.good))

        if self.good:
            mean_y = self.sum_y / self.good
            covariance_y = self.sum_yy / self.good - np.outer(mean_y, mean_y)
            mean_hhat = self.sum_hhat / self.good
            for j in range(self.d):
                output[f"mean_y{j + 1}"] = mean_y[j]
                output[f"bias_y{j + 1}"] = mean_y[j] - self.h[j]
                output[f"mean_hhat{j + 1}"] = mean_hhat[j]
                output[f"var_y{j + 1}"] = covariance_y[j, j]
                for k in range(j):
                    output[f"cov_y{j + 1}_{k + 1}"] = covariance_y[j, k]
            for name, value in self.scalar_sums.items():
                output[f"mean_{name}"] = value / self.good
            for name, value in self.scalar_max.items():
                output[f"max_{name}"] = value
        output["log_safeguards"] = self.counts["log_safeguards"]

        geometry_n = len(self.geometry["hausdorff_modes"])
        output["geometry_rows"] = geometry_n
        for name, values_list in self.geometry.items():
            values = np.asarray(values_list, dtype=float)
            if values.size:
                output[f"geometry_mean_{name}"] = float(np.mean(values))
                output[f"geometry_q50_{name}"] = float(np.quantile(values, 0.50))
                output[f"geometry_q90_{name}"] = float(np.quantile(values, 0.90))
                output[f"geometry_q95_{name}"] = float(np.quantile(values, 0.95))
        return output


def write_dict_rows(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_pair_summaries(
    scenarios: list[dict[str, str]],
    pair_records: dict[int, dict[int, dict[str, float]]],
    correlations: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    by_pair: dict[str, list[dict[str, str]]] = defaultdict(list)
    for scenario in scenarios:
        if scenario["pair_id"]:
            by_pair[scenario["pair_id"]].append(scenario)
    results: list[dict[str, object]] = []
    for pair_id, members in sorted(by_pair.items()):
        reference_candidates = [row for row in members if row["pair_role"] == "F0"]
        if len(reference_candidates) != 1:
            continue
        reference = reference_candidates[0]
        ref_index = int(reference["scenario_index"])
        ref_data = pair_records.get(ref_index, {})
        d = int(reference["d"])
        n = int(reference["n"])
        R = correlations[reference["structure_id"]]
        K = np.linalg.inv(R)
        information = efficient_information(R)
        h_ref = np.asarray([float(reference[f"h{j + 1}"]) for j in range(d)])
        geom_ref = modal_summary(K, modal_h_from_local_h(h_ref, n))
        for comparator in members:
            if comparator is reference:
                continue
            cmp_index = int(comparator["scenario_index"])
            cmp_data = pair_records.get(cmp_index, {})
            common = sorted(set(ref_data) & set(cmp_data))
            if not common:
                continue
            h_cmp = np.asarray([float(comparator[f"h{j + 1}"]) for j in range(d)])
            geom_cmp = modal_summary(K, modal_h_from_local_h(h_cmp, n))
            information_distance_squared = float(
                (h_cmp - h_ref) @ information @ (h_cmp - h_ref)
            )
            information_distance = math.sqrt(max(0.0, information_distance_squared))
            gaussian_tv = 2.0 * float(norm.cdf(information_distance / 2.0)) - 1.0
            row: dict[str, object] = {
                "pair_id": pair_id,
                "structure_id": reference["structure_id"],
                "n": n,
                "reference_role": reference["pair_role"],
                "comparator_role": comparator["pair_role"],
                "paired_reps": len(common),
                "target_modes_hausdorff": hausdorff(
                    np.asarray(geom_ref["modes"]), np.asarray(geom_cmp["modes"])
                ),
                "target_envelopes_hausdorff": hausdorff(
                    np.asarray(geom_ref["envelope"]), np.asarray(geom_cmp["envelope"])
                ),
                "reference_gap": float(geom_ref["gap"]),
                "comparator_gap": float(geom_cmp["gap"]),
                "gaussian_shift_information_distance_squared": information_distance_squared,
                "gaussian_shift_total_variation": gaussian_tv,
                "gaussian_two_point_average_testing_error": float(
                    norm.cdf(-information_distance / 2.0)
                ),
            }
            metrics = ["reject05"]
            metrics.extend(f"active_{j + 1}" for j in range(d))
            metrics.extend(f"detect_{j + 1}" for j in range(d))
            for metric in metrics:
                differences = np.asarray(
                    [cmp_data[rep][metric] - ref_data[rep][metric] for rep in common],
                    dtype=float,
                )
                row[f"paired_diff_{metric}"] = float(np.mean(differences))
                row[f"paired_se_{metric}"] = float(
                    np.std(differences, ddof=1) / math.sqrt(len(differences))
                )
            geometry_common = [
                rep
                for rep in common
                if np.isfinite(ref_data[rep].get("hausdorff_modes", math.nan))
                and np.isfinite(cmp_data[rep].get("hausdorff_modes", math.nan))
            ]
            row["paired_geometry_reps"] = len(geometry_common)
            if geometry_common:
                ref_errors = np.asarray(
                    [ref_data[rep]["hausdorff_modes"] for rep in geometry_common]
                )
                cmp_errors = np.asarray(
                    [cmp_data[rep]["hausdorff_modes"] for rep in geometry_common]
                )
                row["mean_reference_modes_error"] = float(np.mean(ref_errors))
                row["mean_comparator_modes_error"] = float(np.mean(cmp_errors))
                if float(geom_ref["gap"]) > 1e-12:
                    threshold = float(geom_ref["gap"]) / 3.0
                    row["lecam_threshold"] = threshold
                    separation = float(row["target_modes_hausdorff"])
                    separation_condition = 2.0 * threshold < separation - 1e-12
                    row["lecam_separation_condition"] = int(separation_condition)
                    if not separation_condition:
                        raise RuntimeError(
                            f"Le Cam targets are not separated for pair {pair_id}"
                        )
                    if separation_condition:
                        row["lecam_estimation_average_risk_lower_bound"] = float(
                            norm.cdf(-information_distance / 2.0)
                        )
                    row["prob_reference_error_ge_gap_over_3"] = float(
                        np.mean(ref_errors >= threshold)
                    )
                    row["prob_comparator_error_ge_gap_over_3"] = float(
                        np.mean(cmp_errors >= threshold)
                    )
                    reference_large = ref_errors >= threshold
                    comparator_large = cmp_errors >= threshold
                    row["crn_prob_either_error_ge_gap_over_3"] = float(
                        np.mean(np.maximum(ref_errors, cmp_errors) >= threshold)
                    )
                    marginal_average = 0.5 * (
                        reference_large.astype(float) + comparator_large.astype(float)
                    )
                    row["average_marginal_risk_ge_gap_over_3"] = float(
                        np.mean(marginal_average)
                    )
                    row["average_marginal_risk_mcse"] = float(
                        np.std(marginal_average, ddof=1) / math.sqrt(len(marginal_average))
                    )
            results.append(row)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--correlations", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    manifest = read_csv(pathlib.Path(args.manifest))
    scenario_path = pathlib.Path(args.scenarios)
    scenario_sha = sha256_file(scenario_path)
    scenarios = read_csv(scenario_path)
    scenario_by_index = {int(row["scenario_index"]): row for row in scenarios}
    scenarios_by_base: dict[str, list[dict[str, str]]] = defaultdict(list)
    for scenario in scenarios:
        scenarios_by_base[scenario["base_id"]].append(scenario)
    output_dir = pathlib.Path(args.output_dir)
    try:
        manifest_stage = validate_manifest(manifest, scenarios_by_base, scenario_sha)
    except Exception as exc:
        audit = {
            "status": "failed",
            "manifest_chunks": len(manifest),
            "manifest_error": f"{type(exc).__name__}: {exc}",
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "audit.json").write_text(
            json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(audit, indent=2, sort_keys=True))
        raise SystemExit(2) from exc
    accumulators = {index: Accumulator(row) for index, row in scenario_by_index.items()}
    correlation_path = pathlib.Path(args.correlations)
    correlation_sha = sha256_file(correlation_path)
    correlations = {
        key: np.asarray(value, dtype=float)
        for key, value in json.loads(correlation_path.read_text()).items()
    }
    run_dir = pathlib.Path(args.run_dir)

    missing_rows: list[dict[str, str]] = []
    corrupt: list[dict[str, object]] = []
    hashes: set[str] = set()
    master_seeds: set[int] = set()
    numpy_versions: set[str] = set()
    scipy_versions: set[str] = set()
    observed_keys: set[tuple[int, int]] = set()
    duplicate_keys = 0
    pair_records: dict[int, dict[int, dict[str, float]]] = defaultdict(dict)
    total_chunk_seconds = 0.0
    loaded_files = 0
    expected_code_hash = current_code_sha256()

    required_columns = INT_COLUMNS + FLOAT_COLUMNS
    for manifest_row in manifest:
        base_reference = scenarios_by_base[manifest_row["base_id"]][0]
        identity_ok = True
        for identity_field in ("base_index", "structure_id", "n", "d"):
            if manifest_row[identity_field] != base_reference[identity_field]:
                missing_rows.append(manifest_row)
                corrupt.append(
                    {
                        "path": str(output_path(run_dir, manifest_row)),
                        "error": f"manifest identity mismatch: {identity_field}",
                    }
                )
                identity_ok = False
                break
        if not identity_ok:
            continue
        path = output_path(run_dir, manifest_row)
        if not path.exists():
            missing_rows.append(manifest_row)
            continue
        try:
            with np.load(path, allow_pickle=False) as saved:
                if "metadata_json" not in saved or any(
                    name not in saved for name in required_columns
                ):
                    raise ValueError("required column missing")
                metadata = json.loads(str(saved["metadata_json"].item()))
                if (
                    manifest_row["scenario_sha256"] != scenario_sha
                    or metadata["scenario_sha256"] != scenario_sha
                ):
                    raise ValueError("scenario hash mismatch")
                if metadata["base_id"] != manifest_row["base_id"]:
                    raise ValueError("base_id mismatch")
                for identity_field in ("base_index", "n", "d"):
                    if int(metadata[identity_field]) != int(manifest_row[identity_field]):
                        raise ValueError(f"chunk identity mismatch: {identity_field}")
                if metadata["structure_id"] != manifest_row["structure_id"]:
                    raise ValueError("chunk identity mismatch: structure_id")
                for range_field in ("rep_start", "rep_end"):
                    if int(metadata[range_field]) != int(manifest_row[range_field]):
                        raise ValueError(f"chunk range mismatch: {range_field}")
                if metadata.get("correlation_sha256") != correlation_sha:
                    raise ValueError("correlation hash mismatch")
                if int(metadata.get("format_version", -1)) != 1:
                    raise ValueError("unsupported output format version")
                if metadata.get("code_sha256") != expected_code_hash:
                    raise ValueError("code hash mismatch")
                if int(metadata.get("master_seed", -1)) != 20260808:
                    raise ValueError("master seed mismatch")
                if metadata.get("numpy_version") != np.__version__:
                    raise ValueError("NumPy version mismatch")
                if metadata.get("scipy_version") != scipy.__version__:
                    raise ValueError("SciPy version mismatch")
                if int(metadata.get("failed_rows", -1)) != 0:
                    raise ValueError("chunk metadata reports failed rows")
                expected_keys = expected_chunk_keys(
                    scenarios_by_base[manifest_row["base_id"]], manifest_row
                )
                if int(metadata.get("row_count", -1)) != len(expected_keys):
                    raise ValueError("chunk row_count mismatch")
                if any(saved[name].shape != (len(expected_keys),) for name in required_columns):
                    raise ValueError("scientific column has an invalid shape")
                data = {name: saved[name] for name in saved.files if name != "metadata_json"}
            actual_keys = set(zip(map(int, data["scenario_index"]), map(int, data["rep_id"])))
            if len(actual_keys) != len(data["scenario_index"]) or actual_keys != expected_keys:
                raise ValueError("chunk has missing, extra, or duplicate scenario-replicate keys")
            if np.any(data["status"] != 0):
                raise ValueError("chunk contains failed scenario rows")
            finite_columns = (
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
            )
            if any(np.any(~np.isfinite(data[name])) for name in finite_columns):
                raise ValueError("non-finite mandatory scientific value")
            if any(
                np.any((data[name] < 0.0) | (data[name] > 1.0))
                for name in ("p_score", "p_oracle", "p_chi_d", "p_binomial")
            ):
                raise ValueError("p-value outside [0,1]")
            hashes.add(metadata["code_sha256"])
            master_seeds.add(int(metadata["master_seed"]))
            numpy_versions.add(str(metadata["numpy_version"]))
            scipy_versions.add(str(metadata["scipy_version"]))
            total_chunk_seconds += float(metadata["elapsed_seconds"])
            loaded_files += 1
            for key in actual_keys:
                if key in observed_keys:
                    duplicate_keys += 1
                observed_keys.add(key)
            for scenario_index in np.unique(data["scenario_index"]):
                scenario_index = int(scenario_index)
                indices = np.flatnonzero(data["scenario_index"] == scenario_index)
                accumulators[scenario_index].update(data, indices)
                scenario = scenario_by_index[scenario_index]
                if scenario["pair_id"]:
                    d = int(scenario["d"])
                    for index in indices[data["status"][indices] == 0]:
                        rep_id = int(data["rep_id"][index])
                        pair_record = {
                            "reject05": float(data["p_score"][index] < 0.05),
                        }
                        for j in range(d):
                            bit = 1 << j
                            pair_record[f"active_{j + 1}"] = float(
                                bool(int(data["active_mask_hat"][index]) & bit)
                            )
                            pair_record[f"detect_{j + 1}"] = float(
                                bool(int(data["detect_mask_95"][index]) & bit)
                            )
                        pair_record["hausdorff_modes"] = float(
                            data["hausdorff_modes"][index]
                        )
                        pair_records[scenario_index][rep_id] = pair_record
        except Exception as exc:
            missing_rows.append(manifest_row)
            corrupt.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})

    summaries = [accumulators[index].summary() for index in sorted(accumulators)]
    pair_summaries = build_pair_summaries(scenarios, pair_records, correlations)
    write_dict_rows(output_dir / "scenario_summary.csv", summaries)
    write_dict_rows(output_dir / "paired_face_summary.csv", pair_summaries)
    retry_rows: list[dict[str, object]] = []
    for retry_index, manifest_row in enumerate(missing_rows):
        retry_row: dict[str, object] = dict(manifest_row)
        retry_row["original_chunk_index"] = manifest_row["chunk_index"]
        retry_row["chunk_index"] = retry_index
        retry_rows.append(retry_row)
    write_dict_rows(output_dir / "retry_manifest.csv", retry_rows)

    failed_rows = sum(accumulator.failures for accumulator in accumulators.values())
    safeguards = sum(accumulator.counts["log_safeguards"] for accumulator in accumulators.values())
    max_residual = max(
        [
            max(accumulator.geometry["complementarity_residual"], default=0.0)
            for accumulator in accumulators.values()
        ],
        default=0.0,
    )
    audit = {
        "status": (
            "passed"
            if not missing_rows
            and not corrupt
            and not duplicate_keys
            and failed_rows == 0
            and len(hashes) <= 1
            and hashes == {expected_code_hash}
            and master_seeds == {20260808}
            and numpy_versions == {np.__version__}
            and scipy_versions == {scipy.__version__}
            and safeguards == 0
            and max_residual <= 1e-8
            else "failed"
        ),
        "manifest_chunks": len(manifest),
        "manifest_stage": manifest_stage,
        "loaded_chunks": loaded_files,
        "missing_or_retry_chunks": len(missing_rows),
        "corrupt_chunks": corrupt,
        "duplicate_scenario_rep_keys": duplicate_keys,
        "code_hashes": sorted(hashes),
        "expected_code_hash": expected_code_hash,
        "master_seeds": sorted(master_seeds),
        "numpy_versions": sorted(numpy_versions),
        "scipy_versions": sorted(scipy_versions),
        "failed_rows": failed_rows,
        "log_safeguards": safeguards,
        "max_complementarity_residual": max_residual,
        "aggregate_worker_cpu_seconds": total_chunk_seconds,
        "scenario_count": len(scenarios),
        "pair_comparison_count": len(pair_summaries),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    if audit["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

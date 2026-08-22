#!/usr/bin/env python3
"""Primary real-data analysis for the AIS body-size application."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys
from collections import Counter
from typing import Any

import numpy as np
import scipy
from scipy.stats import chi2

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modal_geometry import modal_summary  # noqa: E402
from score_core import (  # noqa: E402
    chi_bar_critical,
    cone_projection,
    modal_h_from_local_h,
    score_inference,
)


EXPECTED_DATA_SHA256 = "be935334eb1ef053e155d888dc9d86134a6afab6f5a3db73ce783187b7d460f3"
VARIABLES = ("lbm", "ht", "wt")
VARIABLE_LABELS = ("Lean body mass (kg)", "Height (cm)", "Weight (kg)")
N_EXPECTED = 202
PRIMARY_CONFIDENCE = 0.95


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def to_builtin(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    return value


def load_ais(path: pathlib.Path) -> tuple[list[dict[str, str]], np.ndarray]:
    actual_hash = sha256_file(path)
    if actual_hash != EXPECTED_DATA_SHA256:
        raise RuntimeError(
            f"AIS data hash mismatch: expected {EXPECTED_DATA_SHA256}, got {actual_hash}"
        )
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != N_EXPECTED:
        raise RuntimeError(f"expected {N_EXPECTED} AIS rows, found {len(rows)}")
    expected_columns = {
        "rownames",
        "rcc",
        "wcc",
        "hc",
        "hg",
        "ferr",
        "bmi",
        "ssf",
        "pcBfat",
        "lbm",
        "ht",
        "wt",
        "sex",
        "sport",
    }
    if set(rows[0]) != expected_columns:
        raise RuntimeError("AIS columns differ from the frozen data contract")
    if [int(row["rownames"]) for row in rows] != list(range(1, N_EXPECTED + 1)):
        raise RuntimeError("AIS row identifiers are not exactly 1,...,202")
    if Counter(row["sex"] for row in rows) != Counter({"f": 100, "m": 102}):
        raise RuntimeError("AIS sex counts differ from the documented data")
    x = np.asarray([[float(row[name]) for name in VARIABLES] for row in rows])
    if x.shape != (N_EXPECTED, 3) or not np.all(np.isfinite(x)):
        raise RuntimeError("the frozen AIS body-size block is incomplete or non-finite")
    return rows, x


def distance_to_restricted_cone(
    y: np.ndarray, information: np.ndarray, allowed_mask: int
) -> tuple[float, np.ndarray, int]:
    score = information @ y
    projection = cone_projection(score, information, allowed_mask=allowed_mask)
    distance = float(y @ information @ y - projection.statistic)
    return max(0.0, distance), projection.h, int(projection.active_mask)


def analyze_subset(x: np.ndarray) -> dict[str, Any]:
    result = score_inference(x)
    fit = result["fit"]
    cone = result["cone"]
    return {
        "n": int(x.shape[0]),
        "statistic": float(cone.statistic),
        "p_value": float(result["p_value"]),
        "active_mask": int(cone.active_mask),
        "h_hat": np.asarray(cone.h),
        "y": np.asarray(result["y"]),
        "correlation": np.asarray(fit.correlation),
        "log_safeguards": int(result["log_safeguards"]),
    }


def write_csv(path: pathlib.Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows, x = load_ais(args.data)
    n, d = x.shape
    sex_array = np.asarray([row["sex"] for row in rows])
    result = score_inference(x)
    fit = result["fit"]
    cone = result["cone"]
    y = np.asarray(result["y"])
    information = np.asarray(result["information"])
    h_hat = np.asarray(cone.h)
    correlation = np.asarray(fit.correlation)
    precision = np.linalg.inv(correlation)
    cutoff = float(chi2.ppf(PRIMARY_CONFIDENCE, df=d))
    asymptotic_critical = float(chi_bar_critical(1.0 - PRIMARY_CONFIDENCE, result["weights"]))

    face_rows: list[dict[str, Any]] = []
    intersecting_masks: list[int] = []
    for allowed_mask in range(1 << d):
        distance, closest_h, projected_mask = distance_to_restricted_cone(
            y, information, allowed_mask
        )
        intersects = distance <= cutoff + 2e-12
        if intersects:
            intersecting_masks.append(allowed_mask)
        face_rows.append(
            {
                "allowed_mask": allowed_mask,
                "allowed_coordinates": "+".join(
                    VARIABLES[j] for j in range(d) if allowed_mask & (1 << j)
                )
                or "origin",
                "minimum_d2": f"{distance:.16g}",
                "cutoff_95": f"{cutoff:.16g}",
                "intersects_h95": int(intersects),
                "projection_active_mask": projected_mask,
                "closest_h_lbm": f"{closest_h[0]:.16g}",
                "closest_h_ht": f"{closest_h[1]:.16g}",
                "closest_h_wt": f"{closest_h[2]:.16g}",
            }
        )
    write_csv(
        args.output / "confidence_faces.csv",
        list(face_rows[0]),
        face_rows,
    )

    local_geometry = modal_summary(precision, h_hat)
    finite_h = modal_h_from_local_h(h_hat, n)
    finite_geometry = modal_summary(precision, finite_h)
    scale_factor = n ** (-0.25)

    modal_rows: list[dict[str, Any]] = []
    genuine = np.asarray(local_geometry["modes"])
    envelope = np.asarray(local_geometry["envelope"])
    for point_index, local_point in enumerate(envelope, start=1):
        distances = np.linalg.norm(genuine - local_point, axis=1)
        kind = "genuine" if float(np.min(distances)) <= 2e-8 else "ghost"
        observed = np.asarray(fit.mu) + scale_factor * np.asarray(fit.scale) * local_point
        modal_rows.append(
            {
                "point": point_index,
                "kind": kind,
                "local_lbm": f"{local_point[0]:.16g}",
                "local_ht": f"{local_point[1]:.16g}",
                "local_wt": f"{local_point[2]:.16g}",
                "observed_lbm_kg": f"{observed[0]:.16g}",
                "observed_height_cm": f"{observed[1]:.16g}",
                "observed_weight_kg": f"{observed[2]:.16g}",
            }
        )
    write_csv(args.output / "plug_in_modal_points.csv", list(modal_rows[0]), modal_rows)

    # The two fitted modes are unlabeled.  We order them by lean body mass,
    # assign each athlete to the nearest mode in the restricted-correlation
    # Mahalanobis metric, and only then compare the assignments with sex.  Sex
    # is therefore a post-fit descriptive check, not an input to the method.
    ordered_modes = genuine[np.argsort(genuine[:, 0])]
    standardized_modes = scale_factor * ordered_modes
    squared_distances = np.column_stack(
        [
            np.einsum(
                "ni,ij,nj->n",
                np.asarray(fit.residuals) - mode,
                precision,
                np.asarray(fit.residuals) - mode,
            )
            for mode in standardized_modes
        ]
    )
    nearest_mode = np.argmin(squared_distances, axis=1)
    mode_sides = np.asarray(("lower_lbm", "higher_lbm"))
    expected_side_from_sex = np.where(sex_array == "f", 0, 1)
    aligned = nearest_mode == expected_side_from_sex
    alignment_rows: list[dict[str, Any]] = []
    for row_index in range(n):
        alignment_rows.append(
            {
                "row": row_index + 1,
                "sex": sex_array[row_index],
                "nearest_mode_side": mode_sides[nearest_mode[row_index]],
                "distance_squared_lower_lbm": f"{squared_distances[row_index, 0]:.16g}",
                "distance_squared_higher_lbm": f"{squared_distances[row_index, 1]:.16g}",
                "aligned_lower_female_higher_male": int(aligned[row_index]),
            }
        )
    write_csv(
        args.output / "mode_label_alignment.csv",
        list(alignment_rows[0]),
        alignment_rows,
    )
    alignment_counts = {
        side: {
            sex: int(np.count_nonzero((nearest_mode == side_index) & (sex_array == sex)))
            for sex in ("f", "m")
        }
        for side_index, side in enumerate(mode_sides)
    }
    female_alignment = float(np.mean(nearest_mode[sex_array == "f"] == 0))
    male_alignment = float(np.mean(nearest_mode[sex_array == "m"] == 1))

    sex_rows: list[dict[str, Any]] = []
    sex_summaries: dict[str, Any] = {}
    for sex in ("f", "m"):
        subset = x[sex_array == sex]
        subset_result = analyze_subset(subset)
        means = np.mean(subset, axis=0)
        sex_rows.append(
            {
                "sex": sex,
                "n": subset_result["n"],
                "mean_lbm_kg": f"{means[0]:.16g}",
                "mean_height_cm": f"{means[1]:.16g}",
                "mean_weight_kg": f"{means[2]:.16g}",
                "score_statistic": f"{subset_result['statistic']:.16g}",
                "p_value": f"{subset_result['p_value']:.16g}",
                "active_mask": subset_result["active_mask"],
                "log_safeguards": subset_result["log_safeguards"],
            }
        )
        sex_summaries[sex] = subset_result
    write_csv(args.output / "sex_sensitivity.csv", list(sex_rows[0]), sex_rows)

    loo_rows: list[dict[str, Any]] = []
    for omitted in range(n):
        subset_result = analyze_subset(np.delete(x, omitted, axis=0))
        loo_rows.append(
            {
                "omitted_row": omitted + 1,
                "p_value": f"{subset_result['p_value']:.16g}",
                "statistic": f"{subset_result['statistic']:.16g}",
                "active_mask": subset_result["active_mask"],
                "log_safeguards": subset_result["log_safeguards"],
            }
        )
    write_csv(args.output / "leave_one_out.csv", list(loo_rows[0]), loo_rows)
    loo_p = np.asarray([float(row["p_value"]) for row in loo_rows])
    loo_masks = Counter(int(row["active_mask"]) for row in loo_rows)

    correlation_rows = []
    for j, left in enumerate(VARIABLES):
        for k, right in enumerate(VARIABLES):
            correlation_rows.append(
                {
                    "row_variable": left,
                    "column_variable": right,
                    "correlation": f"{correlation[j, k]:.16g}",
                    "information": f"{information[j, k]:.16g}",
                    "precision": f"{precision[j, k]:.16g}",
                }
            )
    write_csv(
        args.output / "matrices_long.csv",
        list(correlation_rows[0]),
        correlation_rows,
    )

    primary = {
        "status": "passed",
        "data": {
            "name": "Australian Institute of Sport",
            "source_file": args.data.name,
            "sha256": sha256_file(args.data),
            "n": n,
            "variables": list(VARIABLES),
            "variable_labels": list(VARIABLE_LABELS),
            "sex_counts": dict(Counter(row["sex"] for row in rows)),
            "sport_counts": dict(sorted(Counter(row["sport"] for row in rows).items())),
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "restricted_fit": {
            "mu": np.asarray(fit.mu),
            "scale_mle": np.asarray(fit.scale),
            "correlation": correlation,
            "precision": precision,
            "correlation_eigenvalues": np.linalg.eigvalsh(correlation),
        },
        "score_inference": {
            "delta_score": np.asarray(result["delta_score"]),
            "information": information,
            "information_eigenvalues": np.linalg.eigvalsh(information),
            "y": y,
            "h_hat": h_hat,
            "active_mask": int(cone.active_mask),
            "statistic": float(cone.statistic),
            "sqrt_statistic": math.sqrt(float(cone.statistic)),
            "p_value": float(result["p_value"]),
            "p_chi_d": float(result["p_chi_d"]),
            "p_binomial": float(result["p_binomial"]),
            "chi_bar_weights": np.asarray(result["weights"]),
            "critical_value_05": asymptotic_critical,
            "log_safeguards": int(result["log_safeguards"]),
        },
        "confidence_parameter_set": {
            "confidence": PRIMARY_CONFIDENCE,
            "chi_square_cutoff": cutoff,
            "distance_y_to_cone_squared": float(
                (y - h_hat) @ information @ (y - h_hat)
            ),
            "nonempty": bool(
                float((y - h_hat) @ information @ (y - h_hat)) <= cutoff + 2e-12
            ),
            "intersecting_allowed_masks": intersecting_masks,
            "origin_in_set": bool(float(y @ information @ y) <= cutoff + 2e-12),
        },
        "plug_in_local_geometry": local_geometry,
        "post_fit_sex_alignment": {
            "labels_used_in_fit": False,
            "assignment_metric": "restricted-correlation Mahalanobis distance",
            "mode_order": ["lower_lbm", "higher_lbm"],
            "counts": alignment_counts,
            "agreement_proportion": float(np.mean(aligned)),
            "female_lower_mode_proportion": female_alignment,
            "male_higher_mode_proportion": male_alignment,
            "balanced_agreement": 0.5 * (female_alignment + male_alignment),
        },
        "finite_bridge_diagnostic": {
            "delta_hat_first_order": h_hat / math.sqrt(n),
            "modal_h": finite_h,
            "geometry": finite_geometry,
        },
        "leave_one_out": {
            "replicates": n,
            "p_value_min": float(np.min(loo_p)),
            "p_value_max": float(np.max(loo_p)),
            "active_mask_counts": dict(sorted(loo_masks.items())),
        },
        "sex_sensitivity": sex_summaries,
    }
    with (args.output / "primary_results.json").open("w", encoding="utf-8") as stream:
        json.dump(to_builtin(primary), stream, indent=2, sort_keys=True)
        stream.write("\n")

    if int(result["log_safeguards"]) != 0:
        raise RuntimeError("primary analysis used a log safeguard")
    if not primary["confidence_parameter_set"]["nonempty"]:
        raise RuntimeError("the primary 95% parameter confidence set is empty")
    if int(local_geometry["mode_count"]) != 2:
        raise RuntimeError("the frozen AIS plug-in face must have two genuine modes")
    if int(local_geometry["envelope_count"]) != 8:
        raise RuntimeError("the frozen AIS plug-in envelope must have eight points")
    if int(local_geometry["ghost_count"]) != 6:
        raise RuntimeError("the frozen AIS plug-in envelope must have six ghosts")
    if alignment_counts != {
        "lower_lbm": {"f": 94, "m": 13},
        "higher_lbm": {"f": 6, "m": 89},
    }:
        raise RuntimeError("the frozen AIS post-fit label-alignment contract changed")
    print(
        "AIS PRIMARY GATE: PASSED "
        f"n={n} statistic={cone.statistic:.8f} p={result['p_value']:.10g} "
        f"modes={local_geometry['mode_count']} ghosts={local_geometry['ghost_count']}"
    )


if __name__ == "__main__":
    main()

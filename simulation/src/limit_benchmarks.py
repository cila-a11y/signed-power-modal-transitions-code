#!/usr/bin/env python3
"""Monte Carlo benchmarks in the exact efficient Gaussian shift experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import chi2


HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from score_core import (  # noqa: E402
    batch_cone_projection,
    chi_bar_critical,
    chi_bar_weights,
    efficient_information,
)


ALPHAS = (0.01, 0.05, 0.10)
MASTER_SEED = 20260808


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def h_vector(row: dict[str, str]) -> np.ndarray:
    return np.asarray([float(row[f"h{j + 1}"]) for j in range(int(row["d"]))])


def key_for(row: dict[str, str]) -> tuple[object, ...]:
    h = h_vector(row)
    return (row["structure_id"],) + tuple(np.round(h, 14))


def write_rows(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for name in row:
            if name not in seen:
                fields.append(name)
                seen.add(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--correlations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=1000000)
    parser.add_argument("--batch-size", type=int, default=100000)
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED)
    args = parser.parse_args()
    if args.draws <= 0 or args.batch_size <= 0:
        raise ValueError("draws and batch-size must be positive")

    scenarios = read_csv(pathlib.Path(args.scenarios))
    correlations = {
        key: np.asarray(value, dtype=float)
        for key, value in json.loads(pathlib.Path(args.correlations).read_text()).items()
    }
    unique: dict[tuple[object, ...], dict[str, str]] = {}
    for scenario in scenarios:
        unique.setdefault(key_for(scenario), scenario)
    by_structure: dict[str, list[tuple[object, ...]]] = defaultdict(list)
    for key in unique:
        by_structure[str(key[0])].append(key)

    accumulators: dict[tuple[object, ...], dict[str, object]] = {}
    for key, scenario in unique.items():
        d = int(scenario["d"])
        accumulators[key] = {
            "reject": {alpha: 0 for alpha in ALPHAS},
            "active": np.zeros(d, dtype=np.int64),
            "detect95": np.zeros(d, dtype=np.int64),
            "coverage95": 0,
            "sum_y": np.zeros(d),
            "sum_yy": np.zeros((d, d)),
        }

    for structure_position, structure in enumerate(sorted(by_structure), start=1):
        R = correlations[structure]
        information = efficient_information(R)
        inverse_information = np.linalg.inv(information)
        weights = chi_bar_weights(information)
        critical = {alpha: chi_bar_critical(alpha, weights) for alpha in ALPHAS}
        cutoff95 = float(chi2.ppf(0.95, df=R.shape[0]))
        L = np.linalg.cholesky(information)
        rng = np.random.default_rng(
            np.random.SeedSequence([int(args.master_seed), 900000 + structure_position])
        )
        completed = 0
        while completed < args.draws:
            batch = min(args.batch_size, args.draws - completed)
            noise = rng.standard_normal((batch, R.shape[0])) @ L.T
            for key in by_structure[structure]:
                scenario = unique[key]
                h = h_vector(scenario)
                delta_scores = noise + information @ h
                projected_h, statistics, active_masks = batch_cone_projection(
                    delta_scores, information
                )
                del projected_h
                y = delta_scores @ inverse_information.T
                accumulator = accumulators[key]
                for alpha in ALPHAS:
                    accumulator["reject"][alpha] += int(
                        np.count_nonzero(statistics > critical[alpha])
                    )
                for j in range(R.shape[0]):
                    bit = 1 << j
                    accumulator["active"][j] += int(np.count_nonzero(active_masks & bit))
                    allowed = ((1 << R.shape[0]) - 1) & ~bit
                    _, face_statistics, _ = batch_cone_projection(
                        delta_scores, information, allowed_mask=allowed
                    )
                    total_distance = np.einsum("ij,jk,ik->i", y, information, y)
                    face_distance = np.maximum(0.0, total_distance - face_statistics)
                    accumulator["detect95"][j] += int(
                        np.count_nonzero(face_distance > cutoff95)
                    )
                differences = y - h
                d2 = np.einsum("ij,jk,ik->i", differences, information, differences)
                accumulator["coverage95"] += int(np.count_nonzero(d2 <= cutoff95))
                accumulator["sum_y"] += np.sum(y, axis=0)
                accumulator["sum_yy"] += y.T @ y
            completed += batch
        print(f"structure={structure} unique_h={len(by_structure[structure])} draws={args.draws}")

    output_rows: list[dict[str, object]] = []
    for scenario in scenarios:
        key = key_for(scenario)
        accumulator = accumulators[key]
        d = int(scenario["d"])
        h = h_vector(scenario)
        mean_y = accumulator["sum_y"] / args.draws
        covariance_y = accumulator["sum_yy"] / args.draws - np.outer(mean_y, mean_y)
        row: dict[str, object] = {
            "scenario_index": scenario["scenario_index"],
            "scenario_id": scenario["scenario_id"],
            "structure_id": scenario["structure_id"],
            "n": scenario["n"],
            "study": scenario["study"],
            "limit_draws": args.draws,
            "coverage_estimand": "local_h_chi_square_ellipsoid",
            "limit_coverage_h_95": accumulator["coverage95"] / args.draws,
        }
        for alpha in ALPHAS:
            tag = f"{int(round(100 * alpha)):02d}"
            probability = accumulator["reject"][alpha] / args.draws
            row[f"limit_reject_{tag}"] = probability
            row[f"limit_reject_{tag}_mcse"] = math.sqrt(
                probability * (1.0 - probability) / args.draws
            )
        for j in range(d):
            row[f"limit_projection_active_{j + 1}"] = (
                accumulator["active"][j] / args.draws
            )
            row[f"limit_detect95_{j + 1}"] = accumulator["detect95"][j] / args.draws
            row[f"limit_mean_y{j + 1}"] = mean_y[j]
            row[f"limit_bias_y{j + 1}"] = mean_y[j] - h[j]
            row[f"limit_var_y{j + 1}"] = covariance_y[j, j]
        output_rows.append(row)
    write_rows(pathlib.Path(args.output), output_rows)
    print(
        f"wrote {len(output_rows)} scenario-matched limit rows "
        f"({len(unique)} unique parameter points) to {args.output}"
    )


if __name__ == "__main__":
    main()

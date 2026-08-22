#!/usr/bin/env python3
"""Rebalance full-node worker slots using measured pilot timings."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

from run_worker import code_sha256, output_is_current, sha256_file


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def output_path(run_dir: pathlib.Path, row: dict[str, str]) -> pathlib.Path:
    return run_dir / row["base_id"] / (
        f"rep_{int(row['rep_start']):06d}_{int(row['rep_end']):06d}.npz"
    )


def validate_manifest_row(
    row: dict[str, str],
    scenarios_by_base: dict[str, list[dict[str, str]]],
    scenario_sha: str,
) -> None:
    if row["base_id"] not in scenarios_by_base:
        raise RuntimeError(f"unknown base_id in manifest: {row['base_id']}")
    reference = scenarios_by_base[row["base_id"]][0]
    for field in ("base_index", "structure_id", "n", "d"):
        if row[field] != reference[field]:
            raise RuntimeError(
                f"manifest identity mismatch for {row['base_id']}: {field}"
            )
    if row.get("scenario_sha256") != scenario_sha:
        raise RuntimeError(f"stale manifest scenario hash for {row['base_id']}")


def write_csv(path: pathlib.Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-manifest", required=True)
    parser.add_argument("--pilot-run-dir", required=True)
    parser.add_argument("--full-manifest", required=True)
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--correlations", required=True)
    parser.add_argument("--existing-run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pending-output", required=True)
    parser.add_argument("--workers", type=int, default=128)
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")

    scenario_path = pathlib.Path(args.scenarios)
    correlation_path = pathlib.Path(args.correlations)
    scenario_sha = sha256_file(scenario_path)
    correlation_sha = sha256_file(correlation_path)
    code_sha = code_sha256()
    scenarios = read_csv(scenario_path)
    scenarios_by_base: dict[str, list[dict[str, str]]] = {}
    for scenario in scenarios:
        scenarios_by_base.setdefault(scenario["base_id"], []).append(scenario)

    pilot_rows = read_csv(pathlib.Path(args.pilot_manifest))
    run_dir = pathlib.Path(args.pilot_run_dir)
    multipliers: dict[str, float] = {}
    for row in pilot_rows:
        validate_manifest_row(row, scenarios_by_base, scenario_sha)
        path = output_path(run_dir, row)
        if not output_is_current(
            path,
            scenario_sha=scenario_sha,
            correlation_sha=correlation_sha,
            code_sha=code_sha,
            master_seed=20260808,
            row=row,
            base_scenarios=scenarios_by_base[row["base_id"]],
        ):
            raise RuntimeError(f"pilot output missing, stale, or invalid: {path}")
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
            if int(metadata.get("failed_rows", -1)) != 0:
                raise RuntimeError(f"pilot output contains failed rows: {path}")
            elapsed = float(metadata["elapsed_seconds"])
        heuristic = float(row["estimated_cost"])
        if elapsed <= 0.0 or heuristic <= 0.0:
            raise RuntimeError(f"invalid pilot timing or cost: {path}")
        multipliers[row["base_id"]] = elapsed / heuristic

    full_rows = read_csv(pathlib.Path(args.full_manifest))
    missing_bases = sorted({row["base_id"] for row in full_rows} - set(multipliers))
    if missing_bases:
        raise RuntimeError(f"pilot has no timing for bases: {missing_bases}")
    for row in full_rows:
        validate_manifest_row(row, scenarios_by_base, scenario_sha)
        calibrated = float(row["estimated_cost"]) * multipliers[row["base_id"]]
        row["heuristic_cost"] = row["estimated_cost"]
        existing_path = output_path(pathlib.Path(args.existing_run_dir), row)
        already_complete = output_is_current(
            existing_path,
            scenario_sha=scenario_sha,
            correlation_sha=correlation_sha,
            code_sha=code_sha,
            master_seed=20260808,
            row=row,
            base_scenarios=scenarios_by_base[row["base_id"]],
        )
        row["already_complete"] = int(already_complete)
        row["calibrated_cost"] = f"{calibrated:.12g}"
        row["estimated_cost"] = f"{0.0 if already_complete else calibrated:.12g}"
        row["pilot_cost_multiplier"] = f"{multipliers[row['base_id']]:.12g}"
        row["worker_slot"] = -1

    loads = [0.0] * args.workers
    pending_rows = [row for row in full_rows if not int(row["already_complete"])]
    for row in sorted(
        pending_rows, key=lambda item: float(item["estimated_cost"]), reverse=True
    ):
        slot = min(range(args.workers), key=loads.__getitem__)
        row["worker_slot"] = slot
        loads[slot] += float(row["estimated_cost"])
    active_workers = min(args.workers, len(pending_rows))
    used_slots = {int(row["worker_slot"]) for row in pending_rows}
    if used_slots != set(range(active_workers)):
        raise RuntimeError("pending chunks were not assigned to the expected worker slots")

    pending_output_rows: list[dict[str, object]] = []
    for pending_index, row in enumerate(pending_rows):
        pending_row: dict[str, object] = dict(row)
        pending_row["original_chunk_index"] = row["chunk_index"]
        pending_row["chunk_index"] = pending_index
        pending_output_rows.append(pending_row)

    write_csv(pathlib.Path(args.output), full_rows)
    write_csv(pathlib.Path(args.pending_output), pending_output_rows)
    if active_workers:
        active_loads = loads[:active_workers]
        max_over_mean = max(active_loads) / (sum(active_loads) / active_workers)
    else:
        max_over_mean = 1.0
    print(
        f"calibrated_bases={len(multipliers)} chunks={len(full_rows)} "
        f"complete={len(full_rows) - len(pending_rows)} "
        f"pending={len(pending_rows)} active_workers={active_workers} "
        f"max_over_mean={max_over_mean:.6f} output={args.output} "
        f"pending_output={args.pending_output}"
    )


if __name__ == "__main__":
    main()

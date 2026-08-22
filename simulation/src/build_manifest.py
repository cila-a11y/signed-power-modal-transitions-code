#!/usr/bin/env python3
"""Build deterministic chunk manifests with LPT worker-slot balancing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import pathlib


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=("pilot", "stage1", "full"), required=True)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument(
        "--tail-chunk-size",
        type=int,
        default=None,
        help="For a full manifest, use this chunk size after --prefix-reps.",
    )
    parser.add_argument(
        "--prefix-reps",
        type=int,
        default=2000,
        help="Replicate boundary retained at --chunk-size before switching to the tail size.",
    )
    parser.add_argument("--workers", type=int, default=128)
    args = parser.parse_args()
    if (
        args.chunk_size <= 0
        or args.workers <= 0
        or args.prefix_reps < 0
        or (args.tail_chunk_size is not None and args.tail_chunk_size <= 0)
    ):
        raise ValueError("chunk sizes/workers must be positive and prefix-reps nonnegative")
    if args.tail_chunk_size is not None and args.stage != "full":
        raise ValueError("tail-chunk-size is only valid for a full manifest")

    scenario_path = pathlib.Path(args.scenarios)
    with scenario_path.open(newline="", encoding="utf-8") as stream:
        scenarios = list(csv.DictReader(stream))
    by_base: dict[str, list[dict[str, str]]] = {}
    for scenario in scenarios:
        by_base.setdefault(scenario["base_id"], []).append(scenario)

    stage_cap = {"pilot": 200, "stage1": 2000, "full": math.inf}[args.stage]
    chunks: list[dict[str, object]] = []
    for base_id, base_scenarios in sorted(
        by_base.items(), key=lambda item: int(item[1][0]["base_index"])
    ):
        max_reps = min(max(int(row["reps"]) for row in base_scenarios), stage_cap)
        n = int(base_scenarios[0]["n"])
        d = int(base_scenarios[0]["d"])
        start = 1
        while start <= max_reps:
            chunk_size = args.chunk_size
            if args.tail_chunk_size is not None and start > args.prefix_reps:
                chunk_size = args.tail_chunk_size
            end = min(start + chunk_size - 1, max_reps)
            if args.tail_chunk_size is not None and start <= args.prefix_reps:
                end = min(end, args.prefix_reps)
            active = [row for row in base_scenarios if int(row["reps"]) >= start]
            geometry = [row for row in active if int(row["geometry_reps"]) >= start]
            reps = end - start + 1
            # One latent Gaussian sample is shared; every active scenario adds
            # a transform, a null fit, and a score evaluation. Geometry does
            # not scale with n but performs up to 2^d convex sign solves.
            cost = reps * (
                n * d * (1.0 + 0.55 * len(active))
                + 350.0 * (2**d) * len(geometry)
            )
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "base_index": int(base_scenarios[0]["base_index"]),
                    "base_id": base_id,
                    "structure_id": base_scenarios[0]["structure_id"],
                    "n": n,
                    "d": d,
                    "rep_start": start,
                    "rep_end": end,
                    "estimated_cost": f"{cost:.6f}",
                }
            )
            start = end + 1

    # Largest-processing-time-first assignment gives deterministic, balanced
    # slots for the full-node launcher. Array execution ignores worker_slot.
    slot_loads = [0.0] * args.workers
    for chunk in sorted(chunks, key=lambda row: float(row["estimated_cost"]), reverse=True):
        slot = min(range(args.workers), key=slot_loads.__getitem__)
        chunk["worker_slot"] = slot
        slot_loads[slot] += float(chunk["estimated_cost"])

    scenario_hash = file_sha256(scenario_path)
    for chunk in chunks:
        chunk["stage"] = args.stage
        chunk["scenario_sha256"] = scenario_hash

    fields = (
        "chunk_index",
        "base_index",
        "base_id",
        "structure_id",
        "n",
        "d",
        "rep_start",
        "rep_end",
        "estimated_cost",
        "worker_slot",
        "stage",
        "scenario_sha256",
    )
    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(chunks)
    imbalance = max(slot_loads) / (sum(slot_loads) / args.workers) if sum(slot_loads) else 1.0
    print(
        f"wrote {len(chunks)} {args.stage} chunks; "
        f"workers={args.workers}; LPT max/mean={imbalance:.4f}; output={output}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create the frozen main scenario matrix for the score simulation."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np


HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from score_core import efficient_information, normalized_local_direction  # noqa: E402


LEVEL_N = (100, 250, 500, 1000, 2000)
LOCAL_N = (250, 1000, 4000)
RADII = (1.0, 2.0, 3.0)

DIRECTIONS = {
    "G1": (("sparse", (1.0,)),),
    "G2": (("sparse", (1.0, 0.0)), ("dense", (1.0, 1.0))),
    "G3": (("sparse", (1.0, 0.0)), ("dense", (1.0, 1.0))),
    "G4": (("sparse", (1.0, 0.0, 0.0)), ("dense", (1.0, 1.0, 1.0))),
    "G5": (
        ("sparse", (1.0, 0.0, 0.0)),
        ("partial", (1.0, 1.0, 0.0)),
        ("dense", (1.0, 1.0, 1.0)),
    ),
}

FIELDNAMES = (
    "scenario_index",
    "scenario_id",
    "base_index",
    "base_id",
    "structure_id",
    "d",
    "n",
    "study",
    "direction",
    "radius",
    "h1",
    "h2",
    "h3",
    "reps",
    "geometry_reps",
    "pair_id",
    "pair_role",
    "description",
)


def padded(values: np.ndarray, length: int = 3) -> list[float]:
    answer = list(map(float, values))
    return answer + [0.0] * (length - len(answer))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correlations", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    correlations = {
        key: np.asarray(value, dtype=float)
        for key, value in json.loads(pathlib.Path(args.correlations).read_text()).items()
    }
    base_keys = sorted(
        {(structure, n) for structure in correlations for n in LEVEL_N + LOCAL_N}
    )
    base_index = {key: position + 1 for position, key in enumerate(base_keys)}
    rows: list[dict[str, object]] = []

    def add(
        structure: str,
        n: int,
        study: str,
        tag: str,
        h: np.ndarray,
        reps: int,
        *,
        direction: str = "",
        radius: float | str = "",
        geometry_reps: int = 0,
        pair_id: str = "",
        pair_role: str = "",
        description: str = "",
    ) -> None:
        d = correlations[structure].shape[0]
        base_id = f"{structure}_n{n}"
        values = padded(h)
        rows.append(
            {
                "scenario_index": len(rows) + 1,
                "scenario_id": f"{base_id}_{tag}",
                "base_index": base_index[(structure, n)],
                "base_id": base_id,
                "structure_id": structure,
                "d": d,
                "n": n,
                "study": study,
                "direction": direction,
                "radius": radius,
                "h1": f"{values[0]:.15g}",
                "h2": f"{values[1]:.15g}",
                "h3": f"{values[2]:.15g}",
                "reps": reps,
                "geometry_reps": geometry_reps,
                "pair_id": pair_id,
                "pair_role": pair_role,
                "description": description,
            }
        )

    # Level and vertex coverage.
    for structure, R in correlations.items():
        for n in LEVEL_N:
            add(
                structure,
                n,
                "level",
                "null",
                np.zeros(R.shape[0]),
                30000,
                description="Global Gaussian null; levels 0.01, 0.05, 0.10",
            )

    # Local power at equal information radius.
    for structure, directions in DIRECTIONS.items():
        info = efficient_information(correlations[structure])
        for n in LOCAL_N:
            for direction_name, direction_values in directions:
                direction = np.asarray(direction_values, dtype=float)
                for radius in RADII:
                    h = normalized_local_direction(direction, radius, info)
                    add(
                        structure,
                        n,
                        "local_power",
                        f"{direction_name}_r{int(radius)}",
                        h,
                        10000,
                        direction=direction_name,
                        radius=radius,
                        description="Local delta=h/sqrt(n), normalized by h'Ih=r^2",
                    )

    # Paired bivariate face, vanishing-interior, and stable-interior paths.
    for structure in ("G2", "G3"):
        for n in LOCAL_N:
            pair = f"{structure}_n{n}_facepair"
            add(
                structure,
                n,
                "face",
                "F0",
                np.asarray([1.0, 0.0]),
                10000,
                geometry_reps=5000,
                pair_id=pair,
                pair_role="F0",
                description="Exact partial face",
            )
            add(
                structure,
                n,
                "face",
                "FV",
                np.asarray([1.0, n ** (-0.25)]),
                10000,
                geometry_reps=5000,
                pair_id=pair,
                pair_role="FV",
                description="Interior path statistically merging with the face",
            )
            add(
                structure,
                n,
                "face",
                "FI",
                np.asarray([1.0, 1.0]),
                10000,
                geometry_reps=5000,
                pair_id=pair,
                pair_role="FI",
                description="Stable interior comparator",
            )

    # Three-dimensional face and two different approach rates.
    for n in LOCAL_N:
        pair = f"G5_n{n}_pathpair"
        add(
            "G5",
            n,
            "face",
            "F0_3d",
            np.asarray([1.0, 0.0, 0.0]),
            10000,
            geometry_reps=5000,
            pair_id=pair,
            pair_role="F0",
            description="Exact 3D partial face with two modes and eight envelope points",
        )
        add(
            "G5",
            n,
            "face_sensitivity",
            "PATH_14_12",
            np.asarray([1.0, n ** (-0.25), n ** (-0.5)]),
            5000,
            geometry_reps=5000,
            pair_id=pair,
            pair_role="PATH_14_12",
            description="Interior approach with rates n^-1/4 and n^-1/2",
        )
        add(
            "G5",
            n,
            "face_sensitivity",
            "PATH_12_14",
            np.asarray([1.0, n ** (-0.5), n ** (-0.25)]),
            5000,
            geometry_reps=5000,
            pair_id=pair,
            pair_role="PATH_12_14",
            description="Interior approach with the two rates exchanged",
        )

    signatures: set[tuple[object, ...]] = set()
    for row in rows:
        signature = (
            row["structure_id"], row["n"], row["h1"], row["h2"], row["h3"]
        )
        if signature in signatures:
            raise RuntimeError(f"duplicate scenario detected: {signature}")
        signatures.add(signature)

    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} scenarios across {len(base_index)} base cells to {output}")


if __name__ == "__main__":
    main()


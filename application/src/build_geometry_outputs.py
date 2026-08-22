#!/usr/bin/env python3
"""Construct exact certificates and deterministic drawing points for AIS geometry."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze_ais import VARIABLES, load_ais  # noqa: E402
from confidence_geometry import (  # noqa: E402
    batch_branch_map,
    in_confidence_set,
    in_outer_envelope,
    q_map,
    representative_face_points,
    sobol_confidence_sample,
)
from modal_geometry import face_modes  # noqa: E402


DRAWING_H_POINTS = 4096
REPRESENTATIVE_MASKS = (1, 3, 5, 7)


def write_csv(path: pathlib.Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=pathlib.Path, required=True)
    parser.add_argument("--primary", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--drawing-points", type=int, default=DRAWING_H_POINTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    _, x = load_ais(args.data)
    with args.primary.open(encoding="utf-8") as stream:
        primary = json.load(stream)
    if primary.get("status") != "passed":
        raise RuntimeError("the AIS primary gate has not passed")

    y = np.asarray(primary["score_inference"]["y"], dtype=float)
    information = np.asarray(primary["score_inference"]["information"], dtype=float)
    K = np.asarray(primary["restricted_fit"]["precision"], dtype=float)
    mu = np.asarray(primary["restricted_fit"]["mu"], dtype=float)
    scale = np.asarray(primary["restricted_fit"]["scale_mle"], dtype=float)
    cutoff = float(primary["confidence_parameter_set"]["chi_square_cutoff"])
    n = int(primary["data"]["n"])
    observed_scale = n ** (-0.25) * scale

    h_values = sobol_confidence_sample(
        y, information, cutoff, int(args.drawing_points)
    )
    representatives = representative_face_points(
        y, information, cutoff, masks=REPRESENTATIVE_MASKS
    )
    if not all(item.available for item in representatives.values()):
        unavailable = [mask for mask, item in representatives.items() if not item.available]
        raise RuntimeError(f"required AIS face representatives are unavailable: {unavailable}")

    parameter_rows: list[dict[str, Any]] = []
    for index, h in enumerate(h_values, start=1):
        d2 = float((h - y) @ information @ (h - y))
        parameter_rows.append(
            {
                "sample_id": index,
                "sample_type": "sobol_drawing_point",
                "active_mask": sum((1 << j) for j, value in enumerate(h) if value > 1e-12),
                "h_lbm": f"{h[0]:.16g}",
                "h_ht": f"{h[1]:.16g}",
                "h_wt": f"{h[2]:.16g}",
                "d2": f"{d2:.16g}",
            }
        )
    write_csv(args.output / "parameter_region_drawing_points.csv", list(parameter_rows[0]), parameter_rows)

    branch_points, signs = batch_branch_map(K, h_values)
    flat_points = branch_points.reshape(-1, 3)
    mapped_h = q_map(flat_points, K)
    expected_h = np.repeat(h_values, len(signs), axis=0)
    complementarity_residual = float(np.max(np.abs(mapped_h - expected_h)))
    exact_membership = np.asarray(
        in_outer_envelope(flat_points, K, y, information, cutoff), dtype=bool
    )
    if not np.all(exact_membership):
        raise RuntimeError("a branch drawing point failed exact outer-envelope membership")

    outer_rows: list[dict[str, Any]] = []
    row_index = 0
    for sample_index in range(len(h_values)):
        for branch_index, sign in enumerate(signs):
            local = branch_points[sample_index, branch_index]
            observed = mu + observed_scale * local
            outer_rows.append(
                {
                    "sample_id": sample_index + 1,
                    "branch": branch_index + 1,
                    "sign_lbm": int(sign[0]),
                    "sign_ht": int(sign[1]),
                    "sign_wt": int(sign[2]),
                    "local_lbm": f"{local[0]:.16g}",
                    "local_ht": f"{local[1]:.16g}",
                    "local_wt": f"{local[2]:.16g}",
                    "observed_lbm_kg": f"{observed[0]:.16g}",
                    "observed_height_cm": f"{observed[1]:.16g}",
                    "observed_weight_kg": f"{observed[2]:.16g}",
                }
            )
            row_index += 1
    write_csv(args.output / "outer_envelope_drawing_points.csv", list(outer_rows[0]), outer_rows)

    representative_rows: list[dict[str, Any]] = []
    representative_summary: dict[str, Any] = {}
    for mask, item in representatives.items():
        modes = face_modes(K, item.h)
        representative_summary[str(mask)] = {
            "h": item.h.tolist(),
            "distance_squared": item.distance_squared,
            "active_mask": item.active_mask,
            "mode_count": int(len(modes)),
        }
        for mode_index, local in enumerate(modes, start=1):
            observed = mu + observed_scale * local
            representative_rows.append(
                {
                    "requested_mask": mask,
                    "active_variables": "+".join(
                        VARIABLES[j] for j in range(3) if mask & (1 << j)
                    ),
                    "mode_count": len(modes),
                    "mode": mode_index,
                    "h_lbm": f"{item.h[0]:.16g}",
                    "h_ht": f"{item.h[1]:.16g}",
                    "h_wt": f"{item.h[2]:.16g}",
                    "local_lbm": f"{local[0]:.16g}",
                    "local_ht": f"{local[1]:.16g}",
                    "local_wt": f"{local[2]:.16g}",
                    "observed_lbm_kg": f"{observed[0]:.16g}",
                    "observed_height_cm": f"{observed[1]:.16g}",
                    "observed_weight_kg": f"{observed[2]:.16g}",
                }
            )
    write_csv(
        args.output / "confidence_collection_representatives.csv",
        list(representative_rows[0]),
        representative_rows,
    )

    h_membership = np.asarray(
        in_confidence_set(h_values, y, information, cutoff), dtype=bool
    )
    audit = {
        "status": "passed",
        "dimension": 3,
        "drawing_points_define_inference": False,
        "continuous_parameter_set_definition": (
            "h >= 0 and (y-h)' information (y-h) <= chi-square cutoff"
        ),
        "continuous_outer_set_definition": (
            "q(v)=diag(v) K v; q(v) >= 0 and "
            "(y-q(v))' information (y-q(v)) <= chi-square cutoff"
        ),
        "parameter_drawing_points": int(len(h_values)),
        "outer_drawing_points": int(len(flat_points)),
        "all_parameter_points_in_exact_set": bool(np.all(h_membership)),
        "all_outer_points_in_exact_set": bool(np.all(exact_membership)),
        "max_complementarity_residual": complementarity_residual,
        "representatives": representative_summary,
        "data_rows_rechecked": int(x.shape[0]),
    }
    with (args.output / "geometry_audit.json").open("w", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if complementarity_residual >= 1e-8:
        raise RuntimeError("outer-envelope branch residual exceeded 1e-8")
    print(
        "AIS GEOMETRY GATE: PASSED "
        f"h_points={len(h_values)} outer_points={len(flat_points)} "
        f"max_residual={complementarity_residual:.3e}"
    )


if __name__ == "__main__":
    main()

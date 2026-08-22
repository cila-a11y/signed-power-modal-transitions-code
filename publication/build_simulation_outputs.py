#!/usr/bin/env python3
"""Build reported simulation tables, plot data, and a workbook JSON payload
from the included compact production summaries."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "simulation" / "results"
OUT = ROOT / "reproduced" / "publication"
TABLE_OUT = OUT / "tables"


def fmt(x: float, digits: int = 3) -> str:
    return f"{float(x):.{digits}f}"


def tex_escape(text: object) -> str:
    value = str(text)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ):
        value = value.replace(old, new)
    return value


def json_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    clean = frame.astype(object).where(pd.notna(frame), None)
    records = clean.to_dict(orient="records")
    for record in records:
        for key, value in list(record.items()):
            if isinstance(value, np.generic):
                record[key] = value.item()
    return records


def load_and_validate() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    digest = None

    scenarios = pd.read_csv(RESULTS / "full" / "scenario_summary.csv")
    limits = pd.read_csv(RESULTS / "limit" / "gaussian_shift_benchmarks.csv")
    paired = pd.read_csv(RESULTS / "full" / "paired_face_summary.csv")
    audit = json.loads((RESULTS / "full" / "audit.json").read_text(encoding="utf-8"))

    assertions = {
        "audit_status_passed": audit["status"] == "passed",
        "all_chunks_loaded": audit["loaded_chunks"] == audit["manifest_chunks"] == 1540,
        "no_missing_or_retry_chunks": audit["missing_or_retry_chunks"] == 0,
        "no_corrupt_chunks": audit["corrupt_chunks"] == [],
        "no_duplicate_keys": audit["duplicate_scenario_rep_keys"] == 0,
        "no_failed_rows": audit["failed_rows"] == 0,
        "no_log_safeguards": audit["log_safeguards"] == 0,
        "one_code_hash": len(audit["code_hashes"]) == 1,
        "complementarity_residual_below_1e8": audit["max_complementarity_residual"] < 1e-8,
        "scenario_count_142": len(scenarios) == scenarios["scenario_id"].nunique() == 142,
        "limit_count_142": len(limits) == limits["scenario_id"].nunique() == 142,
        "paired_count_18": len(paired) == 18,
        "all_rows_successful": bool((scenarios["rows"] == scenarios["good_rows"]).all()),
        "no_scenario_failures": bool((scenarios["failed_rows"] == 0).all()),
    }
    failed = [name for name, passed in assertions.items() if not passed]
    if failed:
        raise RuntimeError(f"validation failed: {failed}")

    total_evaluations = int(scenarios["good_rows"].sum())
    if total_evaluations != 1_890_000:
        raise RuntimeError(f"unexpected evaluation count: {total_evaluations}")

    merged = scenarios.merge(
        limits,
        on=["scenario_index", "scenario_id", "structure_id", "n", "study"],
        validate="one_to_one",
        suffixes=("", "_limit"),
    )
    return scenarios, merged, paired, {
        "archive_sha256": digest,
        "total_evaluations": total_evaluations,
        "checks": assertions,
        "audit": audit,
    }


def write_null_table(merged: pd.DataFrame) -> None:
    null = merged.loc[merged["study"].eq("level")].copy()
    rows: list[str] = []
    for sid in ["G1", "G2", "G3", "G4", "G5"]:
        q = null.loc[null["structure_id"].eq(sid)].set_index("n")
        cells = [f"{fmt(q.loc[n, 'reject_score_05'])}/{fmt(q.loc[n, 'coverage_h_95'])}" for n in [100, 250, 500, 1000, 2000]]
        rows.append(f"{sid} & " + " & ".join(cells) + r" \\")
    text = "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\caption{Null rejection and local-parameter coverage. Each entry is the rejection probability of the feasible score test at the five percent level followed by the coverage probability of the nominal ninety-five percent local-parameter ellipsoid. Every entry is based on 30,000 replications; the largest Monte Carlo standard error in the table is 0.0013.}",
            r"\label{tab:null-size-coverage}",
            r"\small",
            r"\begin{tabular}{@{}lccccc@{}}",
            r"\toprule",
            r"Structure & $n=100$ & $n=250$ & $n=500$ & $n=1000$ & $n=2000$ \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    (TABLE_OUT / "table_null_size_coverage.tex").write_text(text, encoding="utf-8", newline="\n")


def write_power_table(merged: pd.DataFrame) -> None:
    power = merged.loc[(merged["study"].eq("local_power")) & (merged["n"].eq(1000))].copy()
    labels = {"sparse": "Sparse", "partial": "Partial", "dense": "Dense"}
    order = [(sid, direction) for sid in ["G1", "G2", "G3", "G4", "G5"] for direction in ["sparse", "partial", "dense"]]
    rows: list[str] = []
    for sid, direction in order:
        q = power.loc[(power["structure_id"].eq(sid)) & (power["direction"].eq(direction))]
        if q.empty:
            continue
        q = q.set_index("radius")
        cells = [f"{fmt(q.loc[r, 'reject_score_05'])} ({fmt(q.loc[r, 'limit_reject_05'])})" for r in [1.0, 2.0, 3.0]]
        rows.append(f"{sid} & {labels[direction]} & " + " & ".join(cells) + r" \\")
    text = "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\caption{Local rejection probabilities at the five percent level for $n=1000$. Gaussian-shift benchmarks based on one million draws are shown in parentheses. Each finite-sample estimate is based on 10,000 replications.}",
            r"\label{tab:local-power}",
            r"\small",
            r"\begin{tabular}{@{}llccc@{}}",
            r"\toprule",
            r"Structure & Direction & Radius 1 & Radius 2 & Radius 3 \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    (TABLE_OUT / "table_local_power.tex").write_text(text, encoding="utf-8", newline="\n")


def write_geometry_table(paired: pd.DataFrame) -> None:
    wanted = paired.loc[
        ((paired["structure_id"].eq("G2")) & paired["comparator_role"].eq("FV"))
        | ((paired["structure_id"].eq("G3")) & paired["comparator_role"].eq("FV"))
        | ((paired["structure_id"].eq("G5")) & paired["comparator_role"].str.startswith("PATH_"))
    ].copy()
    labels = {
        ("G2", "FV"): "G2, vanishing path",
        ("G3", "FV"): "G3, vanishing path",
        ("G5", "PATH_14_12"): "G5 A",
        ("G5", "PATH_12_14"): "G5 B",
    }
    wanted["display"] = [labels[(sid, role)] for sid, role in zip(wanted["structure_id"], wanted["comparator_role"])]
    wanted = wanted.sort_values(["display", "n"])
    rows: list[str] = []
    previous = None
    for _, row in wanted.iterrows():
        display = row["display"] if row["display"] != previous else ""
        previous = row["display"]
        risk = row["gaussian_two_point_average_testing_error"]
        rows.append(
            f"{display} & {int(row['n'])} & {fmt(row['target_modes_hausdorff'])} & "
            f"{fmt(row['target_envelopes_hausdorff'])} & {fmt(row['gaussian_shift_total_variation'])} & {fmt(risk)} " + r"\\"
        )
    text = "\n".join(
        [
            r"\begin{table}[H]",
            r"\centering",
            r"\caption{Paired face-to-path comparisons in local standardized coordinates.",
            r"The two Hausdorff columns compare the population target on the exact face with",
            r"the target along the stated path.  For G5, A uses second- and third-coordinate",
            r"rates $n^{-1/4}$ and $n^{-1/2}$, while B reverses them.  The last two columns",
            r"give total variation in the Gaussian shift experiment and its optimal average",
            r"testing error.}",
            r"\label{tab:face-path}",
            r"\footnotesize",
            r"\begin{tabular}{@{}llcccc@{}}",
            r"\toprule",
            r"Comparison & $n$ & Modal distance & Envelope distance & Total variation & Testing error \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    (TABLE_OUT / "table_face_path.tex").write_text(text, encoding="utf-8", newline="\n")


def write_summary_files(scenarios: pd.DataFrame, merged: pd.DataFrame, paired: pd.DataFrame, integrity: dict[str, object]) -> None:
    null = merged.loc[merged["study"].eq("level")].copy()
    power = merged.loc[merged["study"].eq("local_power")].copy()
    faces = merged.loc[merged["study"].isin(["face", "face_sensitivity"])].copy()

    power["finite_minus_limit_05"] = power["reject_score_05"] - power["limit_reject_05"]
    power["abs_finite_minus_limit_05"] = power["finite_minus_limit_05"].abs()
    null["size_error_05"] = null["reject_score_05"] - 0.05
    null["coverage_error_95"] = null["coverage_h_95"] - 0.95

    metrics = {
        "null_size_05_min": float(null["reject_score_05"].min()),
        "null_size_05_max": float(null["reject_score_05"].max()),
        "null_coverage_95_min": float(null["coverage_h_95"].min()),
        "null_coverage_95_max": float(null["coverage_h_95"].max()),
        "chi_d_size_05_min": float(null["reject_chi_d_05"].min()),
        "chi_d_size_05_max": float(null["reject_chi_d_05"].max()),
        "power_gap_mae_by_n": {
            str(int(n)): float(group["abs_finite_minus_limit_05"].mean())
            for n, group in power.groupby("n")
        },
        "power_gap_max_by_n": {
            str(int(n)): float(group["abs_finite_minus_limit_05"].max())
            for n, group in power.groupby("n")
        },
        "power_coverage_95_min": float(power["coverage_h_95"].min()),
        "power_coverage_95_max": float(power["coverage_h_95"].max()),
        "face_coverage_95_min": float(faces["coverage_h_95"].min()),
        "face_coverage_95_max": float(faces["coverage_h_95"].max()),
    }
    report = {"integrity": integrity, "metrics": metrics}
    (OUT / "validated_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8", newline="\n"
    )

    selected_null = null[[
        "scenario_id", "structure_id", "d", "n", "good_rows",
        "reject_score_01", "reject_score_01_mcse", "reject_score_05", "reject_score_05_mcse",
        "reject_score_10", "reject_score_10_mcse", "reject_oracle_05", "reject_chi_d_05",
        "reject_binomial_05", "coverage_h_90", "coverage_h_95", "coverage_h_oracle_95",
        "limit_reject_05", "limit_coverage_h_95", "size_error_05", "coverage_error_95",
    ]]
    selected_power = power[[
        "scenario_id", "structure_id", "d", "n", "direction", "radius", "h1", "h2", "h3",
        "good_rows", "reject_score_05", "reject_score_05_mcse", "reject_score_05_wilson_low",
        "reject_score_05_wilson_high", "reject_oracle_05", "limit_reject_05", "limit_reject_05_mcse",
        "finite_minus_limit_05", "abs_finite_minus_limit_05", "coverage_h_95", "coverage_h_95_mcse",
        "limit_coverage_h_95",
    ]]
    selected_faces = faces[[
        "scenario_id", "study", "structure_id", "n", "pair_role", "h1", "h2", "h3", "good_rows",
        "reject_score_05", "reject_score_05_mcse", "limit_reject_05", "coverage_h_95",
        "limit_coverage_h_95", "projection_active_1", "projection_active_2", "projection_active_3",
        "geometry_rows", "geometry_mean_hausdorff_modes", "geometry_q90_hausdorff_modes",
        "geometry_mean_hausdorff_envelopes", "geometry_mean_estimated_gap",
        "geometry_mean_ghost_count_hat", "geometry_mean_mode_count_hat",
        "geometry_mean_envelope_count_hat", "geometry_mean_lecam_large_error",
    ]]

    selected_null.to_csv(OUT / "null_results.csv", index=False, lineterminator="\n")
    selected_power.to_csv(OUT / "local_power_results.csv", index=False, lineterminator="\n")
    selected_faces.to_csv(OUT / "face_results.csv", index=False, lineterminator="\n")
    paired.to_csv(OUT / "paired_face_results.csv", index=False, lineterminator="\n")

    workbook_payload = {
        "metadata": {
            "title": "Signed-power modal transitions: validated simulation results",
            "created_from": "included compact production summaries",
            "archive_sha256": integrity["archive_sha256"],
            "master_seed": integrity["audit"]["master_seeds"][0],
            "scenario_count": len(scenarios),
            "successful_evaluations": integrity["total_evaluations"],
            "coverage_note": "coverage_h_90/95 is coverage of the local-h chi-square ellipsoid, which is the theoretical certificate for the confidence collection; it is not a numerical inclusion test of the collection or observed-coordinate outer envelope.",
            "geometry_note": "Geometry diagnostics concern plug-in modes and envelopes in local standardized coordinates, not the proposed confidence outer envelope and not observed-coordinate distances.",
            "detection_warning": "The raw detect90, detect95, false_detection, and detect_all fields are face-distance diagnostics only. They do not impose nonemptiness of the ellipsoid-cone intersection and must not be interpreted as coordinate-selection performance.",
            "path_rate_note": "The n^(-1/4) and n^(-1/2) path rates apply to coordinates of the local parameter h=sqrt(n)*delta, not to delta itself.",
        },
        "key_metrics": metrics,
        "audit": integrity["audit"],
        "checks": integrity["checks"],
        "null": json_records(selected_null),
        "power": json_records(selected_power),
        "faces": json_records(selected_faces),
        "paired": json_records(paired),
        "all_scenarios": json_records(scenarios),
        "limits": json_records(pd.read_csv(RESULTS / "limit" / "gaussian_shift_benchmarks.csv")),
    }
    (OUT / "workbook_payload.json").write_text(
        json.dumps(workbook_payload), encoding="utf-8", newline="\n"
    )


def main() -> None:
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    scenarios, merged, paired, integrity = load_and_validate()
    write_null_table(merged)
    write_power_table(merged)
    write_geometry_table(paired)
    write_summary_files(scenarios, merged, paired, integrity)
    print(f"validated {len(scenarios)} scenarios and wrote reproduction outputs to {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Publication figures for the AIS signed-power modal application."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


COLORS = {"f": "#3B82F6", "m": "#E76F51"}
REPRESENTATIVE_STYLES = {
    1: ("o", "#B45309", "Lean body mass"),
    3: ("s", "#7C3AED", "Lean body mass + height"),
    5: ("^", "#059669", "Lean body mass + weight"),
    7: ("P", "#DC2626", "All three coordinates"),
}
VARIABLE_LABELS = ("Lean body mass (kg)", "Height (cm)", "Weight (kg)")
OBSERVED_COLUMNS = ("observed_lbm_kg", "observed_height_cm", "observed_weight_kg")
H_COLUMNS = ("h_lbm", "h_ht", "h_wt")
PAIRS = ((0, 1), (0, 2), (1, 2))


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_figure(fig: plt.Figure, output: pathlib.Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=pathlib.Path, required=True)
    parser.add_argument("--primary", type=pathlib.Path, required=True)
    parser.add_argument("--geometry", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    data_rows = read_csv(args.data)
    x = np.asarray(
        [[float(row["lbm"]), float(row["ht"]), float(row["wt"])] for row in data_rows]
    )
    sex = np.asarray([row["sex"] for row in data_rows])
    with args.primary.open(encoding="utf-8") as stream:
        primary = json.load(stream)
    modal_rows = read_csv(args.primary.parent / "plug_in_modal_points.csv")
    modal = np.asarray(
        [[float(row[column]) for column in OBSERVED_COLUMNS] for row in modal_rows]
    )
    modal_kind = np.asarray([row["kind"] for row in modal_rows])
    outer_rows = read_csv(args.geometry / "outer_envelope_drawing_points.csv")
    outer = np.asarray(
        [[float(row[column]) for column in OBSERVED_COLUMNS] for row in outer_rows]
    )

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 120,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), constrained_layout=True)
    for column, (left, right) in enumerate(PAIRS):
        ax = axes[0, column]
        for group in ("f", "m"):
            keep = sex == group
            ax.scatter(
                x[keep, left],
                x[keep, right],
                s=17,
                alpha=0.62,
                color=COLORS[group],
                edgecolors="none",
            )
        genuine = modal_kind == "genuine"
        ghost = modal_kind == "ghost"
        ax.scatter(
            modal[genuine, left],
            modal[genuine, right],
            marker="*",
            s=105,
            facecolor="#111827",
            edgecolor="white",
            linewidth=0.6,
            zorder=5,
        )
        ax.scatter(
            modal[ghost, left],
            modal[ghost, right],
            marker="D",
            s=34,
            facecolor="none",
            edgecolor="#B45309",
            linewidth=1.1,
            zorder=4,
        )
        ax.set_xlabel(VARIABLE_LABELS[left])
        ax.set_ylabel(VARIABLE_LABELS[right])
        ax.grid(alpha=0.18)
        ax.set_title("Data and plug-in modal geometry")

        ax = axes[1, column]
        ax.scatter(
            outer[:, left],
            outer[:, right],
            s=2.0,
            alpha=0.12,
            color="#2563EB",
            edgecolors="none",
            rasterized=True,
        )
        ax.scatter(
            modal[genuine, left],
            modal[genuine, right],
            marker="*",
            s=105,
            facecolor="#111827",
            edgecolor="white",
            linewidth=0.6,
            zorder=5,
        )
        ax.scatter(
            modal[ghost, left],
            modal[ghost, right],
            marker="D",
            s=34,
            facecolor="none",
            edgecolor="#B45309",
            linewidth=1.1,
            zorder=4,
        )
        ax.set_xlabel(VARIABLE_LABELS[left])
        ax.set_ylabel(VARIABLE_LABELS[right])
        ax.grid(alpha=0.18)
        ax.set_title("Drawing of the observed-coordinate outer envelope")
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["f"], label="Female", markersize=6),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["m"], label="Male", markersize=6),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#111827", label="Genuine plug-in mode", markersize=10),
        Line2D([0], [0], marker="D", color="#B45309", markerfacecolor="none", label="Plug-in ghost point", markersize=6),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#2563EB", alpha=0.35, label="Outer-envelope drawing point", markersize=5),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncol=5, frameon=False)
    save_figure(fig, args.output, "figure_ais_application")
    plt.close(fig)

    parameter_rows = read_csv(args.geometry / "parameter_region_drawing_points.csv")
    h_points = np.asarray([[float(row[column]) for column in H_COLUMNS] for row in parameter_rows])
    h_hat = np.asarray(primary["score_inference"]["h_hat"], dtype=float)
    representative_rows = read_csv(args.geometry / "confidence_collection_representatives.csv")
    representative_by_mask: dict[int, np.ndarray] = {}
    for row in representative_rows:
        mask = int(row["requested_mask"])
        representative_by_mask[mask] = np.asarray([float(row[column]) for column in H_COLUMNS])

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), constrained_layout=True)
    for column, (left, right) in enumerate(PAIRS):
        ax = axes[column]
        ax.scatter(
            h_points[:, left],
            h_points[:, right],
            s=3,
            alpha=0.18,
            color="#2563EB",
            edgecolors="none",
            rasterized=True,
        )
        ax.scatter(h_hat[left], h_hat[right], marker="*", s=120, color="#111827", zorder=5)
        for mask, point in representative_by_mask.items():
            marker, color, _ = REPRESENTATIVE_STYLES[mask]
            ax.scatter(
                point[left],
                point[right],
                s=38,
                marker=marker,
                facecolor="white",
                edgecolor=color,
                linewidth=1.0,
                zorder=4,
            )
        ax.set_xlabel(f"Local {VARIABLE_LABELS[left].split(' (')[0].lower()} coordinate")
        ax.set_ylabel(f"Local {VARIABLE_LABELS[right].split(' (')[0].lower()} coordinate")
        ax.grid(alpha=0.18)
        ax.set_title("Projection of the 95% parameter set")
    parameter_legend = [
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#111827",
            label="Constrained estimate",
            markersize=10,
        )
    ]
    parameter_legend.extend(
        Line2D(
            [0],
            [0],
            marker=marker,
            color=color,
            markerfacecolor="white",
            label=label,
            markersize=6,
        )
        for marker, color, label in REPRESENTATIVE_STYLES.values()
    )
    fig.legend(
        handles=parameter_legend,
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    save_figure(fig, args.output, "figure_ais_parameter_region")
    plt.close(fig)
    print(f"AIS FIGURES: PASSED output={args.output}")


if __name__ == "__main__":
    main()

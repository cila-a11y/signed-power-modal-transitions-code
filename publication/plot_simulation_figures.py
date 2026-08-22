#!/usr/bin/env python3
"""Create the two definitive publication figures from frozen summaries."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[1] / "reproduced" / "mplconfig"),
)

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "simulation" / "results"
PDF_OUT = ROOT / "reproduced" / "publication" / "figures"
PNG_OUT = ROOT / "reproduced" / "publication" / "figures"

COLORS = {
    "G2 FV": "#4C78A8",
    "G3 FV": "#E45756",
    "G5 A": "#54A24B",
    "G5 B": "#B279A2",
    "G2 FI": "#72B7B2",
    "G3 FI": "#F58518",
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.4,
            "legend.frameon": False,
            "figure.dpi": 180,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    PDF_OUT.mkdir(parents=True, exist_ok=True)
    PNG_OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(PNG_OUT / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def plot_power_approximation() -> None:
    scenarios = pd.read_csv(RESULTS / "full" / "scenario_summary.csv")
    limits = pd.read_csv(RESULTS / "limit" / "gaussian_shift_benchmarks.csv")
    merged = scenarios.merge(
        limits[["scenario_id", "limit_reject_05", "limit_reject_05_mcse"]],
        on="scenario_id",
        validate="one_to_one",
    )
    power = merged.loc[merged["study"].eq("local_power")].copy()
    marker = {"sparse": "o", "partial": "^", "dense": "s"}
    radius_color = {1.0: "#4C78A8", 2.0: "#F58518", 3.0: "#E45756"}

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.75), sharex=True, sharey=True)
    for ax, n in zip(axes, [250, 1000, 4000]):
        q = power.loc[power["n"].eq(n)].copy()
        for direction, group in q.groupby("direction"):
            for radius, points in group.groupby("radius"):
                ax.errorbar(
                    points["limit_reject_05"],
                    points["reject_score_05"],
                    yerr=1.96 * points["reject_score_05_mcse"],
                    fmt=marker[direction],
                    ms=4.0,
                    mew=0.6,
                    color=radius_color[float(radius)],
                    ecolor=radius_color[float(radius)],
                    elinewidth=0.45,
                    capsize=0,
                    alpha=0.82,
                )
        ax.plot([0.1, 0.94], [0.1, 0.94], color="#555555", lw=0.85, ls="--", zorder=0)
        mae = (q["reject_score_05"] - q["limit_reject_05"]).abs().mean()
        ax.set_title(rf"$n={n}$" + "\n" + rf"Mean absolute gap: {mae:.3f}", pad=4)
        ax.set_xlim(0.1, 0.94)
        ax.set_ylim(0.1, 0.94)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.grid(color="#D9D9D9", linewidth=0.45, alpha=0.7)
    fig.supxlabel("Gaussian-shift rejection probability", y=0.145)
    fig.supylabel("Finite-sample rejection probability", x=0.016)

    handles = [
        Line2D([0], [0], marker="o", color="none", markeredgecolor="#333333", label="Sparse", markersize=4),
        Line2D([0], [0], marker="^", color="none", markeredgecolor="#333333", label="Partial", markersize=4),
        Line2D([0], [0], marker="s", color="none", markeredgecolor="#333333", label="Dense", markersize=4),
    ]
    handles.extend(
        Line2D([0], [0], marker="o", color=color, lw=0, label=f"Radius {int(radius)}", markersize=4)
        for radius, color in radius_color.items()
    )
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.003), handletextpad=0.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.27, wspace=0.17)
    save(fig, "figure_local_power_limit")


def path_label(row: pd.Series) -> str:
    sid = row["structure_id"]
    role = row["comparator_role"]
    if sid in ("G2", "G3"):
        return f"{sid} {role}"
    if role == "PATH_14_12":
        return "G5 A"
    return "G5 B"


def plot_face_transitions() -> None:
    paired = pd.read_csv(RESULTS / "full" / "paired_face_summary.csv")
    paired["label"] = paired.apply(path_label, axis=1)
    vanishing = paired.loc[
        ((paired["structure_id"].isin(["G2", "G3"])) & paired["comparator_role"].eq("FV"))
        | (paired["structure_id"].eq("G5"))
    ].copy()

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.85))
    ax = axes[0]
    for label, group in vanishing.groupby("label", sort=False):
        group = group.sort_values("n")
        color = COLORS[label]
        ax.plot(group["n"], group["target_modes_hausdorff"], marker="o", ms=3.5, lw=1.1, color=color)
        ax.plot(group["n"], group["target_envelopes_hausdorff"], marker="o", mfc="white", ms=3.5, lw=1.0, ls="--", color=color)
    ax.axhline(np.sqrt(0.4), color=COLORS["G3 FV"], lw=0.65, ls=":")
    ax.axhline(0.647713461, color=COLORS["G5 A"], lw=0.65, ls=":")
    ax.set_title("A. Population distances", pad=5)
    ax.set_ylabel("Hausdorff distance")
    ax.set_ylim(0, 1.04)
    ax.text(0.03, 0.04, "solid: modes\ndashed: envelope", transform=ax.transAxes, fontsize=7.1, va="bottom")

    ax = axes[1]
    for label, group in vanishing.groupby("label", sort=False):
        group = group.sort_values("n")
        color = COLORS[label]
        ax.plot(group["n"], group["gaussian_shift_total_variation"], marker="o", ms=3.5, lw=1.1, color=color)
        ax.plot(group["n"], group["gaussian_two_point_average_testing_error"], marker="o", mfc="white", ms=3.5, lw=1.0, ls="--", color=color)
    ax.set_title("B. Indistinguishability", pad=5)
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 0.51)
    ax.text(0.03, 0.04, "solid: total variation\ndashed: testing error", transform=ax.transAxes, fontsize=7.1, va="bottom")

    ax = axes[2]
    comparisons = paired.loc[
        ((paired["structure_id"].isin(["G2", "G3"])) & paired["comparator_role"].isin(["FV", "FI"]))
        | (paired["structure_id"].eq("G5"))
    ].copy()
    for label, group in comparisons.groupby("label", sort=False):
        group = group.sort_values("n")
        color = COLORS[label]
        stable = label.endswith("FI")
        ax.plot(
            group["n"],
            group["paired_diff_reject05"],
            marker="o",
            mfc="white" if stable else color,
            ms=3.5,
            lw=1.05,
            ls=":" if stable else "-",
            color=color,
        )
    ax.axhline(0, color="#777777", lw=0.65)
    ax.set_title("C. Paired rejection", pad=5)
    ax.set_ylabel("Path minus face")
    ax.set_ylim(-0.01, 0.225)

    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([250, 1000, 4000], labels=["250", "1000", "4000"])
        ax.grid(color="#D9D9D9", linewidth=0.45, alpha=0.7)
    fig.supxlabel("Sample size", y=0.145)

    path_handles = [
        Line2D([0], [0], color=COLORS[label], marker="o", lw=1.1, label=label)
        for label in ["G2 FV", "G3 FV", "G5 A", "G5 B"]
    ]
    fig.legend(
        handles=path_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.005),
        handlelength=1.5,
        handletextpad=0.35,
        columnspacing=1.3,
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.28, wspace=0.30)
    save(fig, "figure_face_transitions")


def main() -> None:
    configure()
    plot_power_approximation()
    plot_face_transitions()
    print(f"wrote publication figures to {PDF_OUT} and PNG previews to {PNG_OUT}")


if __name__ == "__main__":
    main()

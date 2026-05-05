#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot RQ3 regime crossover from optimizer sweep CSV.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=["OSM-NY", "OSM-SG"])
    return parser.parse_args()


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 12.0,
            "axes.labelsize": 12.8,
            "axes.titlesize": 12.8,
            "xtick.labelsize": 10.6,
            "ytick.labelsize": 10.8,
            "legend.fontsize": 11.4,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


LINE_STYLES = {
    "Static-Loc": {"color": "#b64a4a", "marker": "o", "lw": 1.9, "ms": 4.0, "ls": "-"},
    "Static-Shape": {"color": "#c06a2b", "marker": "s", "lw": 1.9, "ms": 3.9, "ls": "-"},
    "AQO": {"color": "#2f6db0", "marker": "^", "lw": 2.2, "ms": 4.4, "ls": "-"},
    "Oracle": {"color": "#5a5a5a", "marker": "D", "lw": 1.7, "ms": 3.6, "ls": "--"},
}


def _format_bucket_label(label: str) -> str:
    inner = label.strip()[1:-1]
    low, high = [part.strip() for part in inner.split(",", maxsplit=1)]
    return f"[{low},\n{high}]"


def main() -> None:
    args = parse_args()
    _apply_style()
    df = pd.read_csv(args.input_csv)
    # Match the RQ1 figure's visual density more closely: a slightly taller canvas,
    # roomier legend spacing, and stacked bucket labels that do not force tiny text.
    fig, axes = plt.subplots(1, len(args.datasets), figsize=(4.85, 3.35), sharey=True)
    if len(args.datasets) == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.12, right=0.995, bottom=0.26, top=0.80, wspace=0.22)

    for ax, dataset in zip(axes, args.datasets):
        sub = df[df["dataset"] == dataset].copy()
        if sub.empty:
            continue
        x = list(range(len(sub)))
        labels = [_format_bucket_label(label) for label in sub["radius_bucket"].tolist()]
        ax.plot(
            x,
            sub["static_loc_mean_ms"],
            label="Static-Loc",
            color=LINE_STYLES["Static-Loc"]["color"],
            marker=LINE_STYLES["Static-Loc"]["marker"],
            linewidth=LINE_STYLES["Static-Loc"]["lw"],
            markersize=LINE_STYLES["Static-Loc"]["ms"],
            markeredgewidth=0.0,
            linestyle=LINE_STYLES["Static-Loc"]["ls"],
        )
        ax.plot(
            x,
            sub["static_shape_mean_ms"],
            label="Static-Shape",
            color=LINE_STYLES["Static-Shape"]["color"],
            marker=LINE_STYLES["Static-Shape"]["marker"],
            linewidth=LINE_STYLES["Static-Shape"]["lw"],
            markersize=LINE_STYLES["Static-Shape"]["ms"],
            markeredgewidth=0.0,
            linestyle=LINE_STYLES["Static-Shape"]["ls"],
        )
        ax.plot(
            x,
            sub["adaptive_mean_ms"],
            label="AQO",
            color=LINE_STYLES["AQO"]["color"],
            marker=LINE_STYLES["AQO"]["marker"],
            linewidth=LINE_STYLES["AQO"]["lw"],
            markersize=LINE_STYLES["AQO"]["ms"],
            markeredgewidth=0.0,
            linestyle=LINE_STYLES["AQO"]["ls"],
        )
        ax.plot(
            x,
            sub["oracle_mean_ms"],
            label="Oracle",
            color=LINE_STYLES["Oracle"]["color"],
            marker=LINE_STYLES["Oracle"]["marker"],
            linewidth=LINE_STYLES["Oracle"]["lw"],
            markersize=LINE_STYLES["Oracle"]["ms"],
            markeredgewidth=0.0,
            linestyle=LINE_STYLES["Oracle"]["ls"],
        )
        ax.set_xticks(x, labels)
        ax.tick_params(axis="x", labelrotation=0, pad=1.0, labelsize=9.2)
        ax.tick_params(axis="y", pad=1.8)
        ax.set_title(dataset, fontsize=10.8, fontweight="bold", pad=4.5)
        ax.grid(axis="y", alpha=0.24, linewidth=0.55, color="#d8d8d8")
        ax.margins(x=0.06)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#666666")
        ax.spines["bottom"].set_color("#666666")

    axes[0].set_ylabel("Mean Latency (ms)", fontweight="bold")
    fig.text(0.52, 0.11, "Radius Bucket", ha="center", va="center", fontsize=12.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.985),
        columnspacing=0.8,
        handlelength=1.45,
        handletextpad=0.5,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

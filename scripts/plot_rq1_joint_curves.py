import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


ROTATION = {
    "OSM-SG": {
        "x": [15, 30, 45, 60, 75, 90],
        "CL": {
            "R@1": [0.0006666666666666666, 0.0, 0.0, 0.0, 0.0, 0.0040],
            "MRR": [0.003147905770064345, 0.0005474449447434039, 0.001644705308174593, 0.0005906301356840113, 0.0008028900638126134, 0.007424088824708336],
            "J@10": [0.002034514390551542, 0.0005464969613576424, 0.0012131636280243092, 0.00021442495126705653, 0.001020181171883958, 0.007252480062077585],
        },
        "CGE": {
            "R@1": [0.7566666666666667, 0.7220, 0.6993333333333333, 0.6686666666666667, 0.6406666666666667, 0.5893333333333333],
            "MRR": [0.7805126313375078, 0.7470681545448367, 0.7253478450348482, 0.6961568387316511, 0.6679467335908583, 0.6198973189690409],
            "J@10": [0.9406734547415662, 0.9103597561709016, 0.8815889352019383, 0.8621664907733019, 0.8314052350584857, 0.7837392955055494],
        },
        "GRU": {
            "R@1": [0.0006666666666666666, 0.0, 0.0, 0.0, 0.0, 0.0],
            "MRR": [0.0024874497263931397, 0.00037463427058525715, 0.00022228785758587208, 0.0001741408216759795, 0.0001361537512277177, 0.00010237140874407018],
            "J@10": [0.0013135534915720674, 7.017543859649122e-05, 0.0, 0.0, 0.0, 0.0],
        },
        "LSTM": {
            "R@1": [0.0020, 0.0, 0.0, 0.0, 0.0, 0.0],
            "MRR": [0.00478169720139643, 0.0011587942456012118, 0.0006608791642970681, 0.0004998880077542004, 0.0003596406302850546, 0.0002311652900327957],
            "J@10": [0.0035056728044344145, 0.0002368421052631579, 0.0, 0.0, 0.0, 0.0],
        },
        "Poly2Vec": {
            "R@1": [0.0006666666666666666, 0.0, 0.0, 0.0, 0.0, 0.0],
            "MRR": [0.008176873458264669, 0.0007114817981111539, 0.00043255175197663465, 0.00029133137116783527, 0.0006949146300225486, 0.001246038144557968],
            "J@10": [0.008063778727865416, 0.0006024538470358905, 7.407407407407407e-05, 3.508771929824561e-05, 0.00040614608416466, 0.0006283683063868821],
        },
    },
    "OSM-NY": {
        "x": [15, 30, 45, 60, 75, 90],
        "CL": {
            "R@1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "MRR": [0.0002520848373706631, 8.217152540727122e-05, 8.96278724809686e-05, 0.0001492789317582812, 8.341957055365869e-05, 0.0006122031997118138],
            "J@10": [0.0002930856553147575, 3.508771929824561e-05, 3.508771929824561e-05, 0.00010916179337231968, 0.0, 0.0013066763531159817],
        },
        "CGE": {
            "R@1": [0.8640, 0.8046666666666668, 0.7360000000000001, 0.6746666666666666, 0.6026666666666666, 0.5186666666666667],
            "MRR": [0.8769258500315819, 0.8150017338438137, 0.7525775045522832, 0.6898108879914937, 0.6153788645257939, 0.5330878560613938],
            "J@10": [0.8406074966198805, 0.7775787827010737, 0.7289703394300918, 0.6653952248302093, 0.6010167407984746, 0.5172602346627114],
        },
        "GRU": {
            "R@1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "MRR": [0.00048467172745203497, 0.00013192538642561614, 6.353399891544159e-05, 3.939575036504222e-05, 2.894994106445923e-05, 2.290355555966654e-05],
            "J@10": [0.0002573099415204678, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        "LSTM": {
            "R@1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "MRR": [0.0008623368876486504, 0.0001314773350903303, 8.141113859036829e-05, 5.4585678117304374e-05, 3.9749910003445165e-05, 3.0423455692090148e-05],
            "J@10": [0.00034600389863547755, 3.508771929824561e-05, 0.0, 0.0, 0.0, 0.0],
        },
        "Poly2Vec": {
            "R@1": [0.0006666666666666666, 0.0, 0.0, 0.0, 0.0, 0.0],
            "MRR": [0.0034987669786440477, 0.00041434691727012456, 0.00016145079004253112, 6.430571152790328e-05, 7.177948628289804e-05, 8.52141179522871e-05],
            "J@10": [0.002923517945189772, 0.00022680885219584913, 0.0, 0.0, 0.0, 3.508771929824561e-05],
        },
    },
}


CORRUPTION = {
    "OSM-SG": {
        "x": [0.010, 0.020, 0.030, 0.040, 0.050],
        "CL": {"R@1": [0.1640, 0.0520, 0.0180, 0.0120, 0.0140], "MRR": [0.2496, 0.0925, 0.0429, 0.0258, 0.0278], "J@10": [0.2294, 0.0828, 0.0463, 0.0302, 0.0309]},
        "CGE": {"R@1": [0.2980, 0.2160, 0.1280, 0.1100, 0.0660], "MRR": [0.3343, 0.2575, 0.1716, 0.1431, 0.0940], "J@10": [0.3197, 0.2234, 0.1689, 0.1488, 0.1247]},
        "GRU": {"R@1": [0.1840, 0.0700, 0.0300, 0.0180, 0.0080], "MRR": [0.2660, 0.1253, 0.0630, 0.0417, 0.0245], "J@10": [0.2394, 0.1209, 0.0631, 0.0434, 0.0233]},
        "LSTM": {"R@1": [0.1900, 0.0540, 0.0380, 0.0200, 0.0080], "MRR": [0.2832, 0.1135, 0.0759, 0.0538, 0.0241], "J@10": [0.2770, 0.1275, 0.0733, 0.0550, 0.0281]},
        "Poly2Vec": {"R@1": [0.2300, 0.1120, 0.0760, 0.0460, 0.0160], "MRR": [0.3232, 0.1857, 0.1331, 0.0915, 0.0503], "J@10": [0.2491, 0.1469, 0.1084, 0.0729, 0.0464]},
    },
    "OSM-NY": {
        "x": [0.010, 0.020, 0.030, 0.040, 0.050],
        "CL": {"R@1": [0.0680, 0.0140, 0.0060, 0.0000, 0.0000], "MRR": [0.1169, 0.0293, 0.0151, 0.0064, 0.0031], "J@10": [0.0808, 0.0291, 0.0124, 0.0094, 0.0067]},
        "CGE": {"R@1": [0.1740, 0.1000, 0.0640, 0.0380, 0.0140], "MRR": [0.2256, 0.1291, 0.0831, 0.0505, 0.0282], "J@10": [0.2039, 0.0891, 0.0683, 0.0417, 0.0391]},
        "GRU": {"R@1": [0.1200, 0.0320, 0.0280, 0.0160, 0.0080], "MRR": [0.1932, 0.0741, 0.0524, 0.0334, 0.0190], "J@10": [0.1597, 0.0666, 0.0397, 0.0257, 0.0156]},
        "LSTM": {"R@1": [0.1200, 0.0200, 0.0200, 0.0120, 0.0100], "MRR": [0.1819, 0.0518, 0.0398, 0.0237, 0.0174], "J@10": [0.1498, 0.0539, 0.0332, 0.0242, 0.0125]},
        "Poly2Vec": {"R@1": [0.0840, 0.0200, 0.0060, 0.0040, 0.0060], "MRR": [0.1461, 0.0564, 0.0216, 0.0160, 0.0199], "J@10": [0.0980, 0.0454, 0.0232, 0.0149, 0.0140]},
    },
}


MODEL_ORDER = ["CGE", "Poly2Vec", "GRU", "LSTM", "CL"]
MODEL_STYLES = {
    "CGE": {"color": "#2f6db0", "marker": "o", "lw": 2.0, "ms": 3.4, "zorder": 5},
    "Poly2Vec": {"color": "#c06a2b", "marker": "s", "lw": 1.55, "ms": 3.0, "zorder": 4},
    "GRU": {"color": "#5f8f2f", "marker": "^", "lw": 1.5, "ms": 3.0, "zorder": 3},
    "LSTM": {"color": "#7b63a6", "marker": "D", "lw": 1.5, "ms": 2.9, "zorder": 2},
    "CL": {"color": "#b64a4a", "marker": "P", "lw": 1.5, "ms": 3.0, "zorder": 1},
}
METRICS = ["R@1", "MRR", "J@10"]
PANEL_TAGS = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]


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


def _block_positions(values, gap):
    left = np.arange(len(values), dtype=float)
    right = np.arange(len(values), dtype=float) + len(values) + gap
    return left, right


def _plot_panel(ax, left_label, left_data, right_label, right_data, metric, show_dataset_headers):
    gap = 3.2
    left_pos, right_pos = _block_positions(left_data["x"], gap)

    for model in MODEL_ORDER:
        style = MODEL_STYLES[model]
        ax.plot(
            left_pos,
            left_data[model][metric],
            color=style["color"],
            marker=style["marker"],
            linewidth=style["lw"],
            markersize=style["ms"],
            markeredgewidth=0.0,
            zorder=style["zorder"],
            label=model,
        )
        ax.plot(
            right_pos,
            right_data[model][metric],
            color=style["color"],
            marker=style["marker"],
            linewidth=style["lw"],
            markersize=style["ms"],
            markeredgewidth=0.0,
            zorder=style["zorder"],
        )

    split_x = left_pos[-1] + gap / 2.0
    ax.axvline(split_x, color="#a8a8a8", linewidth=0.8, linestyle="--")
    if show_dataset_headers:
        ax.text(
            (left_pos[0] + left_pos[-1]) / 2.0,
            1.03,
            left_label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
        ax.text(
            (right_pos[0] + right_pos[-1]) / 2.0,
            1.03,
            right_label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    tick_positions = list(left_pos) + list(right_pos)
    if max(left_data["x"]) > 1:
        tick_labels = [f"{int(x)}" for x in left_data["x"]] + [f"{int(x)}" for x in right_data["x"]]
    else:
        tick_labels = [f"{x:.2f}" for x in left_data["x"]] + [f"{x:.2f}" for x in right_data["x"]]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=90, ha="center", va="top")
    ax.tick_params(axis="x", labelsize=7.4, pad=1.0)
    ax.grid(axis="y", color="#dddddd", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")

    if metric == "J@10":
        ymax = 1.0 if max(left_data["x"]) > 1 else 0.55
    elif max(left_data["x"]) > 1:
        ymax = 1.0
    else:
        ymax = 0.55
    ax.set_ylim(0.0, ymax)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the paper-style RQ2 robustness curves.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "figures" / "rq1_joint_curves.pdf")
    parser.add_argument("--png", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _apply_style()

    # Keep the natural figure size close to the final single-column width so text
    # is not aggressively shrunk by LaTeX at inclusion time.
    fig, axes = plt.subplots(3, 2, figsize=(4.85, 6.95))
    fig.subplots_adjust(left=0.12, right=0.995, bottom=0.09, top=0.86, wspace=0.24, hspace=0.56)

    for row, metric in enumerate(METRICS):
        show_headers = row == 0
        _plot_panel(axes[row, 0], "OSM-NY", CORRUPTION["OSM-NY"], "OSM-SG", CORRUPTION["OSM-SG"], metric, show_headers)
        _plot_panel(axes[row, 1], "OSM-NY", ROTATION["OSM-NY"], "OSM-SG", ROTATION["OSM-SG"], metric, show_headers)
        axes[row, 0].set_ylabel(metric, fontweight="bold")

    left_top = axes[0, 0].get_position()
    right_top = axes[0, 1].get_position()
    fig.text((left_top.x0 + left_top.x1) / 2.0, 0.905, "Corruption", ha="center", va="bottom", fontsize=10.8, fontweight="bold")
    fig.text((right_top.x0 + right_top.x1) / 2.0, 0.905, "Rotation", ha="center", va="bottom", fontsize=10.8, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h
    fig.legend(
        list(seen.values()),
        list(seen.keys()),
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.52, 0.985),
        columnspacing=0.8,
        handlelength=1.45,
        handletextpad=0.5,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    png_path = args.png or args.output.with_suffix(".png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {args.output}")
    print(f"Saved: {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()

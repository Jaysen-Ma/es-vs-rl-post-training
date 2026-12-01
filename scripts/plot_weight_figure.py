#!/usr/bin/env python3
"""Draw Figure 2 from the published signed weight-change counts."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INTERVALS = [
    ("p<-5", "below\n−5"),
    ("-5<=p<-4", "−5 to\n−4"),
    ("-4<=p<-3", "−4 to\n−3"),
    ("-3<=p<-2", "−3 to\n−2"),
    ("-2<=p<-1", "−2 to\n−1"),
    ("-1<=p<0", "−1 to\n0"),
    ("p=0", "exactly\n0"),
    ("0<p<=1", "0 to\n+1"),
    ("1<p<=2", "+1 to\n+2"),
    ("2<p<=3", "+2 to\n+3"),
    ("3<p<=4", "+3 to\n+4"),
    ("4<p<=5", "+4 to\n+5"),
    ("p>5", "above\n+5"),
]


def format_count(value, _position):
    if value == 0:
        return "0"
    return f"{value / 1e9:g}B" if value >= 1e9 else f"{value / 1e6:g}M"


def main() -> None:
    counts = {}
    with (ROOT / "results/weights/signed_change_counts.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["model_size"], row["method"], row["signed_percentage_change_interval"])
            if key in counts:
                raise ValueError(f"Duplicate signed weight-change count for {key}")
            counts[key] = int(row["parameters"])

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(6.7, 3.6), sharex=True)
    fig.subplots_adjust(left=0.125, right=0.99, top=0.865, bottom=0.21, hspace=0.42)
    positions = np.arange(-6, 7)
    panels = (("1.5B", [0, 250e6, 500e6, 750e6]), ("7B", [0, 1e9, 2e9, 3e9, 4e9]))
    for ax, (scale, ticks) in zip(axes, panels):
        for offset, arm, colour in [(-0.19, "ES", "#b84d20"), (0.19, "GRPO", "#176293")]:
            heights = [counts[scale, arm, interval] for interval, _ in INTERVALS]
            ax.bar(positions + offset, heights, width=0.36, color=colour, label=arm, zorder=2)
        for boundary in (-5.5, 5.5):
            ax.axvline(boundary, color="0.72", linewidth=0.6, linestyle="--")
        ax.set_title(f"Qwen2.5-{scale}", loc="left", fontsize=9, fontweight="bold", pad=3)
        ax.set_yticks(ticks)
        ax.set_ylim(0, 1.05 * ticks[-1])
        ax.yaxis.set_major_formatter(FuncFormatter(format_count))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.87", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", length=0, pad=4)

    axes[-1].set_xticks(positions, labels=[label for _, label in INTERVALS], fontsize=7)
    axes[-1].set_xlim(-6.6, 6.6)
    fig.supylabel("Number of weights", x=0.008, y=0.51, fontsize=9)
    fig.supxlabel("Signed weight change (% of the starting weight’s magnitude)", y=0.032, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.986), ncols=2,
               borderaxespad=0, frameon=False, handlelength=1.2, columnspacing=1.5)
    fig.savefig(ROOT / "writeup/figures/weight_change.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

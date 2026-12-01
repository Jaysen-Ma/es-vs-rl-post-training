#!/usr/bin/env python3
"""Draw the paper's two-panel weight figure from saved comparison CSVs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from es_capacity.analysis.weights import auto_rebin, density, gaussian_ref, read_hist, read_stats

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="Directory containing {1.5B,7B}-{ES,RL}")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.105, right=0.988, top=0.76, bottom=0.22, wspace=0.10)
    for ax, scale in zip(axes, ("1.5B", "7B")):
        changes = {}
        for arm in ("ES", "RL"):
            directory = args.results_dir / f"{scale}-{arm}"
            stats = read_stats(directory / "stats.csv")
            histograms = read_hist(directory / "hist.csv", stats)
            changes[arm] = auto_rebin(histograms[("delta", "pooled", "all")])
        for arm, label, colour in [("ES", "ES", "#b84d20"), ("RL", "GRPO", "#176293")]:
            hist = changes[arm]
            ax.step(hist["centers"] * 1000, density(hist), where="mid", color=colour,
                    linewidth=1.4, label=label)
        es = changes["ES"]
        ax.plot(es["centers"] * 1000, gaussian_ref(es), color="0.25",
                linestyle="--", linewidth=1.0, label="Gaussian fitted to ES")
        ax.set_title(f"Qwen2.5-{scale}", fontsize=9, pad=4)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, labelsize=8, pad=2)
        ax.grid(axis="y", linewidth=0.4, color="0.85")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Parameters per\nunit weight change")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncols=3, frameon=False)
    fig.supxlabel("Weight change from the base model (thousandths)", y=0.018, fontsize=9)
    fig.savefig(ROOT / "writeup" / "figures" / "weight_change.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

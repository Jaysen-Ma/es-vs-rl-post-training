#!/usr/bin/env python3
"""Plot the paper's pass@k curves from results/passk for the PDF and README."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCHES = [("aime24", "AIME24"), ("math500", "MATH500"),
           ("minerva_math", "Minerva Math"), ("olympiadbench", "OlympiadBench")]
ARMS = [("base", "Base", "#404040", "o", "-"),
        ("es", "ES", "#b84d20", "s", "--"),
        ("rl", "GRPO", "#176293", "^", "-.")]


def main() -> None:
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 4, figsize=(6.7, 3.1), sharex="col")
    fig.subplots_adjust(left=0.107, right=0.975, top=0.81, bottom=0.15,
                        wspace=0.36, hspace=0.17)
    for row, scale in enumerate(("1.5B", "7B")):
        for col, (bench, title) in enumerate(BENCHES):
            path = ROOT / "results" / "passk" / scale / f"{bench}_summary.json"
            data = json.loads(path.read_text())
            ax = axes[row, col]
            for key, label, colour, marker, style in ARMS:
                ks = data["ks_rl"] if key == "rl" else data["ks_base_es"]
                scores = [value * 100 for value in data[f"pass_at_k_{key}"]]
                ax.plot(ks, scores, color=colour, marker=marker, linestyle=style,
                        markersize=2.7, linewidth=1.15, label=label)
            ax.set_xscale("log", base=2)
            # Retain every observation and label only a few sampling budgets.
            budgets = sorted(set(data["ks_base_es"]) | set(data["ks_rl"]))
            ticks = [*budgets[:-2:3], budgets[-1]]
            ax.set_xticks(ticks, labels=[str(k) for k in ticks])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.tick_params(length=2.5, pad=2, labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", linewidth=0.4, color="0.85")
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(title, pad=4)
            if col == 0:
                ax.set_ylabel(f"{scale}\npass@k (%)", labelpad=2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015),
               ncols=3, frameon=False, fontsize=9)
    fig.supxlabel("Sampled answers per problem, k", y=0.012, fontsize=9)
    out = ROOT / "writeup" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "hero_passk.png", dpi=300)
    fig.savefig(out / "hero_passk.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

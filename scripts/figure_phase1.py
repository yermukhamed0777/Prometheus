"""Regenerate the Phase 1 weighting figure from runs/phase1_multiseed/summary.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#132e42"
BLUE = "#146da0"
TEAL = "#008475"
RUST = "#bc4b28"
GRAY = "#52697c"
GRID = "#dfe7ea"
SCHEMES = ("row", "system_equal", "inverse_log")
LABELS = {
    "row": "Row-weighted\n(Phase 0)",
    "system_equal": "System-equal",
    "inverse_log": "Inverse-log",
}


def main():
    summary = json.loads(Path("runs/phase1_multiseed/summary.json").read_text(encoding="utf-8"))
    paired = summary["aggregate"]["paired"]
    matched = paired["matched"]
    positive = paired["positive"]
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": NAVY,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.edgecolor": GRID,
        }
    )
    fig = plt.figure(figsize=(13, 7), facecolor="white")
    fig.text(
        0.055,
        0.935,
        "PROMETHEUS    /    02      •      CHEMICAL-SYSTEM WEIGHTING",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.055,
        0.86,
        "Averaging shrinks the unseen-system penalty",
        weight="bold",
        fontsize=25,
    )
    fig.text(
        0.055,
        0.805,
        "Random forest, 5 seeds, about 1,240 matched rows per seed. Whole-system holdout "
        "still hurts, but less when large systems stop dominating the average.",
        fontsize=12.5,
        color=GRAY,
    )

    left = fig.add_axes([0.07, 0.27, 0.43, 0.39])
    fig.text(
        0.07,
        0.695,
        "Mean absolute error on matched rows  /  eV",
        weight="bold",
        fontsize=15,
    )
    x = np.arange(len(SCHEMES))
    width = 0.32
    for offset, protocol, color, name in (
        (-width / 2, "composition", TEAL, "Composition held out"),
        (width / 2, "system", BLUE, "Whole system held out"),
    ):
        values = [matched["schemes"][s]["forest"][f"mae_{protocol}_mean"] for s in SCHEMES]
        bars = left.bar(x + offset, values, width, color=color, label=name)
        for bar, value in zip(bars, values):
            left.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.006,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                color=color,
                weight="bold",
                fontsize=10,
            )
    left.set(
        xticks=x,
        xticklabels=[LABELS[s] for s in SCHEMES],
        ylim=(0, 0.56),
        yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
    )
    left.tick_params(length=0)
    left.spines[:].set_visible(False)
    left.set_axisbelow(True)
    left.grid(axis="y", color=GRID)
    left.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=10,
    )

    right = fig.add_axes([0.60, 0.27, 0.34, 0.39])
    fig.text(
        0.60,
        0.695,
        "Relative MAE increase  /  %",
        weight="bold",
        fontsize=15,
    )
    positions = np.arange(len(SCHEMES))
    for offset, data, color, name in (
        (0.0, matched, RUST, "All matched rows"),
        (0.0, positive, NAVY, "Positive gaps only (offset)"),
    ):
        shift = -0.11 if name.startswith("All") else 0.11
        means = [data["schemes"][s]["forest"]["relative_mean"] * 100 for s in SCHEMES]
        lows = [data["schemes"][s]["forest"]["ci95_relative"][0] * 100 for s in SCHEMES]
        highs = [data["schemes"][s]["forest"]["ci95_relative"][1] * 100 for s in SCHEMES]
        right.errorbar(
            positions + shift,
            means,
            yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2,
            capsize=4,
            markersize=8,
            label=name,
        )
        for px, value, high in zip(positions + shift, means, highs):
            right.text(
                px,
                high + 1.5,
                f"{value:.1f}%",
                ha="center",
                color=color,
                weight="bold",
                fontsize=9.5,
            )
    right.axhline(0, color=GRAY, linewidth=1)
    right.set(
        xticks=positions,
        xticklabels=[LABELS[s] for s in SCHEMES],
        ylim=(0, 48),
        yticks=[0, 10, 20, 30, 40],
    )
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    right.set_axisbelow(True)
    right.grid(axis="y", color=GRID)
    right.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        fontsize=9,
    )
    fig.text(
        0.07,
        0.105,
        "Composition = duplicate-formula groups held out.  System = every composition sharing a set of elements held out.",
        fontsize=10,
        color=GRAY,
    )
    fig.text(
        0.07,
        0.065,
        "Intervals: 95% chemical-system cluster bootstrap (2,000 resamples) over the paired difference.  "
        "Values: runs/phase1_multiseed/summary.json.",
        fontsize=10,
        color=GRAY,
    )
    fig.savefig("docs/phase1_weighting.png", dpi=160, facecolor="white")
    print("Saved docs/phase1_weighting.png")


if __name__ == "__main__":
    main()

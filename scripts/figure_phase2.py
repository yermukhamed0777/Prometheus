"""Regenerate the Phase 2 mechanism figure from runs/phase2_mechanism/mechanism.json."""

import json
import statistics
from collections import defaultdict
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
BUCKETS = ("1", "2-4", "5-15", ">15")


def main():
    data = json.loads(Path("runs/phase2_mechanism/mechanism.json").read_text(encoding="utf-8"))
    reports = data["reports"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": NAVY,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.edgecolor": GRID,
        }
    )
    fig = plt.figure(figsize=(14, 8), facecolor="white")
    fig.text(
        0.055,
        0.94,
        "PROMETHEUS    /    03      •      WHY THE PENALTY SHRINKS",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.055,
        0.865,
        "Small systems and big families behave differently",
        weight="bold",
        fontsize=24,
    )
    fig.text(
        0.055,
        0.812,
        "Random forest, 5 seeds. Systems with one record cannot differ between splits; "
        "the unseen-system penalty is carried by multi-record chemical systems.",
        fontsize=11.5,
        color=GRAY,
    )

    # Panel A: cardinality stratification (forest, delta MAE).
    ax = fig.add_axes([0.065, 0.30, 0.37, 0.40])
    fig.text(0.065, 0.725, "A.  Penalty by system size  /  eV", weight="bold", fontsize=14)
    x = np.arange(len(BUCKETS))
    width = 0.34
    for offset, label, color, name in (
        (-width / 2, "all", TEAL, "All records"),
        (width / 2, "positive", RUST, "Positive gaps (Eg > 0)"),
    ):
        values = [
            statistics.mean(
                r["cardinality"][label][b]["models"]["forest"]["delta_eV"] for r in reports
            )
            for b in BUCKETS
        ]
        bars = ax.bar(x + offset, values, width, color=color, label=name)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.006 if value >= 0 else -0.006),
                f"{value:+.3f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                color=color,
                weight="bold",
                fontsize=8.5,
            )
    ax.axhline(0, color=GRAY, linewidth=1)
    ax.set(
        xticks=x,
        xticklabels=["1\n(singletons)", "2-4", "5-15", ">15"],
        ylim=(-0.03, 0.235),
        yticks=[0, 0.05, 0.10, 0.15, 0.20],
        ylabel="MAE(system split) - MAE(composition split)",
    )
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    # Panel B: leave-top-k concentration curve.
    ax2 = fig.add_axes([0.54, 0.30, 0.40, 0.40])
    fig.text(
        0.54,
        0.725,
        "B.  Removing the largest systems  /  matched positive",
        weight="bold",
        fontsize=14,
    )
    ks = np.arange(26)
    for scheme, color, name in (
        ("row", RUST, "Row-weighted"),
        ("system_equal", BLUE, "System-equal"),
    ):
        relative = [
            statistics.mean(
                r["leave_top_k"]["forest"]["curve"][k][scheme]["relative_change"]
                for r in reports
            )
            * 100
            for k in ks
        ]
        ax2.plot(ks, relative, color=color, linewidth=2.5, marker="o", markersize=3, label=name)
        ax2.text(
            25.4,
            relative[-1],
            f"{relative[-1]:.1f}%",
            color=color,
            weight="bold",
            va="center",
            fontsize=10,
        )
    ax2.set(
        xlim=(-0.5, 28.5),
        xticks=[0, 5, 10, 15, 20, 25],
        ylim=(0, 36),
        yticks=[0, 10, 20, 30],
        xlabel="Top-k chemical systems removed by record count",
        ylabel="Relative MAE increase  /  %",
    )
    ax2.tick_params(length=0)
    ax2.spines[:].set_visible(False)
    ax2.set_axisbelow(True)
    ax2.grid(axis="y", color=GRID)
    ax2.legend(frameon=False, loc="upper right", fontsize=9)

    # Panel C: top leverage systems.
    ax3 = fig.add_axes([0.065, 0.065, 0.87, 0.13])
    shares = defaultdict(list)
    for report in reports:
        for row in report["leverage"]["forest"]["top"]:
            shares[row["system"]].append(row["share_of_delta"] * 100)
    top = sorted(shares.items(), key=lambda item: -statistics.mean(item[1]))[:12]
    labels = [name for name, _ in top]
    values = [statistics.mean(v) for _, v in top]
    bars = ax3.bar(np.arange(len(top)), values, color=NAVY, width=0.62)
    for bar, value in zip(bars, values):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.15,
            f"{value:.1f}",
            ha="center",
            fontsize=8.5,
        )
    ax3.set(
        xticks=np.arange(len(top)),
        xticklabels=labels,
        ylim=(0, 9.2),
        yticks=[0, 4, 8],
        ylabel="Share / %",
    )
    fig.text(
        0.065,
        0.208,
        "C.  Highest-leverage systems, forest (mean share of row-weighted penalty)",
        weight="bold",
        fontsize=12,
    )
    ax3.tick_params(length=0, labelsize=8.5)
    for label in ax3.get_xticklabels():
        label.set_rotation(25)
        label.set_ha("right")
    ax3.spines[:].set_visible(False)
    ax3.set_axisbelow(True)
    ax3.grid(axis="y", color=GRID)

    fig.savefig("docs/phase2_mechanism.png", dpi=160, facecolor="white")
    print("Saved docs/phase2_mechanism.png")


if __name__ == "__main__":
    main()

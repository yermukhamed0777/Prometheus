"""Regenerate the portfolio figure from the saved out-of-fold predictions."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#132e42"
BLUE = "#146da0"
TEAL = "#008475"
RUST = "#bc4b28"
GRAY = "#52697c"
GRID = "#dfe7ea"


def main():
    with Path("runs/baseline/predictions.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    a, b = [[r for r in rows if r["protocol"] == p] for p in ("composition", "system")]
    if len(a) != 4604 or [(r["row"], r["formula"], r["gap_eV"]) for r in a] != [
        (r["row"], r["formula"], r["gap_eV"]) for r in b
    ]:
        raise ValueError("Expected paired predictions for all 4,604 rows")
    y = np.array([float(r["gap_eV"]) for r in a])
    seen = np.array([int(r["system_seen"]) for r in a], bool)
    pred = np.array([[float(r["forest"]) for r in group] for group in [a, b]])
    masks = [seen, y > 0, np.ones(len(y), dtype=bool)]
    errors = np.array([np.abs(pred[:, mask] - y[mask]).mean(axis=1) for mask in masks])
    delta = errors[0, 1] / errors[0, 0] - 1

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
        "PROMETHEUS    /    01      •      EXPERIMENTAL BAND GAPS",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(0.055, 0.85, "How much does familiar chemistry help?", weight="bold", fontsize=25)
    fig.text(
        0.055,
        0.79,
        f"On {seen.sum():,} rows with related training examples, error rose {delta:.0%} "
        "when we held out the entire chemical system.",
        fontsize=13,
        color=GRAY,
    )
    left = fig.add_axes([0.055, 0.22, 0.405, 0.415])
    right = fig.add_axes([0.59, 0.22, 0.35, 0.415])
    fig.text(0.055, 0.695, "Mean absolute error  /  eV", weight="bold", fontsize=15)
    fig.text(0.59, 0.695, "Unseen chemical systems", weight="bold", fontsize=15)
    labels = ["Related examples available¹", "Positive gaps", "All measurements"]
    for i, ((x1, x2), name, mask) in enumerate(zip(errors, labels, masks)):
        base = 2 - i
        left.text(0, base + 0.33, f"{name}   ·   {mask.sum():,}", fontsize=11, weight="bold")
        for offset, value, color in [(0, x1, TEAL), (-0.245, x2, BLUE)]:
            left.barh(base + offset, value, height=0.17, color=color)
            left.text(
                value + 0.012,
                base + offset,
                f"{value:.3f}",
                va="center",
                color=color,
                weight="bold",
                fontsize=10,
            )
    left.set(xlim=(0, 0.74), ylim=(-0.49, 2.58), yticks=[], xticks=[0, 0.2, 0.4, 0.6])
    left.tick_params(length=0)
    left.spines[:].set_visible(False)
    left.set_axisbelow(True)
    left.grid(axis="x", color=GRID)
    fig.text(0.055, 0.14, "■  Composition held out", color=TEAL, weight="bold")
    fig.text(0.27, 0.14, "■  System held out", color=BLUE, weight="bold")
    right.scatter(y, pred[1], s=10, alpha=0.25, color=BLUE, edgecolors="none")
    right.plot([0, 12], [0, 12], "--", lw=1.2, color=GRAY)
    right.text(7.2, 10.45, "Perfect prediction", color=GRAY, fontsize=10, rotation=32)
    for name, label, xy in [("BeO", "BeO", (10, 4.1)), ("MnF2", "MnF₂", (7, 3.9))]:
        idx = next(i for i, r in enumerate(b) if r["formula"] == name)
        point = (y[idx], pred[1, idx])
        right.scatter(*point, color=RUST, s=25, zorder=4)
        right.annotate(
            label,
            point,
            xytext=xy,
            weight="bold",
            color=RUST,
            arrowprops={"arrowstyle": "-", "color": RUST},
        )
    right.set(
        xlim=(-0.35, 12),
        ylim=(-0.35, 12),
        xlabel="Reported gap (eV)",
        ylabel="Predicted gap (eV)",
        xticks=range(0, 13, 3),
        yticks=range(0, 13, 3),
    )
    right.set_axisbelow(True)
    right.spines[["right", "top"]].set_visible(False)
    right.grid(color=GRID)
    fig.text(
        0.055,
        0.067,
        "¹ Same rows in both tests. Another ratio of the same elements was "
        "in training only under the composition split.",
        fontsize=10,
        color=GRAY,
    )
    fig.text(
        0.055,
        0.026,
        "Matbench v0.1 experimental task    /    Random forest    /    "
        "Custom five-fold evaluation    /    Each point is a held-out prediction",
        fontsize=9,
        color=GRAY,
    )
    fig.savefig("docs/benchmark.png", dpi=160)


if __name__ == "__main__":
    main()

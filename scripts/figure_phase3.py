"""Regenerate the Phase 3 calibration figure from runs/phase3_uncertainty/coverage.csv."""

import csv
import statistics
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
MODELS = ("forest", "mlp", "hurdle")
STRATEGIES = ("naive", "chemsys", "mondrian")
LOCAL_STRATEGIES = ("local_naive", "local_chemsys", "local_mondrian")


def load_rows():
    path = Path("runs/phase3_uncertainty/coverage.csv")
    return list(csv.DictReader(path.open(encoding="utf-8")))


def aggregate(rows, model, alpha, protocol, strategy, slice_type, slice_value):
    selected = [
        row
        for row in rows
        if row["model"] == model
        and abs(float(row["alpha"]) - alpha) < 1e-9
        and row["protocol"] == protocol
        and row["strategy"] == strategy
        and row["slice_type"] == slice_type
        and row["slice_value"] == slice_value
    ]
    if not selected:
        return None
    return {
        "n": int(float(selected[0]["n"])),
        "coverage": statistics.mean(float(row["coverage"]) for row in selected),
        "width": statistics.mean(float(row["mean_width_eV"]) for row in selected),
    }


def main():
    rows = load_rows()
    alpha = 0.10
    target = 1.0 - alpha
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
    fig = plt.figure(figsize=(15, 8.6), facecolor="white")
    fig.text(
        0.055,
        0.945,
        "PROMETHEUS    /    04      •      CONFORMAL COVERAGE AUDIT",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.055,
        0.888,
        "A pooled number hides regime-specific coverage",
        weight="bold",
        fontsize=24,
    )
    naive_width = aggregate(rows, "forest", alpha, "composition", "naive", "overall", "all")[
        "width"
    ]
    mondrian_in = aggregate(
        rows, "forest", alpha, "composition", "mondrian", "regime", "in_system"
    )["width"]
    mondrian_unseen = aggregate(
        rows,
        "forest",
        alpha,
        "composition",
        "mondrian",
        "regime",
        "unseen_chemsys",
    )["width"]
    unseen_element = aggregate(
        rows,
        "forest",
        alpha,
        "composition",
        "naive",
        "regime",
        "unseen_element",
    )
    unseen_element_n = 0 if unseen_element is None else unseen_element["n"]
    fig.text(
        0.055,
        0.850,
        "Forest, 5-seed aggregate, nominal 90% split-conformal intervals. One naive composition",
        fontsize=9.8,
        color=GRAY,
    )
    fig.text(
        0.055,
        0.828,
        "quantile covers seen and unseen systems differently (0.94 versus 0.89). Mondrian and local",
        fontsize=9.8,
        color=GRAY,
    )
    fig.text(
        0.055,
        0.806,
        "scores mainly change width; every coverage cell here is an in-sample diagnostic.",
        fontsize=9.8,
        color=GRAY,
    )

    # Panel A: forest coverage by AD regime and cardinality bucket.
    ax = fig.add_axes([0.06, 0.40, 0.43, 0.35])
    fig.text(
        0.06,
        0.772,
        "A.  Coverage by regime and system size  /  forest, 90%",
        weight="bold",
        fontsize=13,
    )
    strata = [
        ("regime", "in_system", "in system"),
        ("regime", "unseen_chemsys", "unseen\nchemsys"),
        ("cardinality", "1", "1\n(singletons)"),
        ("cardinality", "2-4", "2-4"),
        ("cardinality", "5-15", "5-15"),
        ("cardinality", ">15", ">15"),
    ]
    x = np.arange(len(strata))
    width = 0.36
    for offset, strategy, color, label in (
        (-width / 2, "naive", RUST, "Naive composition-calibrated"),
        (width / 2, "mondrian", TEAL, "Regime-aware (Mondrian)"),
    ):
        values = [
            aggregate(rows, "forest", alpha, "composition", strategy, slice_type, slice_value)[
                "coverage"
            ]
            for slice_type, slice_value, _ in strata
        ]
        bars = ax.bar(x + offset, values, width, color=color, label=label)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.006,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                color=color,
                weight="bold",
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
            )
    ax.axhline(target, color=NAVY, linestyle="--", linewidth=1.4)
    counts = {
        key: aggregate(rows, "forest", alpha, "composition", "naive", st, sv)["n"]
        for st, sv, key in [
            ("regime", "in_system", "in system"),
            ("regime", "unseen_chemsys", "unseen\nchemsys"),
            ("cardinality", "1", "1\n(singletons)"),
            ("cardinality", "2-4", "2-4"),
            ("cardinality", "5-15", "5-15"),
            ("cardinality", ">15", ">15"),
        ]
    }
    ax.set(
        xticks=x,
        xticklabels=[f"{label}\nn={counts[label]}" for _, _, label in strata],
        ylim=(0.82, 1.02),
        yticks=[0.85, 0.90, 0.95, 1.00],
        ylabel="In-sample coverage",
    )
    ax.tick_params(length=0, labelsize=8.5)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=1)
    fig.text(
        0.06,
        0.312,
        f"Composition-split out-of-fold rows; dashed line is nominal 90%. Coverage cells are "
        f"in-sample diagnostics. unseen_element (n={unseen_element_n}) omitted.",
        fontsize=8.2,
        color=GRAY,
    )
    fig.text(
        0.06,
        0.289,
        "Mean width (5-seed aggregate, composition split): "
        f"naive {naive_width:.2f} eV; Mondrian {mondrian_in:.2f} eV in-system "
        f"and {mondrian_unseen:.2f} eV unseen chemsys.",
        fontsize=8.2,
        color=GRAY,
    )

    # Panel B: forest coverage vs sharpness across calibration methods.
    ax2 = fig.add_axes([0.57, 0.40, 0.38, 0.35])
    fig.text(
        0.57,
        0.772,
        "B.  Width versus in-sample coverage  /  forest, 90%",
        weight="bold",
        fontsize=13,
    )
    styles = {
        "naive": (RUST, "o"),
        "chemsys": (BLUE, "o"),
        "mondrian": (TEAL, "o"),
        "local_naive": (RUST, "^"),
        "local_chemsys": (BLUE, "^"),
        "local_mondrian": (TEAL, "^"),
    }
    labels = {
        "naive": "naive",
        "chemsys": "chemsys",
        "mondrian": "Mondrian",
        "local_naive": "local naive",
        "local_chemsys": "local chemsys",
        "local_mondrian": "local Mondrian",
    }
    legend_handles = []
    for strategy in STRATEGIES + LOCAL_STRATEGIES:
        color, marker = styles[strategy]
        for protocol, filled in (("composition", True), ("system", False)):
            point = aggregate(rows, "forest", alpha, protocol, strategy, "overall", "all")
            ax2.scatter(
                point["width"],
                point["coverage"],
                s=70,
                marker=marker,
                facecolors=color if filled else "white",
                edgecolors=color,
                linewidths=1.6,
                zorder=3,
            )
        legend_handles.append(
            plt.Line2D(
                [],
                [],
                linestyle="none",
                marker=marker,
                markersize=7,
                markerfacecolor=color,
                markeredgecolor=color,
                label=labels[strategy],
            )
        )
    # Markers: circle = global quantile, triangle = local per-tree scaling.
    for marker, label in (("o", "global quantile"), ("^", "local per-tree")):
        legend_handles.append(
            plt.Line2D(
                [],
                [],
                linestyle="none",
                marker=marker,
                markersize=7,
                markerfacecolor=GRAY,
                markeredgecolor=GRAY,
                label=label,
            )
        )
    ax2.axhline(target, color=NAVY, linestyle="--", linewidth=1.4)
    ax2.text(2.02, 0.8902, "fixed-width cluster", color=GRAY, fontsize=8.5, ha="center")
    ax2.text(1.48, 0.8910, "locally scaled cluster", color=GRAY, fontsize=8.5, ha="center")
    ax2.set(
        xlim=(1.25, 2.95),
        ylim=(0.888, 0.916),
        xlabel="Mean interval width  /  eV (lower is sharper)",
        ylabel="In-sample coverage (overall)",
    )
    ax2.tick_params(length=0)
    ax2.spines[:].set_visible(False)
    ax2.set_axisbelow(True)
    ax2.grid(color=GRID)
    ax2.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper left",
        fontsize=7.4,
        ncol=2,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.text(
        0.57,
        0.348,
        "Filled markers: composition holdout; open markers: chemsys holdout.",
        fontsize=8.2,
        color=GRAY,
    )
    fig.text(
        0.57,
        0.325,
        "Dashed line: nominal 90%. Coverage is in-sample; lower width is sharper.",
        fontsize=8.2,
        color=GRAY,
    )

    # Panel C: all models on unseen_chemsys under composition holdout.
    ax3 = fig.add_axes([0.06, 0.075, 0.89, 0.16])
    fig.text(
        0.06,
        0.262,
        "C.  Unseen chemical systems  /  composition-split 90% intervals across models",
        weight="bold",
        fontsize=12.5,
    )
    x = np.arange(len(MODELS))
    width = 0.25
    for offset, strategy, color, label in (
        (-width, "naive", RUST, "Naive composition-calibrated"),
        (0.0, "chemsys", BLUE, "Chemsys-calibrated"),
        (width, "mondrian", TEAL, "Regime-aware (Mondrian)"),
    ):
        values = [
            aggregate(rows, model, alpha, "composition", strategy, "regime", "unseen_chemsys")[
                "coverage"
            ]
            for model in MODELS
        ]
        widths = [
            aggregate(rows, model, alpha, "composition", strategy, "regime", "unseen_chemsys")[
                "width"
            ]
            for model in MODELS
        ]
        bars = ax3.bar(x + offset, values, width, color=color, label=label)
        for bar, value, width_value in zip(bars, values, widths):
            ax3.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.0015,
                f"{value:.3f}\n{width_value:.2f} eV",
                ha="center",
                va="bottom",
                color=color,
                weight="bold",
                fontsize=7.6,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
            )
    ax3.axhline(target, color=NAVY, linestyle="--", linewidth=1.4)
    ax3.set(
        xticks=x,
        xticklabels=["forest", "mlp", "hurdle"],
        ylim=(0.878, 0.922),
        yticks=[0.88, 0.89, 0.90, 0.91],
        ylabel="In-sample coverage",
    )
    ax3.tick_params(length=0, labelsize=9)
    ax3.spines[:].set_visible(False)
    ax3.set_axisbelow(True)
    ax3.grid(axis="y", color=GRID)
    ax3.legend(frameon=False, loc="upper center", fontsize=8.2, ncol=3)

    fig.savefig("docs/phase3_calibration.png", dpi=170, facecolor="white")
    print("Saved docs/phase3_calibration.png")


if __name__ == "__main__":
    main()

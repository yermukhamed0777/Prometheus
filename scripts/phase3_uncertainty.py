"""Phase 3: applicability-domain conformal calibration on held-out gaps.

For every predeclared seed the script builds out-of-fold predictions for the
forest, MLP and hurdle models under both grouped protocols, fits the
applicability-domain (AD) tagger on each training fold, and compares naive
composition-calibrated, chemsys-calibrated and regime-aware (Mondrian)
intervals at 80% and 90% nominal coverage.  For the random forest it also
compares fixed-width intervals against locally scaled intervals that use the
per-tree prediction standard deviation as the difficulty score.

Only aggregate tables are written to ``runs/phase3_uncertainty/``; no
row-level predictions are placed in ``docs/``.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from prometheus_gap import dataset, mechanism, uncertainty
from prometheus_gap.chemistry import FEATURES, describe
from prometheus_gap.cli import environment
from prometheus_gap.experiment import FOLDS

SEEDS = (18012019, 42, 101, 2024, 7777)
MODELS = ("forest", "mlp", "hurdle")
ALPHAS = (0.20, 0.10)
PROTOCOLS = ("composition", "system")
STRATEGIES = ("naive", "chemsys", "mondrian")
LOCAL_STRATEGIES = ("local_naive", "local_chemsys", "local_mondrian")
COVERAGE_COLUMNS = (
    "seed",
    "model",
    "alpha",
    "nominal",
    "protocol",
    "strategy",
    "slice_type",
    "slice_value",
    "n",
    "coverage",
    "mean_width_eV",
)


def bucket_label(size: int) -> str:
    for label, low, high in mechanism.BUCKETS:
        if size >= low and (high is None or size <= high):
            return label
    raise ValueError(f"No cardinality bucket for system size {size}")


def _slice_masks(
    y: np.ndarray,
    regimes: np.ndarray,
    counts: np.ndarray,
    sizes: np.ndarray,
) -> list[tuple[str, str, np.ndarray]]:
    slices: list[tuple[str, str, np.ndarray]] = [
        ("overall", "all", np.ones(len(y), dtype=bool)),
        ("positive", "positive", y > 0),
    ]
    for regime in uncertainty.REGIMES:
        mask = regimes == regime
        if mask.any():
            slices.append(("regime", regime, mask))
            positive = mask & (y > 0)
            if positive.any():
                slices.append(("positive_regime", regime, positive))
    for label, _, _ in mechanism.BUCKETS:
        mask = sizes == label
        if mask.any():
            slices.append(("cardinality", label, mask))
    in_system = regimes == "in_system"
    count_buckets = np.asarray(
        [
            bucket_label(int(count)) if int(count) > 0 else ""
            for count in counts
        ],
        dtype=object,
    )
    for label, _, _ in mechanism.BUCKETS:
        mask = in_system & (count_buckets == label)
        if mask.any():
            slices.append(("in_system_count", label, mask))
    return slices


def _bounds_for_strategy(
    strategy: str,
    yhat: np.ndarray,
    regimes: np.ndarray,
    counts: np.ndarray,
    sigma: np.ndarray | None,
    calibration: dict[str, object],
    local_calibration: dict[str, object] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if strategy == "naive":
        quantile = float(calibration["quantiles"]["all"])
        return uncertainty.interval_bounds(yhat, quantile)
    if strategy == "chemsys":
        quantile = float(calibration["chemsys_quantiles"]["all"])
        return uncertainty.interval_bounds(yhat, quantile)
    if strategy == "mondrian":
        half = np.asarray(
            [
                uncertainty.quantile_for(calibration, regime, int(count))[0]
                for regime, count in zip(regimes, counts)
            ],
            dtype=float,
        )
        return yhat - half, yhat + half
    if sigma is None or local_calibration is None:
        raise ValueError(f"{strategy} requires forest spread and local calibration")
    if strategy == "local_naive":
        quantile = float(local_calibration["all"])
        half = quantile * (sigma + uncertainty.DEFAULT_EPS)
        return yhat - half, yhat + half
    if strategy == "local_chemsys":
        quantile = float(local_calibration["chemsys"])
        half = quantile * (sigma + uncertainty.DEFAULT_EPS)
        return yhat - half, yhat + half
    if strategy == "local_mondrian":
        half = np.asarray(
            [
                uncertainty.quantile_for(local_calibration["mondrian"], regime, int(count))[0]
                for regime, count in zip(regimes, counts)
            ],
            dtype=float,
        ) * (sigma + uncertainty.DEFAULT_EPS)
        return yhat - half, yhat + half
    raise ValueError(f"Unknown strategy: {strategy}")


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple, list[float]] = {}
    for row in rows:
        key = (
            row["model"],
            row["alpha"],
            row["protocol"],
            row["strategy"],
            row["slice_type"],
            row["slice_value"],
        )
        grouped.setdefault(key, []).append(row)
    aggregate = []
    for key in sorted(grouped, key=lambda item: tuple(str(part) for part in item)):
        model, alpha, protocol, strategy, slice_type, slice_value = key
        entries = grouped[key]
        coverages = [float(item["coverage"]) for item in entries]
        widths = [float(item["mean_width_eV"]) for item in entries]
        aggregate.append(
            {
                "model": model,
                "alpha": alpha,
                "nominal": 1.0 - float(alpha),
                "protocol": protocol,
                "strategy": strategy,
                "slice_type": slice_type,
                "slice_value": slice_value,
                "seeds": len(entries),
                "n_mean": math.fsum(int(item["n"]) for item in entries) / len(entries),
                "coverage_mean": math.fsum(coverages) / len(coverages),
                "coverage_sd": _sd(coverages),
                "mean_width_eV": math.fsum(widths) / len(widths),
                "width_sd_eV": _sd(widths),
            }
        )
    return aggregate


def _sd(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    formulas, y = dataset.load(Path("data/matbench_expt_gap.csv"))
    y = np.asarray(y, dtype=float)
    materials = list(map(describe, formulas))
    systems = np.array([material.system for material in materials])
    system_counts = Counter(systems.tolist())
    sizes = np.asarray([bucket_label(system_counts[system]) for system in systems])
    rows: list[dict[str, object]] = []
    per_seed: list[dict[str, object]] = []

    with (out / "coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COVERAGE_COLUMNS)
        writer.writeheader()
        for seed in SEEDS:
            output = uncertainty.evaluate_uncertainty(materials, y, seed, names=MODELS)
            seed_report: dict[str, object] = {
                "seed": seed,
                "calibrations": {},
                "headline": {},
            }
            for model in MODELS:
                for alpha in ALPHAS:
                    comp = output["composition"]
                    syst = output["system"]
                    yhat_comp = comp["predictions"][model]
                    yhat_system = syst["predictions"][model]
                    residuals_comp = np.abs(y - yhat_comp)
                    residuals_system = np.abs(y - yhat_system)
                    comp_calibration = uncertainty.calibrate_mondrian(
                        residuals_comp,
                        comp["regimes"],
                        alpha,
                        comp["train_chemsys_counts"],
                    )
                    system_calibration = uncertainty.calibrate_mondrian(
                        residuals_system,
                        syst["regimes"],
                        alpha,
                        syst["train_chemsys_counts"],
                    )
                    calibration_bundle: dict[str, object] = {
                        "composition": comp_calibration,
                        "system": system_calibration,
                    }
                    local_comp = None
                    local_system = None
                    if model == "forest":
                        comp_scores = uncertainty.normalized_scores(
                            y, yhat_comp, comp["forest_sigma"]
                        )
                        system_scores = uncertainty.normalized_scores(
                            y, yhat_system, syst["forest_sigma"]
                        )
                        local_comp = uncertainty.calibrate_mondrian(
                            comp_scores,
                            comp["regimes"],
                            alpha,
                            comp["train_chemsys_counts"],
                        )
                        local_system = uncertainty.calibrate_mondrian(
                            system_scores,
                            syst["regimes"],
                            alpha,
                            syst["train_chemsys_counts"],
                        )
                        calibration_bundle["local_composition"] = local_comp
                        calibration_bundle["local_system"] = local_system

                    for protocol, entry, yhat in (
                        ("composition", comp, yhat_comp),
                        ("system", syst, yhat_system),
                    ):
                        calibration = {
                            "quantiles": comp_calibration["quantiles"],
                            "chemsys_quantiles": system_calibration["quantiles"],
                        }
                        local_calibration = None
                        if local_comp is not None and local_system is not None:
                            local_calibration = {
                                "all": float(local_comp["quantiles"]["all"]),
                                "chemsys": float(local_system["quantiles"]["all"]),
                                "mondrian": local_comp,
                            }
                        sigma = entry["forest_sigma"] if model == "forest" else None
                        strategies = (
                            STRATEGIES + LOCAL_STRATEGIES
                            if model == "forest"
                            else STRATEGIES
                        )
                        for strategy in strategies:
                            lower, upper = _bounds_for_strategy(
                                strategy,
                                yhat,
                                entry["regimes"],
                                entry["train_chemsys_counts"],
                                sigma,
                                calibration,
                                local_calibration,
                            )
                            slices = _slice_masks(y, entry["regimes"], entry["train_chemsys_counts"], sizes)
                            for slice_type, slice_value, mask in slices:
                                metrics = uncertainty.interval_metrics(
                                    lower[mask], upper[mask], y[mask]
                                )
                                writer.writerow(
                                    {
                                        "seed": seed,
                                        "model": model,
                                        "alpha": alpha,
                                        "nominal": 1.0 - alpha,
                                        "protocol": protocol,
                                        "strategy": strategy,
                                        "slice_type": slice_type,
                                        "slice_value": slice_value,
                                        "n": metrics["n"],
                                        "coverage": metrics["coverage"],
                                        "mean_width_eV": metrics["mean_width_eV"],
                                    }
                                )
                                rows.append(
                                    {
                                        "seed": seed,
                                        "model": model,
                                        "alpha": alpha,
                                        "protocol": protocol,
                                        "strategy": strategy,
                                        "slice_type": slice_type,
                                        "slice_value": slice_value,
                                        **metrics,
                                    }
                                )
                    seed_report["calibrations"].setdefault(model, {})[f"{alpha:.2f}"] = (
                        _json_safe(calibration_bundle)
                    )
            per_seed.append(seed_report)
            print(f"seed {seed}: done", flush=True)

    aggregate = _aggregate(rows)
    headline = _headline(rows)
    coverage_summary = {
        "task": "matbench_expt_gap / Phase 3 conformal uncertainty screening",
        "csv_sha256": dataset.CSV_SHA,
        "environment": environment(),
        "seeds": list(SEEDS),
        "fold_count": FOLDS,
        "models": list(MODELS),
        "alphas": list(ALPHAS),
        "nominal_coverages": [1.0 - alpha for alpha in ALPHAS],
        "regimes": list(uncertainty.REGIMES),
        "cardinality_buckets": [label for label, _, _ in mechanism.BUCKETS],
        "dense_chemsys_count": uncertainty.DENSE_CHEMSYS_COUNT,
        "eps_eV": uncertainty.DEFAULT_EPS,
        "features": list(FEATURES),
        "aggregate": aggregate,
        "headline": headline,
        "per_seed": per_seed,
    }
    (out / "summary.json").write_text(
        json.dumps(_json_safe(coverage_summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Wrote", out)


def _headline(rows: list[dict[str, object]]) -> dict[str, object]:
    """Coverage drop for naive composition-calibrated 90% intervals on chemsys holdout."""
    selected = {}
    for model in MODELS:
        for alpha in ALPHAS:
            entry: dict[str, object] = {}
            for label, protocol, slice_type, slice_value in (
                ("composition_overall", "composition", "overall", "all"),
                ("composition_unseen_chemsys", "composition", "regime", "unseen_chemsys"),
                ("system_unseen_chemsys", "system", "regime", "unseen_chemsys"),
                ("system_overall", "system", "overall", "all"),
            ):
                values = {}
                for row in rows:
                    if (
                        row["model"] == model
                        and row["alpha"] == alpha
                        and row["protocol"] == protocol
                        and row["strategy"] == "naive"
                        and row["slice_type"] == slice_type
                        and row["slice_value"] == slice_value
                    ):
                        values[int(row["seed"])] = float(row["coverage"])
                ordered = [values[seed] for seed in SEEDS if seed in values]
                entry[label] = {
                    "mean": math.fsum(ordered) / len(ordered) if ordered else None,
                    "sd": _sd(ordered) if ordered else None,
                    "n_seeds": len(ordered),
                }
            base = entry["composition_overall"]["mean"]
            shifted = entry["system_unseen_chemsys"]["mean"]
            if base is not None and shifted is not None:
                entry["drop"] = {"mean": base - shifted, "nominal": 1.0 - alpha}
            selected.setdefault(model, {})[f"{alpha:.2f}"] = entry
    return selected


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/phase3_uncertainty"))

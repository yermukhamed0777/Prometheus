"""Fast single-seed verifier for the frozen Phase 3 reference vector.

Recomputes the forest, alpha=0.10, composition-split coverage and mean-width
entries for seed 18012019 from the pinned dataset, using the same calibration
and interval helpers as ``scripts/phase3_uncertainty.py``.  It deliberately
avoids the full five-seed study while still guarding ``uncertainty.py`` and
the Phase 3 interval construction against regressions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from prometheus_gap import dataset, uncertainty
from prometheus_gap.chemistry import describe

try:
    from scripts.phase3_uncertainty import _bounds_for_strategy
except ImportError:  # executed directly as ``python scripts/check_phase3.py``
    from phase3_uncertainty import _bounds_for_strategy

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "phase3_reference.json"
SEED = 18012019
MODEL = "forest"
ALPHA = 0.10
PROTOCOL = "composition"
STRATEGIES = ("naive", "mondrian", "local_naive")
SLICES = ("overall", "in_system", "unseen_chemsys")
TOLERANCE = 1e-6


def recompute_vector() -> dict[tuple[str, str], dict[str, float]]:
    """Return single-seed coverage and mean width for the frozen reference keys."""
    formulas, targets = dataset.load(ROOT / dataset.DEFAULT)
    y = np.asarray(targets, dtype=float)
    materials = [describe(formula) for formula in formulas]
    output = uncertainty.evaluate_uncertainty(materials, y, SEED, names=(MODEL,))

    comp = output[PROTOCOL]
    system = output["system"]
    yhat = comp["predictions"][MODEL]
    system_yhat = system["predictions"][MODEL]

    composition_calibration = uncertainty.calibrate_mondrian(
        np.abs(y - yhat), comp["regimes"], ALPHA, comp["train_chemsys_counts"]
    )
    system_calibration = uncertainty.calibrate_mondrian(
        np.abs(y - system_yhat),
        system["regimes"],
        ALPHA,
        system["train_chemsys_counts"],
    )
    local_composition = uncertainty.calibrate_mondrian(
        uncertainty.normalized_scores(y, yhat, comp["forest_sigma"]),
        comp["regimes"],
        ALPHA,
        comp["train_chemsys_counts"],
    )
    local_system = uncertainty.calibrate_mondrian(
        uncertainty.normalized_scores(y, system_yhat, system["forest_sigma"]),
        system["regimes"],
        ALPHA,
        system["train_chemsys_counts"],
    )

    calibration = {
        "quantiles": composition_calibration["quantiles"],
        "chemsys_quantiles": system_calibration["quantiles"],
    }
    local_calibration = {
        "all": float(local_composition["quantiles"]["all"]),
        "chemsys": float(local_system["quantiles"]["all"]),
        "mondrian": local_composition,
    }
    masks = {
        "overall": np.ones(len(y), dtype=bool),
        "in_system": comp["regimes"] == "in_system",
        "unseen_chemsys": comp["regimes"] == "unseen_chemsys",
    }

    vector: dict[tuple[str, str], dict[str, float]] = {}
    for strategy in STRATEGIES:
        lower, upper = _bounds_for_strategy(
            strategy,
            yhat,
            comp["regimes"],
            comp["train_chemsys_counts"],
            comp["forest_sigma"],
            calibration,
            local_calibration,
        )
        for slice_name in SLICES:
            mask = masks[slice_name]
            metrics = uncertainty.interval_metrics(lower[mask], upper[mask], y[mask])
            vector[(strategy, slice_name)] = {
                "coverage_mean": float(metrics["coverage"]),
                "mean_width_eV": float(metrics["mean_width_eV"]),
            }
    return vector


def load_reference() -> dict[tuple[str, str], dict[str, float]]:
    payload = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if payload["seed"] != SEED or payload["model"] != MODEL:
        raise SystemExit("Phase 3 reference header does not match the verifier")
    if abs(float(payload["alpha"]) - ALPHA) > 1e-12 or payload["protocol"] != PROTOCOL:
        raise SystemExit("Phase 3 reference alpha/protocol does not match the verifier")
    entries = {}
    for item in payload["entries"]:
        key = (item["strategy"], item["slice"])
        if key in entries:
            raise SystemExit(f"Duplicate Phase 3 reference entry: {key}")
        entries[key] = item
    expected = {(strategy, slice_name) for strategy in STRATEGIES for slice_name in SLICES}
    if set(entries) != expected:
        raise SystemExit("Phase 3 reference entries do not cover the frozen vector")
    return entries


def main() -> None:
    reference = load_reference()
    computed = recompute_vector()
    worst = 0.0
    for key in sorted(reference):
        entry = reference[key]
        for field in ("coverage_mean", "mean_width_eV"):
            expected = float(entry[field])
            actual = computed[key][field]
            difference = abs(actual - expected)
            worst = max(worst, difference)
            if difference > TOLERANCE:
                strategy, slice_name = key
                raise SystemExit(
                    f"Phase 3 mismatch {strategy}/{slice_name}/{field}: "
                    f"{actual:.12g} vs {expected:.12g} (diff {difference:.3e})"
                )
    print(
        f"Phase 3 single-seed reference verified: {len(reference)} entries, "
        f"worst difference {worst:.3e}"
    )


if __name__ == "__main__":
    main()

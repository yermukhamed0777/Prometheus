"""Screen candidate formulas with regime-aware split-conformal intervals."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from pymatgen.core import Element

from . import uncertainty
from .chemistry import Material, describe
from .experiment import SEED, grouped_folds, models


def load_candidates(path: str | Path, formula_col: str = "formula") -> list[str]:
    """Read candidate formula strings from a headed CSV file."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("External CSV has no header row.")
        if formula_col not in reader.fieldnames:
            raise ValueError(f"Missing column(s): {formula_col}")
        formulas = []
        for line, row in enumerate(reader, start=2):
            formula = (row.get(formula_col) or "").strip()
            if not formula:
                raise ValueError(f"Empty formula on line {line}")
            formulas.append(formula)
    if not formulas:
        raise ValueError("External CSV has no data rows.")
    return formulas


def normalize_excluded(elements: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """Validate and canonicalize an element exclusion list."""
    if not elements:
        return ()
    names = set()
    for symbol in elements:
        try:
            symbol = str(symbol).strip()
            names.add(
                Element(
                    symbol
                    if symbol
                    in {"H", "B", "C", "N", "O", "F", "P", "S", "K", "V", "Y", "I", "W", "U"}
                    else symbol.capitalize()
                ).symbol
            )
        except ValueError as error:
            raise ValueError(f"Invalid element {symbol!r}") from error
    return tuple(sorted(names))


def _excluded(material: Material, elements: tuple[str, ...]) -> bool:
    if not elements:
        return False
    symbols = {str(element.symbol) for element in _composition(material).elements}
    return bool(symbols & set(elements))


def _composition(material: Material):
    from pymatgen.core import Composition

    return Composition(material.formula, strict=True)


def _fit_predict(
    model_name: str, x_train: np.ndarray, y: np.ndarray, x_test: np.ndarray, seed: int
):
    if model_name not in models(seed):
        raise ValueError(
            f"Unknown model {model_name!r}; choose from {', '.join(sorted(models(seed)))}"
        )
    model = models(seed)[model_name]
    model.fit(x_train, y)
    return model, np.asarray(model.predict(x_test), dtype=float)


def screen_candidates(
    train_formulas: list[str],
    train_targets: np.ndarray,
    candidate_formulas: list[str],
    *,
    model: str = "forest",
    alpha: float = 0.10,
    min_target: float | None = None,
    max_target: float | None = None,
    exclude_elements: list[str] | tuple[str, ...] | None = None,
    seed: int = SEED,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Fit a screened model and assign regime-aware conformal intervals.

    Calibration uses five composition-grouped out-of-fold predictions, so a
    candidate's interval never depends on a residual from the model that saw
    that training row.  The final point model is then fitted on all training
    rows.  The domain tagger used for candidates is fitted on all training
    formulas; calibration regimes are tagged within each fold.
    """
    if not train_formulas or len(train_formulas) != len(train_targets):
        raise ValueError("Training formulas and targets must align and be non-empty")
    if not candidate_formulas:
        raise ValueError("At least one candidate formula is required")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    low = -math.inf if min_target is None else float(min_target)
    high = math.inf if max_target is None else float(max_target)
    if low > high:
        raise ValueError("min-target must not exceed max-target")
    excluded_elements = normalize_excluded(exclude_elements)

    train_materials = [describe(formula) for formula in train_formulas]
    candidate_materials = [describe(formula) for formula in candidate_formulas]
    targets = np.asarray(train_targets, dtype=float)
    x_train = np.asarray([material.features for material in train_materials], dtype=float)

    # Out-of-fold residuals and their fold-local applicability-domain tags.
    oof = np.empty(len(train_materials), dtype=float)
    regimes = np.empty(len(train_materials), dtype=object)
    counts = np.zeros(len(train_materials), dtype=int)
    keys = np.asarray([material.key for material in train_materials], dtype=object)
    folds = list(grouped_folds(keys, seed))
    for a, b in folds:
        _, predicted = _fit_predict(model, x_train[a], targets[a], x_train[b], seed)
        oof[b] = predicted
        tagger = uncertainty.DomainClassifier.fit(train_materials[i] for i in a)
        for i in b:
            tag = tagger.tag(train_materials[i])
            regimes[i] = tag["regime"]
            counts[i] = int(tag["train_chemsys_count"])
    calibration = uncertainty.calibrate_mondrian(
        np.abs(targets - oof), regimes.tolist(), alpha, counts=counts.tolist()
    )

    x_candidates = np.asarray(
        [material.features for material in candidate_materials], dtype=float
    )
    _, predictions = _fit_predict(model, x_train, targets, x_candidates, seed)
    final_tagger = uncertainty.DomainClassifier.fit(train_materials)

    rows: list[dict[str, object]] = []
    for material, prediction in zip(candidate_materials, predictions, strict=True):
        tag = final_tagger.tag(material)
        regime = str(tag["regime"])
        train_count = int(tag["train_chemsys_count"])
        quantile, source = uncertainty.quantile_for(calibration, regime, train_count)
        lower_array, upper_array = uncertainty.interval_bounds(
            np.asarray([prediction]), quantile
        )
        lower, upper = float(lower_array[0]), float(upper_array[0])
        point_in = bool(low <= prediction <= high)
        interval_in = bool(low <= lower and upper <= high)
        excluded = _excluded(material, excluded_elements)
        rows.append(
            {
                "formula": material.formula,
                "excluded": excluded,
                "regime": regime,
                "train_chemsys_count": train_count,
                "prediction_eV": float(prediction),
                "lower_eV": lower,
                "upper_eV": upper,
                "width_eV": upper - lower,
                "quantile_source": source,
                "point_in_window": point_in,
                "interval_in_window": interval_in,
                "passes": bool(not excluded and point_in),
                "rank": None,
            }
        )

    passing = [row for row in rows if row["passes"]]
    passing.sort(key=lambda row: (row["width_eV"], row["formula"]))
    for rank, row in enumerate(passing, start=1):
        row["rank"] = rank

    summary = {
        "model": model,
        "seed": seed,
        "alpha": alpha,
        "coverage": 1.0 - alpha,
        "candidates": len(rows),
        "excluded": sum(bool(row["excluded"]) for row in rows),
        "point_in_window": sum(bool(row["point_in_window"]) for row in rows),
        "interval_in_window": sum(bool(row["interval_in_window"]) for row in rows),
        "passing": len(passing),
        "window_eV": [min_target, max_target],
        "exclude_elements": list(excluded_elements),
        "calibration": {
            "counts": calibration["counts"],
            "quantiles": calibration["quantiles"],
        },
        "regime_counts": {
            regime: sum(row["regime"] == regime for row in rows)
            for regime in uncertainty.REGIMES
        },
    }
    return rows, summary


def write_screen(
    rows: list[dict[str, object]], summary: dict[str, object], out: str | Path
) -> tuple[Path, Path]:
    """Write ``screen_results.csv`` and ``screen_summary.json`` under ``out``."""
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    columns = (
        "formula",
        "excluded",
        "regime",
        "train_chemsys_count",
        "prediction_eV",
        "lower_eV",
        "upper_eV",
        "width_eV",
        "quantile_source",
        "point_in_window",
        "interval_in_window",
        "passes",
        "rank",
    )
    results = directory / "screen_results.csv"
    with results.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in columns})
    import json

    def safe(value):
        if isinstance(value, dict):
            return {key: safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value

    summary_path = directory / "screen_summary.json"
    summary_path.write_text(
        json.dumps(safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return results, summary_path

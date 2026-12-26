"""Screen candidate formulas with regime-aware split-conformal intervals."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from pymatgen.core import Element
from sklearn.model_selection import GroupKFold

from . import uncertainty
from .chemistry import Material, describe
from .experiment import FOLDS, SEED, models

DECISIONS = ("excluded", "uncalibrated", "accept", "ambiguous", "reject")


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


def _calibration_folds(keys: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group-aware folds that tolerate calibration sets smaller than ``FOLDS``.

    Mirrors ``experiment.grouped_folds`` (disjoint groups, deterministic seed)
    but shrinks the fold count for small external training CSVs instead of
    raising ``n_splits=5 greater than n_samples=3``.  Fewer than two distinct
    compositions cannot yield an out-of-fold residual, so it fails loudly.
    """
    keys = np.asarray(keys, dtype=object)
    unique = np.unique(keys)
    if int(unique.size) < 2:
        raise ValueError(
            "At least two distinct compositions are required for conformal calibration"
        )
    splitter = GroupKFold(
        n_splits=min(FOLDS, int(unique.size)), shuffle=True, random_state=seed
    )
    folds = []
    for train, test in splitter.split(np.zeros(len(keys)), groups=keys):
        if set(keys[train]).intersection(keys[test]):
            raise RuntimeError("Train/test group overlap")
        folds.append((np.asarray(train), np.asarray(test)))
    return folds


def _decision_label(excluded: bool, calibrated: bool, passes: bool, interval_in: bool) -> str:
    """Label a candidate, most decisive reason first."""
    if excluded:
        return "excluded"
    if not calibrated:
        return "uncalibrated"
    if passes and interval_in:
        return "accept"
    if passes:
        return "ambiguous"
    return "reject"


def _rank_key(row: dict[str, object]) -> tuple[float, float, float, str]:
    """Order passing candidates: acceptance, then interval centring, then width.

    The margin score ``min(p - lower, upper - p) / half_width`` measures how
    far the point prediction sits from the nearest interval edge, relative to
    the interval's own scale.  It stops a very narrow but off-centre interval
    (an overconfident model on unfamiliar chemistry) from outranking a wider,
    well-centred one; ties fall back to absolute width and then formula so the
    ranking stays deterministic.
    """
    prediction = float(row["prediction_eV"])
    lower = float(row["lower_eV"])
    upper = float(row["upper_eV"])
    half_width = 0.5 * (upper - lower)
    margin = min(prediction - lower, upper - prediction)
    if not (math.isfinite(margin) and math.isfinite(half_width)):
        score = -math.inf
    else:
        score = margin / max(half_width, 1e-12)
    return (
        0.0 if row["decision"] == "accept" else 1.0,
        -score,
        float(row["width_eV"]),
        str(row["formula"]),
    )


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
    clip_nonnegative: bool = True,
    decision: bool = True,
    seed: int = SEED,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Fit a screened model and assign regime-aware conformal intervals.

    Calibration uses composition-grouped out-of-fold predictions, so a
    candidate's interval never depends on a residual from the model that saw
    that training row.  The final point model is then fitted on all training
    rows; because calibration residuals come from models trained on 4/5 of the
    rows while the point model sees 100%, intervals are slightly conservative,
    and that mismatch is largest on small external CSVs (see
    ``calibration_fit_fraction`` in the summary).

    A candidate is only ``passes``-ed when its quantile stratum is
    exchangeable with its applicability-domain regime: a finite fallback
    quantile borrowed from in-distribution residuals is reported as
    ``uncalibrated`` instead of as a coverage guarantee.

    With ``clip_nonnegative`` (the default) interval lower bounds are clipped at
    0 eV after ``uncertainty.interval_bounds``; every experimental band gap is
    non-negative, so this preserves coverage while tightening intervals.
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
    folds = _calibration_folds(keys, seed)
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
        quantile, source, calibrated = uncertainty.calibration_support(
            calibration, regime, train_count
        )
        if math.isfinite(quantile):
            lower_array, upper_array = uncertainty.interval_bounds(
                np.asarray([prediction]), quantile
            )
            lower, upper = float(lower_array[0]), float(upper_array[0])
        else:
            # A stratum too small for a finite-sample quantile yields an
            # infinite window; fabricating a finite one would be the false
            # guarantee this function exists to prevent.
            lower, upper = -math.inf, math.inf
        if clip_nonnegative:
            # Experimental gaps are non-negative, so clipping the lower edge
            # cannot drop mass that any real target could occupy.
            lower = max(0.0, lower)
        point_in = bool(low <= prediction <= high)
        interval_in = bool(low <= lower and upper <= high)
        excluded = _excluded(material, excluded_elements)
        passes = bool(not excluded and point_in and calibrated)
        label = _decision_label(excluded, calibrated, passes, interval_in)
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
                "calibrated": calibrated,
                "point_in_window": point_in,
                "interval_in_window": interval_in,
                "passes": passes,
                "decision": label if decision else None,
                "rank": None,
            }
        )

    passing = [row for row in rows if row["passes"]]
    passing.sort(key=_rank_key)
    for rank, row in enumerate(passing, start=1):
        row["rank"] = rank

    summary = {
        "model": model,
        "seed": seed,
        "alpha": alpha,
        "coverage": 1.0 - alpha,
        "candidates": len(rows),
        "excluded": sum(bool(row["excluded"]) for row in rows),
        "calibrated": sum(bool(row["calibrated"]) for row in rows),
        "uncalibrated": sum(not bool(row["calibrated"]) for row in rows),
        "point_in_window": sum(bool(row["point_in_window"]) for row in rows),
        "interval_in_window": sum(bool(row["interval_in_window"]) for row in rows),
        "passing": len(passing),
        "window_eV": [min_target, max_target],
        "exclude_elements": list(excluded_elements),
        "clip_nonnegative": bool(clip_nonnegative),
        "calibration_fit_fraction": float(
            np.mean([len(a) / len(train_materials) for a, _ in folds])
        ),
        "calibration": {
            "counts": calibration["counts"],
            "quantiles": calibration["quantiles"],
        },
        "regime_counts": {
            regime: sum(row["regime"] == regime for row in rows)
            for regime in uncertainty.REGIMES
        },
    }
    if decision:
        summary["decision"] = {
            name: sum(row["decision"] == name for row in rows) for name in DECISIONS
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
        "calibrated",
        "point_in_window",
        "interval_in_window",
        "passes",
        "decision",
        "rank",
    )
    results = directory / "screen_results.csv"
    with results.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})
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

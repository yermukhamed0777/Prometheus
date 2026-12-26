"""Applicability-domain tagging and conformal prediction intervals (Phase 3).

The module has no hidden state and is deterministic: calibration scores are
sorted, ``math.fsum`` is used for means, and the finite-sample conformal
quantile follows ``ceil((n + 1)(1 - alpha)) / n`` with an infinity guard when
the calibration set is too small to support the requested coverage.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from pymatgen.core import Composition
from threadpoolctl import threadpool_limits

from .chemistry import Material
from .experiment import SEED, grouped_folds, models

REGIMES = ("in_system", "unseen_chemsys", "unseen_element")
PROTOCOLS = ("composition", "system")
DEFAULT_EPS = 1e-3
DENSE_CHEMSYS_COUNT = 5
CALIBRATION_KEYS = (
    "all",
    "in_system",
    "in_system_dense",
    "in_system_sparse",
    "unseen",
    "unseen_chemsys",
    "unseen_element",
)


def atomic_numbers(material: Material) -> frozenset[int]:
    """Return the atomic numbers present in a material formula."""
    composition = Composition(material.formula, strict=True)
    return frozenset(int(element.Z) for element in composition.elements)


@dataclass(frozen=True)
class DomainClassifier:
    """Applicability-domain tagger fit on training formulas only."""

    systems: frozenset[str]
    elements: frozenset[int]
    system_counts: dict[str, int]

    @classmethod
    def fit(cls, materials: Iterable[Material]) -> "DomainClassifier":
        items = list(materials)
        if not items:
            raise ValueError("At least one training material is required")
        counts = Counter(material.system for material in items)
        elements = set()
        for material in items:
            elements.update(atomic_numbers(material))
        return cls(
            systems=frozenset(counts),
            elements=frozenset(elements),
            system_counts={key: counts[key] for key in sorted(counts)},
        )

    def train_chemsys_count(self, material: Material) -> int:
        return int(self.system_counts.get(material.system, 0))

    def regime(self, material: Material) -> str:
        if self.train_chemsys_count(material) > 0:
            return "in_system"
        if atomic_numbers(material) <= self.elements:
            return "unseen_chemsys"
        return "unseen_element"

    def tag(self, material: Material) -> dict[str, object]:
        count = self.train_chemsys_count(material)
        return {"regime": self.regime(material), "train_chemsys_count": count}


def conformal_quantile(residuals: Iterable[float], alpha: float) -> float:
    """Exact finite-sample split-conformal upper quantile.

    For calibration residuals ``|y - y_hat|`` of size ``n`` the requested
    rank is ``ceil((n + 1)(1 - alpha))``.  If the rank exceeds ``n`` the
    calibration set cannot support the requested coverage and ``inf`` is
    returned (the conservative infinity guard).
    """
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    values = sorted(abs(float(value)) for value in residuals)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Residuals must be finite")
    n = len(values)
    if n == 0:
        return math.inf
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return math.inf
    return float(values[rank - 1])


def _calibration_groups(
    residuals: Sequence[float],
    regimes: Sequence[str] | None,
    counts: Sequence[int] | None,
) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = {key: [] for key in CALIBRATION_KEYS}
    for index, value in enumerate(residuals):
        score = abs(float(value))
        groups["all"].append(score)
        if regimes is None:
            continue
        regime = regimes[index]
        if regime not in REGIMES:
            raise ValueError(f"Unknown applicability-domain regime: {regime}")
        groups[regime].append(score)
        if regime != "in_system":
            groups["unseen"].append(score)
            continue
        if counts is None:
            continue
        count = int(counts[index])
        if count >= DENSE_CHEMSYS_COUNT:
            groups["in_system_dense"].append(score)
        else:
            groups["in_system_sparse"].append(score)
    return groups


def calibrate_mondrian(
    residuals: Sequence[float],
    regimes: Sequence[str],
    alpha: float,
    counts: Sequence[int] | None = None,
) -> dict[str, object]:
    """Compute global and regime-stratified conformal quantiles.

    The returned mapping contains quantiles for the union stratum (``all``),
    each applicability-domain regime, and a pooled ``unseen`` stratum used as
    a finite-sample fallback when a specific unseen regime has too few
    calibration residuals to support ``alpha``.  When training-system counts
    are supplied, ``in_system`` residuals are additionally split into dense
    (``>= DENSE_CHEMSYS_COUNT``) and sparse strata.
    """
    if len(residuals) != len(regimes):
        raise ValueError("residuals and regimes must have the same length")
    if counts is not None and len(counts) != len(residuals):
        raise ValueError("counts must align with residuals")
    groups = _calibration_groups(residuals, regimes, counts)
    quantiles = {key: conformal_quantile(groups[key], alpha) for key in sorted(groups)}
    return {
        "alpha": float(alpha),
        "coverage": float(1.0 - alpha),
        "counts": {key: len(groups[key]) for key in sorted(groups)},
        "quantiles": quantiles,
    }


def quantile_for(
    calibration: dict[str, object],
    regime: str,
    train_chemsys_count: int | None = None,
) -> tuple[float, str]:
    """Select the most specific finite calibration quantile for a regime.

    Falls back from a dense/sparse ``in_system`` stratum to the broader
    ``in_system`` stratum, then to the pooled unseen stratum for extrapolative
    regimes, and finally to the global quantile.
    """
    if regime not in REGIMES:
        raise ValueError(f"Unknown applicability-domain regime: {regime}")
    quantiles = calibration["quantiles"]
    candidates: list[str] = []
    if regime == "in_system" and train_chemsys_count is not None:
        dense = int(train_chemsys_count) >= DENSE_CHEMSYS_COUNT
        candidates.append("in_system_dense" if dense else "in_system_sparse")
    candidates.append(regime)
    if regime != "in_system":
        candidates.append("unseen")
    candidates.append("all")
    for key in candidates:
        value = quantiles.get(key, math.inf)
        if math.isfinite(float(value)):
            return float(value), key
    return math.inf, "all"


def calibration_support(
    calibration: dict[str, object],
    regime: str,
    train_chemsys_count: int | None = None,
) -> tuple[float, str, bool]:
    """Return the selected quantile plus an exchangeability verdict for it.

    ``quantile_for`` deliberately falls back from a missing stratum to a
    broader one and always returns a finite number when the global stratum is
    finite.  That behaviour keeps the Phase 3 study bit-reproducible, but a
    finite fallback is not a coverage guarantee for chemistry the calibration
    set never saw.  This wrapper reports whether the *selected* stratum is
    exchangeable with ``regime``:

    * ``unseen_element``: only ``unseen_element`` residuals qualify; the pooled
      ``unseen`` and global ``all`` strata contain in-distribution chemistry.
    * ``unseen_chemsys``: ``unseen_chemsys`` or the pooled ``unseen`` qualify,
      never ``all``, which mixes in-system rows into the calibration set.
    * ``in_system``: every in-system stratum plus ``all`` qualify.

    ``supported`` also requires a finite quantile: an infinite window is an
    honest statement but cannot rank a candidate.
    """
    quantile, source = quantile_for(calibration, regime, train_chemsys_count)
    if regime == "unseen_element":
        supported = source == "unseen_element"
    elif regime == "unseen_chemsys":
        supported = source in {"unseen_chemsys", "unseen"}
    else:
        supported = source in {
            "in_system_dense",
            "in_system_sparse",
            "in_system",
            "all",
        }
    return float(quantile), source, bool(supported and math.isfinite(quantile))


def normalized_scores(
    y: Sequence[float],
    predicted: Sequence[float],
    sigma: Sequence[float],
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Return locally scaled nonconformity scores ``|y - y_hat| / (sigma + eps)``."""
    target = np.asarray(y, dtype=float)
    center = np.asarray(predicted, dtype=float)
    scale = np.asarray(sigma, dtype=float)
    if not (target.shape == center.shape == scale.shape):
        raise ValueError("y, predicted and sigma must share a shape")
    if target.ndim != 1 or target.size == 0:
        raise ValueError("inputs must be non-empty one-dimensional arrays")
    if eps <= 0:
        raise ValueError("eps must be positive")
    if not (np.all(np.isfinite(target)) and np.all(np.isfinite(center))):
        raise ValueError("y and predicted must be finite")
    if not np.all(np.isfinite(scale)) or np.any(scale < 0):
        raise ValueError("sigma must be finite and non-negative")
    return np.abs(target - center) / (scale + float(eps))


def interval_bounds(
    predicted: Sequence[float],
    quantile: float,
    sigma: Sequence[float] | None = None,
    eps: float = DEFAULT_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric conformal intervals, optionally locally scaled."""
    center = np.asarray(predicted, dtype=float)
    if center.ndim != 1 or center.size == 0:
        raise ValueError("predicted must be a non-empty one-dimensional array")
    if not np.isfinite(quantile) or quantile < 0:
        if math.isinf(quantile) and quantile > 0:
            half = np.full(center.shape, np.inf)
            return center - half, center + half
        raise ValueError("quantile must be finite and non-negative")
    if sigma is None:
        half = np.full(center.shape, float(quantile))
    else:
        scale = np.asarray(sigma, dtype=float)
        if scale.shape != center.shape:
            raise ValueError("sigma must align with predicted")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if not np.all(np.isfinite(scale)) or np.any(scale < 0):
            raise ValueError("sigma must be finite and non-negative")
        half = float(quantile) * (scale + float(eps))
    return center - half, center + half


def interval_metrics(
    lower: Sequence[float],
    upper: Sequence[float],
    y: Sequence[float],
) -> dict[str, object]:
    """Return empirical coverage and mean interval width for a set of intervals."""
    low = np.asarray(lower, dtype=float)
    high = np.asarray(upper, dtype=float)
    target = np.asarray(y, dtype=float)
    if not (low.shape == high.shape == target.shape) or target.ndim != 1:
        raise ValueError("lower, upper and y must be aligned one-dimensional arrays")
    if target.size == 0:
        raise ValueError("Cannot score an empty slice")
    if np.any(low > high):
        raise ValueError("lower bounds must not exceed upper bounds")
    covered = np.count_nonzero((low <= target) & (target <= high))
    widths = high - low
    return {
        "n": int(target.size),
        "coverage": float(covered) / float(target.size),
        "mean_width_eV": math.fsum(float(width) for width in widths) / float(target.size),
    }


def forest_spread(model, features: np.ndarray) -> np.ndarray:
    """Per-tree prediction standard deviation (population, ddof=0)."""
    estimators = getattr(model, "estimators_", None)
    if not estimators:
        raise TypeError("forest_spread requires a fitted random forest")
    matrix = np.asarray(features, dtype=float)
    per_tree = np.asarray([tree.predict(matrix) for tree in estimators], dtype=float)
    return np.std(per_tree, axis=0)


def evaluate_uncertainty(
    materials: Sequence[Material],
    y: Sequence[float],
    seed: int = SEED,
    names: Sequence[str] | None = None,
) -> dict[str, dict[str, object]]:
    """Out-of-fold predictions, domain tags and forest spread for both protocols.

    The protocol groups mirror ``experiment.evaluate``: ``composition`` groups
    by ``Material.key`` and ``system`` groups by ``Material.system``.  Domain
    tags are fit on each training fold alone, so held-out rows never influence
    the classifier.
    """
    target = np.asarray(y, dtype=float)
    if target.ndim != 1 or target.size == 0:
        raise ValueError("y must be a non-empty one-dimensional array")
    if len(materials) != target.size:
        raise ValueError("materials and y must align")
    available = models(seed)
    selected = tuple(available) if names is None else tuple(names)
    if not selected:
        raise ValueError("At least one model is required")
    if len(set(selected)) != len(selected):
        raise ValueError("Model names must be unique")
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"Unknown model(s): {', '.join(unknown)}")

    features = np.asarray([material.features for material in materials], dtype=float)
    keys = np.asarray([material.key for material in materials], dtype=object)
    systems = np.asarray([material.system for material in materials], dtype=object)

    results: dict[str, dict[str, object]] = {}
    with threadpool_limits(limits=1):
        for protocol in PROTOCOLS:
            groups = keys if protocol == "composition" else systems
            fold_ids = np.full(target.size, -1, dtype=int)
            regimes = np.empty(target.size, dtype=object)
            counts = np.zeros(target.size, dtype=int)
            predictions = {name: np.full(target.size, np.nan, dtype=float) for name in selected}
            sigma = np.full(target.size, np.nan, dtype=float) if "forest" in selected else None
            for fold, (train, test) in enumerate(grouped_folds(groups, seed)):
                fold_ids[test] = fold
                classifier = DomainClassifier.fit(materials[index] for index in train)
                for index in test:
                    tag = classifier.tag(materials[index])
                    regimes[index] = tag["regime"]
                    counts[index] = int(tag["train_chemsys_count"])
                fitted = models(seed)
                for name in selected:
                    model = fitted[name]
                    model.fit(features[train], target[train])
                    predictions[name][test] = model.predict(features[test])
                    if name == "forest":
                        sigma[test] = forest_spread(model, features[test])
            if np.any(fold_ids < 0):
                raise RuntimeError("Missing fold assignment")
            for name in selected:
                if not np.all(np.isfinite(predictions[name])):
                    raise RuntimeError(f"Missing or invalid held-out predictions: {name}")
            results[protocol] = {
                "folds": fold_ids,
                "seen": (counts > 0).astype(int),
                "predictions": predictions,
                "regimes": regimes,
                "train_chemsys_counts": counts,
                "forest_sigma": sigma,
            }
    return results

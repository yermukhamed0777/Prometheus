"""Structure-free descriptors. Every transformation is local to one formula."""

from dataclasses import dataclass

import numpy as np
from pymatgen.core import Composition

PROPERTIES = ("Z", "atomic_mass", "X", "group", "row")
FEATURES = (
    ["elements", "entropy"]
    + [f"{key}_{stat}" for key in PROPERTIES for stat in ("mean", "sd", "min", "max", "range")]
    + [f"fraction_Z{z}" for z in range(1, 119)]
)


@dataclass(frozen=True)
class Material:
    formula: str
    key: str
    system: str
    features: tuple[float, ...]


def describe(formula: str) -> Material:
    composition = Composition(formula, strict=True).fractional_composition
    elements = sorted(composition, key=lambda e: e.Z)
    fractions = np.array([composition[e] for e in elements]).round(10)
    if not elements or (fractions <= 0).any() or not np.isfinite(fractions).all():
        raise ValueError(f"Invalid fractions for {formula}")
    key = "|".join(f"{e.symbol}:{x:.10f}" for e, x in zip(elements, fractions))
    weights = fractions / fractions.sum()
    features = [float(len(elements)), -float(weights @ np.log(weights))]
    for field in PROPERTIES:
        values = np.array([float(getattr(e, field)) for e in elements])
        if not np.isfinite(values).all():
            raise ValueError(f"Missing {field} for {formula}")
        mean = weights @ values
        sd = np.sqrt(weights @ (values - mean) ** 2)
        features.extend([mean, sd, min(values), max(values), np.ptp(values)])
    vector = np.zeros(118)
    for element, weight in zip(elements, weights):
        vector[element.Z - 1] = weight
    return Material(
        formula, key, composition.chemical_system, tuple(features + vector.tolist())
    )

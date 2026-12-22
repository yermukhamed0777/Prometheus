"""Structure-free descriptors. Every transformation is local to one formula."""

from dataclasses import dataclass
import math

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
    fractions = [round(float(composition[e]), 10) for e in elements]
    if (
        not elements
        or any(x <= 0 for x in fractions)
        or not all(math.isfinite(x) for x in fractions)
    ):
        raise ValueError(f"Invalid fractions for {formula}")
    key = "|".join(f"{e.symbol}:{x:.10f}" for e, x in zip(elements, fractions))
    total = math.fsum(fractions)
    weights = [x / total for x in fractions]
    # fsum avoids BLAS kernel rounding differences between CPUs. Forest splits
    # amplify 1e-16 descriptor noise into ~1e-4 eV MAE shifts across runners.
    features = [float(len(elements)), -math.fsum(w * math.log(w) for w in weights)]
    for field in PROPERTIES:
        values = [float(getattr(e, field)) for e in elements]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Missing {field} for {formula}")
        mean = math.fsum(w * v for w, v in zip(weights, values))
        sd = math.sqrt(math.fsum(w * (v - mean) ** 2 for w, v in zip(weights, values)))
        low, high = min(values), max(values)
        features.extend([mean, sd, low, high, high - low])
    vector = [0.0] * 118
    for element, weight in zip(elements, weights):
        vector[element.Z - 1] = weight
    return Material(formula, key, composition.chemical_system, tuple(features + vector))

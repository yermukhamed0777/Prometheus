"""Phase 1C: extended leakage and generalization diagnostics.

These checks are read-only. They never remove rows, change labels or alter a
split. Where the Phase 0 audit asks "is the exact composition in the training
fold?", this module asks the next questions:

* Is a *near-duplicate* composition in the training fold? Distance is total
  variation on the 118-element fraction vector,
  ``TV(a, b) = 0.5 * sum_k |a_k - b_k|``, which lies in [0, 1].
* Is the test system a strict subset or strict superset of a training system?
  Formula-only descriptors cannot tell a solid solution from a related
  compound, and ``O-Si`` training data says little about a new element pair in
  ``O-Si-Ti`` even though the split calls it a new system.
* Which chemical systems contain contradictory labels?
* Which test rows contain an element with almost no training support?
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .experiment import FOLDS, SEED, grouped_folds

TV_DUPLICATE = 0.02
TV_CLOSE = 0.05
RARE_ELEMENT_ROWS = 10
CONFLICT_RANGE_EV = 1.0


def fractions(material):
    """Return the 118-element fraction vector of a Material."""
    vector = np.asarray(material.features[-118:], dtype=float)
    if vector.shape != (118,) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid fraction vector for {material.formula}")
    return vector


def tv_distance(a, b):
    """Total-variation distance between two normalised fraction vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Fraction vectors must have the same length")
    return float(0.5 * np.abs(a - b).sum())


def _element_mask(system):
    mask = 0
    for symbol in system.split("-"):
        if not symbol:
            raise ValueError(f"Invalid chemical system: {system!r}")
        mask |= 1 << _Z.index(symbol)
    return mask


def _z_index():
    # Build the symbol->Z table once from the same pymatgen data used elsewhere.
    from pymatgen.core import Element

    return [Element.from_Z(z).symbol for z in range(1, 119)]


_Z = _z_index()


def _subsystem_flags(train_masks, test_mask):
    """Whether a strict subset / strict superset of test_mask is in train_masks."""
    train_masks = set(train_masks)
    has_subset = False
    if len(train_masks):
        # Enumerate non-empty proper subsets of the test element set.
        elements = [1 << i for i in range(118) if test_mask & (1 << i)]
        for size in range(1, len(elements)):
            for combination in _combinations(elements, size):
                if sum(combination) in train_masks:
                    has_subset = True
                    break
            if has_subset:
                break
    has_superset = any(
        other != test_mask and (other & test_mask) == test_mask for other in train_masks
    )
    return has_subset, has_superset


def _combinations(items, size):
    if size == 0:
        yield ()
        return
    for i in range(len(items) - size + 1):
        for rest in _combinations(items[i + 1 :], size - 1):
            yield (items[i],) + rest


def near_duplicate_pairs(materials, y, threshold=TV_DUPLICATE):
    """Pairs of different compositions in the same system closer than threshold."""
    y = np.asarray(y, dtype=float)
    groups = {}
    for i, material in enumerate(materials):
        groups.setdefault(material.system, []).append(i)
    pairs = []
    for system, indices in groups.items():
        vectors = np.array([fractions(materials[i]) for i in indices])
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                if materials[indices[a]].key == materials[indices[b]].key:
                    continue
                distance = tv_distance(vectors[a], vectors[b])
                if distance <= threshold:
                    pairs.append(
                        {
                            "system": system,
                            "formulas": [
                                materials[indices[a]].formula,
                                materials[indices[b]].formula,
                            ],
                            "tv_distance": distance,
                            "gap_eV": [float(y[indices[a]]), float(y[indices[b]])],
                            "gap_difference_eV": float(abs(y[indices[a]] - y[indices[b]])),
                        }
                    )
    pairs.sort(key=lambda item: (item["tv_distance"], item["system"]))
    return pairs


def conflicting_systems(materials, y, min_range=CONFLICT_RANGE_EV):
    """Distinct compositions of one chemical system with widely different labels."""
    y = np.asarray(y, dtype=float)
    groups = {}
    for i, material in enumerate(materials):
        groups.setdefault(material.system, []).append(i)
    conflicts = []
    for system, indices in groups.items():
        keys = {materials[i].key for i in indices}
        if len(keys) < 2:
            continue
        gaps = y[indices]
        spread = float(gaps.max() - gaps.min())
        if spread >= min_range:
            conflicts.append(
                {
                    "system": system,
                    "rows": len(indices),
                    "unique_compositions": len(keys),
                    "min_gap_eV": float(gaps.min()),
                    "max_gap_eV": float(gaps.max()),
                    "range_eV": spread,
                    "mean_abs_deviation_eV": float(np.abs(gaps - gaps.mean()).mean()),
                }
            )
    conflicts.sort(key=lambda item: (-item["range_eV"], item["system"]))
    return conflicts


def _quantiles(values):
    values = np.asarray(values, dtype=float)
    return {
        "n": int(values.size),
        "min": float(values.min()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
    }


def _fold_neighbors(materials, y, protocol, groups, folds):
    x = np.array([fractions(m) for m in materials])
    systems = np.array([m.system for m in materials])
    nearest = []
    nearest_same_system = []
    nearest_different_system = []
    for train, test in folds:
        distances = 0.5 * cdist(x[test], x[train], metric="cityblock")
        best = distances.argmin(axis=1)
        nearest.append(distances[np.arange(len(test)), best])
        train_systems = systems[train]
        same = train_systems[best] == systems[test]
        nearest_same_system.append(same)
        different = np.where(same[:, None], np.inf, distances).min(axis=1)
        nearest_different_system.append(different)
    nearest = np.concatenate(nearest)
    same = np.concatenate(nearest_same_system)
    nearest_different_system = np.concatenate(nearest_different_system)
    finite = nearest_different_system[np.isfinite(nearest_different_system)]
    report = {
        "nearest_train_tv": _quantiles(nearest),
        "fraction_test_rows_within_duplicate": float((nearest <= TV_DUPLICATE).mean()),
        "fraction_test_rows_within_close": float((nearest <= TV_CLOSE).mean()),
        "fraction_nearest_train_shares_system": float(same.mean()),
        "rows_with_no_other_train_system": int((~same).sum()),
    }
    if finite.size:
        report["nearest_different_system_tv"] = _quantiles(finite)
        report["fraction_test_rows_close_to_other_system"] = float((finite <= TV_CLOSE).mean())
    else:
        report["nearest_different_system_tv"] = None
        report["fraction_test_rows_close_to_other_system"] = None
    return report


def _fold_subsystems(materials, protocol, groups, folds):
    systems = np.array([m.system for m in materials])
    masks = {s: _element_mask(s) for s in set(systems.tolist())}
    rows_with_subset = 0
    rows_with_superset = 0
    rows_with_neither = 0
    test_systems_with_subset = set()
    test_systems_with_superset = set()
    examples = []
    for train, test in folds:
        train_masks = {masks[s] for s in systems[train]}
        for system in set(systems[test].tolist()):
            test_mask = masks[system]
            has_subset, has_superset = _subsystem_flags(train_masks, test_mask)
            count = int((systems[test] == system).sum())
            if has_subset:
                rows_with_subset += count
                test_systems_with_subset.add(system)
            if has_superset:
                rows_with_superset += count
                test_systems_with_superset.add(system)
            if not has_subset and not has_superset:
                rows_with_neither += count
                if len(examples) < 10:
                    examples.append(system)
    rows = int(len(systems))
    return {
        "fraction_test_rows_with_strict_subset_in_train": rows_with_subset / rows,
        "fraction_test_rows_with_strict_superset_in_train": rows_with_superset / rows,
        "fraction_test_rows_with_neither": rows_with_neither / rows,
        "unique_test_systems_with_subset_in_train": len(test_systems_with_subset),
        "unique_test_systems_with_superset_in_train": len(test_systems_with_superset),
        "examples_without_related_train_system": examples,
    }


def _fold_rare_elements(materials, groups, folds):
    x = np.array([fractions(m) for m in materials])
    affected = 0
    element_rare_folds = {}
    for train, test in folds:
        support = (x[train] > 0).sum(axis=0)
        rare = np.flatnonzero(support < RARE_ELEMENT_ROWS)
        present = (x[test][:, rare] > 0).any(axis=1)
        affected += int(present.sum())
        for z in rare:
            element_rare_folds[int(z)] = element_rare_folds.get(int(z), 0) + 1
    rows = int(len(x))
    return {
        "rows_affected": affected,
        "fraction_rows_affected": affected / rows,
        "rare_threshold_rows": RARE_ELEMENT_ROWS,
        "elements_below_threshold_in_some_fold": len(element_rare_folds),
        "worst_elements": sorted(
            (
                {"Z": z, "symbol": _Z[z], "folds_below_threshold": n}
                for z, n in element_rare_folds.items()
            ),
            key=lambda item: (-item["folds_below_threshold"], item["Z"]),
        )[:10],
    }


def leakage_report(materials, y, seed=SEED):
    """All Phase 1C diagnostics, computed on both grouped protocols."""
    y = np.asarray(y, dtype=float)
    keys = np.array([m.key for m in materials])
    systems = np.array([m.system for m in materials])
    near = near_duplicate_pairs(materials, y)
    conflicts = conflicting_systems(materials, y)
    report = {
        "definitions": {
            "distance": "total variation on the 118-element fraction vector",
            "tv_duplicate_threshold": TV_DUPLICATE,
            "tv_close_threshold": TV_CLOSE,
            "conflict_range_eV": CONFLICT_RANGE_EV,
            "rare_element_training_rows": RARE_ELEMENT_ROWS,
        },
        "near_duplicate_pairs": {
            "count": len(near),
            "pairs": near[:20],
            "labels_conflict_over_1eV": int(
                sum(pair["gap_difference_eV"] > CONFLICT_RANGE_EV for pair in near)
            ),
        },
        "conflicting_systems": {
            "count": len(conflicts),
            "top": conflicts[:15],
        },
        "protocols": {},
    }
    for protocol, groups in (("composition", keys), ("system", systems)):
        folds = list(grouped_folds(groups, seed))
        report["protocols"][protocol] = {
            "folds": FOLDS,
            "nearest_train_neighbor": _fold_neighbors(materials, y, protocol, groups, folds),
            "subsystems": _fold_subsystems(materials, protocol, groups, folds),
            "rare_elements": _fold_rare_elements(materials, groups, folds),
        }
    return report

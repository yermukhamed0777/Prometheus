import math

import numpy as np

from prometheus_gap import leakage
from prometheus_gap.chemistry import describe


def test_tv_distance_known_values():
    a = leakage.fractions(describe("Si0.8Ge0.2"))
    b = leakage.fractions(describe("Si0.79Ge0.21"))
    assert math.isclose(leakage.tv_distance(a, b), 0.01, abs_tol=1e-12)
    assert math.isclose(leakage.tv_distance(a, a), 0.0, abs_tol=1e-12)
    # Same composition written differently has zero distance
    c = leakage.fractions(describe("Si0.8Ge0.2"))
    assert math.isclose(leakage.tv_distance(a, c), 0.0, abs_tol=1e-12)


def test_near_duplicate_pair_is_flagged_with_expected_distance():
    formulas = ["Si0.8Ge0.2", "Si0.79Ge0.21", "Si0.5Ge0.5"]
    materials = [describe(f) for f in formulas]
    y = np.array([1.0, 1.0, 0.5])
    pairs = leakage.near_duplicate_pairs(materials, y, threshold=0.02)
    assert len(pairs) == 1
    pair = pairs[0]
    assert set(pair["formulas"]) == {"Si0.8Ge0.2", "Si0.79Ge0.21"}
    assert math.isclose(pair["tv_distance"], 0.01, abs_tol=1e-12)
    assert math.isclose(pair["gap_difference_eV"], 0.0)
    # A stricter threshold excludes it
    assert leakage.near_duplicate_pairs(materials, y, threshold=0.005) == []


def test_equivalent_formula_spellings_are_not_reported_as_pairs():
    materials = [describe("Cu1.8S1"), describe("Cu9S5")]
    y = np.array([2.3, 0.0])
    assert leakage.near_duplicate_pairs(materials, y) == []


def test_conflicting_systems_reports_contradictory_compositions():
    materials = [
        describe("CuS"),
        describe("Cu2S"),
        describe("NaCl"),
        describe("KCl"),
    ]
    y = np.array([2.3, 0.0, 0.1, 0.11])
    conflicts = leakage.conflicting_systems(materials, y, min_range=1.0)
    assert len(conflicts) == 1
    copper = next(m.system for m in materials if "Cu" in m.formula)
    assert conflicts[0]["system"] == copper
    assert conflicts[0]["rows"] == 2
    assert conflicts[0]["unique_compositions"] == 2
    assert conflicts[0]["range_eV"] == 2.3
    # Distinct compositions in NaCl/KCl have too small a range
    assert all(item["range_eV"] >= 1.0 for item in conflicts)


def test_subsystem_flags():
    oxygen, silicon, titanium, sodium, chlorine = (
        leakage._element_mask(s) for s in ("O", "Si", "Ti", "Na", "Cl")
    )
    train = {oxygen | silicon, oxygen | titanium, silicon | titanium}
    test_tri = oxygen | silicon | titanium
    subset, superset = leakage._subsystem_flags(train, test_tri)
    assert subset and not superset
    subset, superset = leakage._subsystem_flags({test_tri, oxygen | silicon}, oxygen | silicon)
    assert not subset and superset
    subset, superset = leakage._subsystem_flags({sodium | chlorine}, test_tri)
    assert not subset and not superset
    # A single-element system cannot have a non-empty strict subset
    subset, superset = leakage._subsystem_flags({oxygen | silicon}, oxygen)
    assert not subset and superset


def test_leakage_report_on_small_synthetic_set():
    formulas = [
        "Si0.8Ge0.2",
        "Si0.79Ge0.21",
        "Si0.5Ge0.5",
        "Si0.2Ge0.8",
        "NaCl",
        "KCl",
        "LiCl",
        "NaBr",
        "KBr",
        "LiBr",
        "Cu1.8S1",
        "Cu9S5",
        "CuS",
        "Fe2O3",
        "Fe3O4",
        "FeO",
        "Al2O3",
        "Ga2O3",
        "In2O3",
        "O2",
    ]
    materials = [describe(f) for f in formulas]
    y = np.arange(len(formulas), dtype=float)
    report = leakage.leakage_report(materials, y)
    assert report["definitions"]["tv_duplicate_threshold"] == 0.02
    assert report["near_duplicate_pairs"]["count"] >= 1
    assert "protocols" in report
    for protocol in ("composition", "system"):
        entry = report["protocols"][protocol]
        assert (
            0.0 <= entry["nearest_train_neighbor"]["fraction_test_rows_within_duplicate"] <= 1.0
        )
        assert (
            0.0 <= entry["subsystems"]["fraction_test_rows_with_strict_subset_in_train"] <= 1.0
        )
        assert 0.0 <= entry["rare_elements"]["fraction_rows_affected"] <= 1.0
        assert entry["nearest_train_neighbor"]["nearest_train_tv"]["n"] == len(formulas)
        neighbor = entry["nearest_train_neighbor"]
        # The "no other train system" counter is the complement of the share of
        # rows whose nearest train neighbour is in the same system.
        assert neighbor["rows_with_no_other_train_system"] + round(
            neighbor["fraction_nearest_train_shares_system"] * len(formulas)
        ) == len(formulas)


def test_no_other_train_system_counts_the_complement():
    formulas = ["Si0.8Ge0.2", "Si0.79Ge0.21", "NaCl", "KCl", "LiF", "NaF"]
    materials = [describe(f) for f in formulas]
    y = np.arange(len(formulas), dtype=float)
    report = leakage.leakage_report(materials, y)
    for protocol, expected in (("composition", None), ("system", len(formulas))):
        neighbor = report["protocols"][protocol]["nearest_train_neighbor"]
        shares = round(neighbor["fraction_nearest_train_shares_system"] * len(formulas))
        assert neighbor["rows_with_no_other_train_system"] == len(formulas) - shares
        if expected is not None:
            # Grouping by chemical system puts every test row in an unseen
            # system, so no nearest train neighbour can share it.
            assert neighbor["fraction_nearest_train_shares_system"] == 0.0
            assert neighbor["rows_with_no_other_train_system"] == expected

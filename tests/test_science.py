import numpy as np
import pytest

from prometheus_gap.chemistry import FEATURES, describe
from prometheus_gap.experiment import audit, evaluate, grouped_folds, scores, summarize


@pytest.mark.parametrize(
    "left,right",
    [
        ("Cu1.8S1", "Cu9S5"),
        ("TeSe", "Se0.5Te0.5"),
        ("Ca(OH)2", "H4Ca2O4"),
        ("In1.5Cu0.5Se2.5", "In3CuSe5"),
    ],
)
def test_equivalent_compositions(left, right):
    a, b = describe(left), describe(right)
    assert a.key == b.key
    assert a.system == b.system
    assert a.features == b.features


def test_chemical_system_is_coarser_than_composition():
    a, b = describe("TiO2"), describe("Ti2O3")
    assert a.key != b.key
    assert a.system == b.system == "O-Ti"


def test_known_features():
    vector = describe("GaAs").features
    assert len(vector) == len(FEATURES)
    values = dict(zip(FEATURES, vector))
    assert values["Z_mean"] == 32
    assert values["Z_sd"] == 1
    assert values["entropy"] == pytest.approx(np.log(2))
    assert values["fraction_Z31"] == 0.5
    assert sum(vector[-118:]) == pytest.approx(1)


def test_element_validation():
    with pytest.raises(ValueError):
        describe("Xx3O")


def test_folds_are_disjoint_exhaustive_and_deterministic():
    groups = np.array(list("aabbcccdefghi"))
    assigned = []
    for (train, test), (_, repeat) in zip(grouped_folds(groups), grouped_folds(groups)):
        assert not set(groups[train]) & set(groups[test])
        assert np.array_equal(test, repeat)
        assigned.extend(test)
    assert sorted(assigned) == list(range(len(groups)))


def test_metrics():
    result = scores(np.array([0, 2]), np.array([0, 0]))
    assert result == pytest.approx({"mae_eV": 1, "rmse_eV": np.sqrt(2), "r2": -1})
    assert scores(np.zeros(3), np.ones(3))["r2"] is None


def test_end_to_end_with_artificial_labels():
    formulas = ["Cu1.8S", "Cu9S5", "NaCl", "SiO2", "SiO", "GaAs", "Si", "Ge", "NaBr", "MgO"]
    y = np.arange(len(formulas), dtype=float)
    materials = list(map(describe, formulas))
    assert audit(materials, y)["unique_compositions"] == 9
    output = evaluate(materials, y)
    assert not output["system"][1].any()
    for folds, _, pred in output.values():
        assert folds[0] == folds[1]
        for fold in range(5):
            assert np.all(pred["median"][folds == fold] == np.median(y[folds != fold]))
    report = summarize(output, y)
    assert report["composition"]["slices"]["positive"]["n"] == 9
    assert report["system"]["slices"]["zero"]["models"]["forest"]["r2"] is None

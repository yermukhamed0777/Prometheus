import math

import numpy as np
import pytest

from prometheus_gap import analysis


def test_weighting_definitions_sum_to_one():
    systems = np.array(["A", "B"] + ["C"] * 8)
    for scheme in analysis.WEIGHTINGS:
        w = analysis.weights(systems, scheme)
        assert math.isclose(w.sum(), 1.0, abs_tol=1e-12)
    w = analysis.weights(systems, "row")
    assert np.allclose(w, 0.1)
    w = analysis.weights(systems, "system_equal")
    assert math.isclose(w[0], 1 / 3)
    assert math.isclose(w[2], 1 / 24)
    assert np.allclose(w[2:], 1 / 24)
    # system-equal gives each system exactly one third of the total weight
    assert math.isclose(w[0] + w[1] + w[2:].sum(), 1.0)
    assert math.isclose(w[2:].sum(), 1 / 3)
    w = analysis.weights(systems, "inverse_log")
    assert math.isclose(w[0], w[1])
    assert np.allclose(w[2:], w[2])
    assert w[0] > w[2]  # singletons keep more per-row weight than the large system


def test_weighted_scores_manual_example():
    y = np.array([0.0, 10.0, 10.0, 10.0])
    pred = np.array([0.0, 2.0, 4.0, 6.0])
    systems = np.array(["A", "B", "C", "C"])
    w = analysis.weights(systems, "system_equal")
    out = analysis.weighted_scores(y, pred, w, systems)
    manual = (1 / 3) * 0 + (1 / 3) * 8 + (1 / 6) * 6 + (1 / 6) * 4
    assert math.isclose(out["mae_eV"], manual, abs_tol=1e-12)
    assert out["n"] == 4 and out["systems"] == 3
    assert out["r2"] is not None and out["r2"] < 1


def test_weighted_scores_rejects_bad_input():
    y = np.array([1.0, 2.0])
    pred = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        analysis.weights(np.array([]), "row")
    with pytest.raises(ValueError):
        analysis.weights(np.array(["A"]), "unknown")
    with pytest.raises(ValueError):
        analysis.weighted_scores(np.array([]), np.array([]), np.array([]))
    with pytest.raises(ValueError):
        analysis.weighted_scores(np.array([1.0, np.nan]), pred, np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        analysis.weighted_scores(y, pred, np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        analysis.weighted_scores(y, pred, np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        analysis.weighted_scores(y, pred, np.array([0.5, 0.5, 0.0]))


def test_constant_target_gives_null_r2():
    y = np.full(5, 2.0)
    pred = np.arange(5.0)
    out = analysis.weighted_scores(y, pred, np.ones(5))
    assert out["r2"] is None
    assert math.isclose(out["mae_eV"], 1.2)


def test_weighted_table_matches_manual_per_system_means():
    y = np.array([0.0, 4.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    pred = np.array([2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    systems = np.array(["A", "B", "C", "C", "C", "C", "C", "C"])
    mask = np.ones(8, dtype=bool)
    table = analysis.weighted_table(y, systems, {"m": pred}, mask)
    # system_equal MAE = mean of the three per-system MAEs
    expected = (2.0 + 2.0 + 10.0) / 3
    assert math.isclose(table["system_equal"]["m"]["mae_eV"], expected, abs_tol=1e-12)


def test_paired_delta_matches_direct_and_is_deterministic():
    rng = np.random.default_rng(7)
    n = 24
    systems = np.array(["S1"] * 4 + ["S2"] * 8 + ["S3"] * 12)
    y = rng.normal(2.0, 1.0, n)
    pred_comp = y + rng.normal(0.0, 0.3, n)
    pred_sys = y + rng.normal(0.2, 0.5, n)
    preds = {"composition": {"m": pred_comp}, "system": {"m": pred_sys}}
    mask = np.ones(n, dtype=bool)
    first = analysis.paired_delta(y, systems, preds, mask, n_boot=200, seed=11)
    second = analysis.paired_delta(y, systems, preds, mask, n_boot=200, seed=11)
    for scheme in analysis.WEIGHTINGS:
        w = analysis.weights(systems, scheme)
        mae_c = analysis.weighted_scores(y, pred_comp, w)["mae_eV"]
        mae_s = analysis.weighted_scores(y, pred_sys, w)["mae_eV"]
        point = first["schemes"][scheme]["m"]
        assert math.isclose(point["mae_composition"], mae_c, abs_tol=1e-12)
        assert math.isclose(point["mae_system"], mae_s, abs_tol=1e-12)
        assert math.isclose(point["delta_eV"], mae_s - mae_c, abs_tol=1e-12)
        assert math.isclose(point["relative_change"], (mae_s - mae_c) / mae_c, abs_tol=1e-12)
        low, high = point["ci95_delta_eV"]
        assert low <= point["delta_eV"] <= high
        assert point["ci95_delta_eV"] == second["schemes"][scheme]["m"]["ci95_delta_eV"]


def test_cluster_bootstrap_single_cluster_is_constant():
    weight = np.array([5.0])
    numer = {"a": np.array([2.0]), "b": np.array([1.0])}
    samples = analysis.bootstrap_ratio_samples(weight, numer, n_boot=50, seed=3)
    assert np.allclose(samples["a"], 2.0 / 5.0)
    assert np.allclose(samples["b"], 1.0 / 5.0)
    with pytest.raises(ValueError):
        analysis.bootstrap_ratio_samples(np.array([]), {"a": np.array([])}, 10, 1)


def test_cluster_bootstrap_resamples_whole_systems():
    # Two clusters with very different values: system equal weighting should
    # have a bootstrap interval that reflects cluster-level uncertainty.
    weight = np.array([1.0, 1.0])
    numer = {"a": np.array([0.0, 1.0])}
    samples = analysis.bootstrap_ratio_samples(weight, numer, n_boot=500, seed=5)
    assert set(np.round(samples["a"], 6)) <= {0.0, 0.5, 1.0}


def test_negative_predictions_and_system_statistics():
    y = np.array([1.0, 1.0, 1.0, 1.0])
    preds = {"a": np.array([-1.0, -0.5, 0.2, 0.3]), "b": np.array([1.0, 1.0, 1.0, 1.0])}
    neg = analysis.negative_predictions(y, preds)
    assert neg["a"]["count"] == 2
    assert math.isclose(neg["a"]["min_eV"], -1.0)
    assert math.isclose(neg["a"]["mean_magnitude_eV"], 0.75)
    assert neg["b"]["count"] == 0
    stats = analysis.system_statistics(np.array(["A", "A", "B", "C", "C", "C", "C"]))
    assert stats["rows"] == 7 and stats["systems"] == 3
    assert stats["size_histogram"] == {"1": 1, "2": 1, "4": 1}
    assert stats["top_systems"][0] == {"system": "C", "rows": 4}
    assert math.isclose(stats["fraction_rows_singleton"], 1 / 7)
    assert math.isclose(stats["fraction_rows_size_ge_5"], 0.0)
    assert analysis.rank_models({"b": 0.2, "a": 0.1, "c": 0.2}) == ["a", "b", "c"]

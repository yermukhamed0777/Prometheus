import math

import numpy as np
import pytest

from prometheus_gap.chemistry import describe
from prometheus_gap.experiment import grouped_folds, models
from prometheus_gap.uncertainty import (
    DomainClassifier,
    calibrate_mondrian,
    conformal_quantile,
    interval_bounds,
    interval_metrics,
    normalized_scores,
)


def test_domain_classifier_fit_ignores_held_out_and_tags_regimes():
    train = [describe(formula) for formula in ("Si", "Ge", "MgO", "ZnO")]
    tagger = DomainClassifier.fit(train)
    assert tagger.regime(describe("Si")) == "in_system"
    assert tagger.regime(describe("MgZnO")) == "unseen_chemsys"
    assert tagger.regime(describe("BN")) == "unseen_element"
    assert tagger.train_chemsys_count(describe("Si")) == 1
    assert tagger.train_chemsys_count(describe("AlN")) == 0
    assert tagger.tag(describe("MgZnO")) == {
        "regime": "unseen_chemsys",
        "train_chemsys_count": 0,
    }
    with pytest.raises(ValueError, match="At least one training material"):
        DomainClassifier.fit([])


def test_conformal_quantile_and_infinite_guard():
    assert conformal_quantile([], 0.1) == math.inf
    assert conformal_quantile([1.0, 2.0, 3.0], 0.5) == pytest.approx(2.0)
    assert conformal_quantile([0, 1, 2, 3, 4], 0.2) == pytest.approx(4.0)
    with pytest.raises(ValueError, match="alpha"):
        conformal_quantile([1.0], 1.0)


def test_mondrian_and_local_scaling():
    residuals = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0]
    regimes = ["in_system"] * 4 + ["unseen_chemsys"] * 2
    bundles = calibrate_mondrian(residuals, regimes, alpha=0.2)
    assert bundles["quantiles"]["in_system"] == pytest.approx(4.0)
    assert bundles["quantiles"]["unseen_chemsys"] == pytest.approx(math.inf)
    assert bundles["counts"]["unseen"] == 2

    y = np.array([1.0, 2.0, 4.0])
    pred = np.array([1.0, 1.0, 1.0])
    sigma = np.array([1.0, 2.0, 4.0])
    scores = normalized_scores(y, pred, sigma, eps=0.5)
    assert scores == pytest.approx([0.0, 0.4, 4.0 / 6.0])
    lower, upper = interval_bounds(pred, 2.0, sigma, eps=0.5)
    assert lower == pytest.approx([-2.0, -4.0, -8.0])
    assert upper == pytest.approx([4.0, 6.0, 10.0])


def test_interval_metrics():
    metrics = interval_metrics([0, 0], [2, 4], [2, 5])
    assert metrics["coverage"] == pytest.approx(0.5)
    assert metrics["mean_width_eV"] == pytest.approx(3.0)
    assert metrics["n"] == 2


def test_model_set_stays_deterministic():
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    first = list(grouped_folds(groups, seed=7))
    second = list(grouped_folds(groups, seed=7))
    assert len(first) == len(second) == 5
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, second))
    assert set(models()) >= {"median", "forest", "mlp", "hurdle"}

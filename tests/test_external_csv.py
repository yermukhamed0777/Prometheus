import json

import numpy as np
import pytest

from prometheus_gap.chemistry import describe
from prometheus_gap.cli import main
from prometheus_gap.experiment import HurdleRegressor, evaluate
from prometheus_gap.mechanism import cardinality_report


def synthetic_csv(path):
    rows = ["formula,target"]
    for element, gap in (("Si", 1.1), ("Ge", 0.7), ("C", 5.5), ("BN", 4.0)):
        rows.append(f"{element},{gap}")
    for index in range(1, 17):
        x = index / 17
        formula = f"Si{1 - x:.6f}Ge{x:.6f}"
        gap = 0.7 + 0.5 * (1 - x)
        rows.append(f"{formula},{gap}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_external_csv_audit_cli(tmp_path, capsys):
    path = synthetic_csv(tmp_path / "external.csv")
    main(["audit", "--csv", str(path), "--formula-col", "formula", "--target-col", "target"])
    report = json.loads(capsys.readouterr().out)
    cardinality = report["cardinality"]
    assert set(cardinality) == {"1", "2-4", "5-15", ">15"}
    assert cardinality["1"]["n"] == 4
    assert cardinality["5-15"]["n"] == 0
    assert cardinality[">15"]["n"] == 16
    assert "leakage" in report


def test_external_csv_validation_errors(tmp_path, capsys):
    path = tmp_path / "bad.csv"
    path.write_text("formula,target\nSi,1.0\nXxO,2.0\n", encoding="utf-8")
    with pytest.raises(SystemExit) as raised:
        main(["audit", "--csv", str(path)])
    assert raised.value.code == 2
    assert "Invalid formula 'XxO' on line 3" in capsys.readouterr().err

    missing = tmp_path / "missing.csv"
    missing.write_text("name,value\nSi,1.0\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["audit", "--csv", str(missing)])
    assert "Missing column(s): formula, target" in capsys.readouterr().err


def test_singletons_have_no_in_system_training_neighbour():
    formulas = ["Si", "Ge", "C", "BN"]
    for index in range(1, 17):
        x = index / 17
        formulas.append(f"Si{1 - x:.6f}Ge{x:.6f}")
    y = np.array([1.1, 0.7, 5.5, 4.0] + [0.7 + 0.5 * (1 - i / 17) for i in range(1, 17)])
    materials = list(map(describe, formulas))
    systems = np.array([m.system for m in materials])
    output = evaluate(materials, y)
    for folds, _, _ in output.values():
        for index in (0, 1, 2, 3):
            same_fold = folds == folds[index]
            in_system = systems == systems[index]
            # The only same-fold, same-system row is the held-out singleton itself.
            assert int((same_fold & in_system).sum()) == 1
            training_rows = same_fold & in_system & (np.arange(len(y)) != index)
            assert int(training_rows.sum()) == 0
    assert not output["system"][1].any()


def test_held_out_targets_never_change_their_own_predictions():
    rng = np.random.default_rng(0)
    formulas = []
    for left, right in (("Si", "Ge"), ("Al", "Ga"), ("In", "As"), ("Cd", "Te"), ("Zn", "S")):
        formulas += [f"{left}{1 - x:.3f}{right}{x:.3f}" for x in np.arange(0.15, 0.95, 0.15)]
    y = rng.uniform(0.0, 2.0, len(formulas))
    y[::4] = 0.0
    materials = list(map(describe, formulas))
    baseline = evaluate(materials, y, seed=18012019)
    for protocol, (folds, _, predictions) in baseline.items():
        held_out = folds == 0
        tampered = y.copy()
        tampered[held_out] += 7.0
        changed = evaluate(materials, tampered, seed=18012019)[protocol][2]
        for model, values in predictions.items():
            # Validation targets of fold 0 were altered; fold-0 predictions for every
            # model (including scaler and hurdle stages) must be bit-identical.
            assert np.array_equal(values[held_out], changed[model][held_out]), (protocol, model)


def test_hurdle_stages_use_training_rows_only():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 4))
    y = np.where(x[:, 0] > 0.2, 1.0 + x[:, 0], 0.0)
    model = HurdleRegressor().fit(x, y)
    assert model.scaler_.mean_ == pytest.approx(x.mean(axis=0))
    assert model.scaler_.scale_ == pytest.approx(x.std(axis=0))
    assert model.scaler_.n_samples_seen_ == len(x)
    base = model.predict(x[:5])
    assert np.isfinite(base).all()
    assert np.allclose(model.predict(x[:5]), base)  # no state drift on repeated predict


def test_hurdle_handles_single_class_training_fold():
    x = np.arange(8, dtype=float).reshape(4, 2)
    model = HurdleRegressor().fit(x, np.zeros(4))
    assert model.classifier_ is None and model.regressor_ is None
    assert np.allclose(model.predict(x), 0.0)
    model = HurdleRegressor().fit(x, np.arange(1.0, 5.0))
    assert model.classifier_ is None and model.regressor_ is not None
    predicted = model.predict(x)
    assert predicted.min() > 0.5 and predicted.max() < 4.5


def test_cardinality_report_counts():
    systems = np.array(["A", "B", "B", "B", "C", "C", "C", "C", "C", "C"])
    y = np.array([1, 0, 1, 1, 2, 0, 0, 1, 1, 1])
    report = cardinality_report(systems, y)
    assert report["1"] == {"n": 1, "systems": 1, "row_fraction": 0.1, "zero_fraction": 0.0}
    assert report["2-4"]["n"] == 3 and report["2-4"]["zero_fraction"] == pytest.approx(1 / 3)
    assert report["5-15"]["systems"] == 1 and report["5-15"]["zero_fraction"] == pytest.approx(
        2 / 6
    )
    assert report[">15"]["n"] == 0

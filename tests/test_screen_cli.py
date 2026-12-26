import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from prometheus_gap import cli, dataset, uncertainty
from prometheus_gap.screen import (
    DECISIONS,
    _rank_key,
    load_candidates,
    normalize_excluded,
    screen_candidates,
)

TRAIN = [
    "Si",
    "Ge",
    "C",
    "Sn",
    "Pb",
    "GaAs",
    "GaP",
    "InP",
    "InAs",
    "AlP",
    "AlAs",
    "ZnS",
    "ZnSe",
    "CdS",
    "CdSe",
    "MgO",
    "ZnO",
    "CaO",
    "SrO",
    "BaO",
    "NaCl",
    "KCl",
    "LiF",
    "NaF",
    "KF",
]
CANDIDATES = ["Si", "MgZnO", "AlN", "BN"]


def _screen(**kwargs):
    defaults = dict(
        model="median",
        alpha=0.2,
        min_target=3.0,
        max_target=4.0,
        exclude_elements=["B"],
    )
    defaults.update(kwargs)
    return screen_candidates(
        TRAIN,
        np.linspace(0.5, 6.0, len(TRAIN)),
        CANDIDATES,
        **defaults,
    )


def test_load_candidates_and_validation(tmp_path):
    path = tmp_path / "candidates.csv"
    path.write_text("formula,note\nSi,ok\nMgZnO,ok\n", encoding="utf-8")
    assert load_candidates(path) == ["Si", "MgZnO"]

    with pytest.raises(ValueError, match="Missing column"):
        load_candidates(path, "composition")
    empty = tmp_path / "empty.csv"
    empty.write_text("formula\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no data rows"):
        load_candidates(empty)
    blank = tmp_path / "blank.csv"
    blank.write_text("formula,note\nSi,ok\n,missing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty formula"):
        load_candidates(blank)
    no_header = tmp_path / "no_header.csv"
    no_header.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no header"):
        load_candidates(no_header)


def test_normalize_excluded_canonicalizes_and_rejects():
    assert normalize_excluded(["o", "H", "O"]) == ("H", "O")
    assert normalize_excluded([]) == ()
    with pytest.raises(ValueError, match="Invalid element"):
        normalize_excluded(["Xx"])


def test_domain_regimes_windows_exclusions_and_ranking():
    rows, summary = _screen()
    by_formula = {row["formula"]: row for row in rows}

    assert by_formula["Si"]["regime"] == "in_system"
    assert by_formula["MgZnO"]["regime"] == "unseen_chemsys"
    assert by_formula["AlN"]["regime"] == "unseen_element"
    assert by_formula["BN"]["excluded"] is True
    assert by_formula["BN"]["passes"] is False
    assert by_formula["BN"]["rank"] is None

    assert by_formula["Si"]["point_in_window"] is True
    assert by_formula["Si"]["interval_in_window"] is False
    assert by_formula["AlN"]["point_in_window"] is True
    assert by_formula["AlN"]["interval_in_window"] is False

    narrow_rows, narrow = _screen(min_target=1.0, max_target=2.0)
    assert all(row["point_in_window"] is False for row in narrow_rows)
    assert all(row["passes"] is False for row in narrow_rows)
    assert narrow["passing"] == 0
    passing = sorted((row for row in rows if row["passes"]), key=lambda row: row["rank"])
    assert [row["rank"] for row in passing] == list(range(1, len(passing) + 1))
    # Decision-aware ordering: acceptance first, then interval centring, then
    # width, then formula.  A merely narrow interval cannot outrank a centred one.
    assert all(row["calibrated"] for row in passing)
    assert all(row["decision"] in {"accept", "ambiguous"} for row in passing)
    accept_flags = [row["decision"] == "accept" for row in passing]
    assert accept_flags == sorted(accept_flags, reverse=True)
    assert summary["decision"]["accept"] + summary["decision"]["ambiguous"] == len(passing)
    assert summary["decision"]["excluded"] == 1
    assert summary["uncalibrated"] == sum(not row["calibrated"] for row in rows)
    # Tie-breaking is deterministic, so a repeated run reproduces the ranking.
    repeat, _ = _screen()
    repeated = sorted((row for row in repeat if row["passes"]), key=lambda row: row["rank"])
    assert [(row["rank"], row["formula"]) for row in repeated] == [
        (row["rank"], row["formula"]) for row in passing
    ]
    assert all(row["formula"] != "BN" for row in passing)

    assert summary["candidates"] == len(CANDIDATES)
    assert summary["excluded"] == 1
    assert summary["passing"] == len(passing)
    assert summary["regime_counts"] == {
        "in_system": 1,
        "unseen_chemsys": 1,
        "unseen_element": 2,
    }
    assert summary["window_eV"] == [3.0, 4.0]


def test_screen_rejects_bad_arguments():
    y = np.linspace(0.5, 6.0, len(TRAIN))
    with pytest.raises(ValueError, match="alpha"):
        screen_candidates(TRAIN, y, CANDIDATES, alpha=0.0)
    with pytest.raises(ValueError, match="Unknown model"):
        screen_candidates(TRAIN, y, CANDIDATES, model="nope")
    with pytest.raises(ValueError, match="min-target"):
        screen_candidates(TRAIN, y, CANDIDATES, min_target=2, max_target=1)
    with pytest.raises(ValueError, match="At least one candidate"):
        screen_candidates(TRAIN, y, [])
    with pytest.raises(ValueError, match="Invalid element"):
        screen_candidates(TRAIN, y, CANDIDATES, exclude_elements=["Xx"])


def test_write_and_cli_are_deterministic(tmp_path):
    train = tmp_path / "train.csv"
    candidates = tmp_path / "candidates.csv"
    with train.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["formula", "target"])
        for formula, target in zip(TRAIN, np.linspace(0.5, 6.0, len(TRAIN))):
            writer.writerow([formula, f"{target:.6f}"])
    candidates.write_text("formula\n" + "\n".join(CANDIDATES) + "\n", encoding="utf-8")

    out = tmp_path / "out"
    argv = [
        "screen",
        "--train-csv",
        str(train),
        "--candidates-csv",
        str(candidates),
        "--model",
        "median",
        "--alpha",
        "0.2",
        "--min-target",
        "3.0",
        "--max-target",
        "4.0",
        "--exclude-elements",
        "B",
        "--out",
        str(out),
    ]
    cli.main(argv)
    first_csv = (out / "screen_results.csv").read_text(encoding="utf-8")
    first_summary = (out / "screen_summary.json").read_text(encoding="utf-8")
    cli.main(argv)
    assert (out / "screen_results.csv").read_text(encoding="utf-8") == first_csv
    assert (out / "screen_summary.json").read_text(encoding="utf-8") == first_summary

    parsed = list(csv.DictReader(first_csv.splitlines()))
    assert len(parsed) == len(CANDIDATES)
    assert parsed[0]["formula"] == "Si"
    summary = json.loads(first_summary)
    assert "environment" in summary
    assert summary["passing"] == 3


def test_screen_cli_defaults_to_pinned_dataset(tmp_path, monkeypatch, capsys):
    candidates = tmp_path / "candidates.csv"
    candidates.write_text("formula\n" + "\n".join(CANDIDATES) + "\n", encoding="utf-8")
    pinned = tmp_path / "pinned.csv"
    monkeypatch.setattr(dataset, "DEFAULT", pinned)
    loaded = []

    def fake_load(path):
        loaded.append(path)
        return TRAIN, np.linspace(0.5, 6.0, len(TRAIN))

    monkeypatch.setattr(dataset, "load", fake_load)

    out = tmp_path / "default"
    cli.main(
        ["screen", "--candidates-csv", str(candidates), "--model", "median", "--out", str(out)]
    )

    assert loaded == [pinned]
    assert (out / "screen_results.csv").is_file()
    assert (out / "screen_summary.json").is_file()
    assert "Screened 4 candidates" in capsys.readouterr().out


def test_module_entrypoint_prints_screen_help():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(root / "src"), env.get("PYTHONPATH")) if part
    )
    result = subprocess.run(
        [sys.executable, "-m", "prometheus_gap.cli", "screen", "--help"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--candidates-csv" in result.stdout
    assert "candidates" in result.stdout
    assert "--no-clip-nonnegative" in result.stdout


def _write_inputs(tmp_path, formulas=None, targets=None, candidates=None):
    formulas = TRAIN if formulas is None else formulas
    targets = np.linspace(0.5, 6.0, len(formulas)) if targets is None else targets
    train = tmp_path / "train.csv"
    candidate_csv = tmp_path / "candidates.csv"
    with train.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["formula", "target"])
        for formula, target in zip(formulas, targets, strict=True):
            writer.writerow([formula, f"{float(target):.6f}"])
    candidate_csv.write_text(
        "formula\n" + "\n".join(CANDIDATES if candidates is None else candidates) + "\n",
        encoding="utf-8",
    )
    return train, candidate_csv


def test_calibration_support_rejects_non_exchangeable_fallbacks():
    quantiles = {key: math.inf for key in uncertainty.CALIBRATION_KEYS}
    quantiles.update({"all": 3.0, "in_system": 1.5, "unseen": 2.639})
    calibration = {"counts": {}, "quantiles": quantiles}

    # FmSb-shaped case: the unseen_element stratum is empty, so quantile_for
    # borrows the pooled unseen quantile.  It is finite but not exchangeable.
    assert uncertainty.calibration_support(calibration, "unseen_element") == (
        2.639,
        "unseen",
        False,
    )

    quantiles["unseen_element"] = 4.2
    assert uncertainty.calibration_support(calibration, "unseen_element") == (
        4.2,
        "unseen_element",
        True,
    )

    quantiles["unseen_element"] = math.inf
    quantiles["unseen"] = math.inf
    assert uncertainty.calibration_support(calibration, "unseen_element") == (
        3.0,
        "all",
        False,
    )
    assert uncertainty.calibration_support(calibration, "unseen_chemsys") == (
        3.0,
        "all",
        False,
    )
    assert uncertainty.calibration_support(calibration, "in_system", 6) == (
        1.5,
        "in_system",
        True,
    )

    quantiles["in_system_dense"] = math.inf
    quantiles["in_system"] = math.inf
    assert uncertainty.calibration_support(calibration, "in_system", 6) == (
        3.0,
        "all",
        True,
    )


def test_unseen_element_candidate_is_uncalibrated():
    y = np.linspace(0.5, 6.0, len(TRAIN))
    # At alpha=0.05 the unseen_element calibration stratum is too small for a
    # finite quantile while the pooled unseen fallback stays finite.
    rows, summary = screen_candidates(TRAIN, y, ["FmSb"], model="median", alpha=0.05)
    row = rows[0]
    assert row["regime"] == "unseen_element"
    assert row["calibrated"] is False
    assert row["decision"] == "uncalibrated"
    assert row["passes"] is False
    assert row["rank"] is None
    assert row["quantile_source"] != "unseen_element"
    assert math.isfinite(row["lower_eV"]) and math.isfinite(row["upper_eV"])
    assert summary["passing"] == 0
    assert summary["uncalibrated"] == 1
    assert summary["decision"]["uncalibrated"] == 1


def test_small_calibration_cannot_rank_candidates():
    rows, summary = _screen(alpha=0.01)
    assert all(row["calibrated"] is False for row in rows)
    assert all(row["passes"] is False for row in rows)
    assert all(row["rank"] is None for row in rows)
    assert all(row["decision"] in {"uncalibrated", "excluded"} for row in rows)
    assert summary["passing"] == 0
    assert summary["uncalibrated"] == sum(not row["calibrated"] for row in rows)
    assert summary["decision"]["uncalibrated"] == sum(
        row["decision"] == "uncalibrated" for row in rows
    )
    assert summary["decision"]["excluded"] == summary["excluded"]


def test_nonnegative_clipping_sharpens_only_lower_bounds():
    # The median prediction is 0.5 eV while the 80% calibration residual is
    # 4.5 eV, so unclipped intervals extend below zero.
    y = np.array([0.5] * 18 + [5.0] * 7, dtype=float)
    clipped, _ = screen_candidates(TRAIN, y, CANDIDATES, model="median", alpha=0.2)
    unclipped, _ = screen_candidates(
        TRAIN, y, CANDIDATES, model="median", alpha=0.2, clip_nonnegative=False
    )
    assert all(row["lower_eV"] >= 0.0 for row in clipped)
    assert any(row["lower_eV"] < 0.0 for row in unclipped)
    for tight, loose in zip(clipped, unclipped, strict=True):
        assert tight["upper_eV"] == loose["upper_eV"]
        assert tight["lower_eV"] >= loose["lower_eV"]
        assert tight["width_eV"] == tight["upper_eV"] - tight["lower_eV"]
        assert tight["point_in_window"] == loose["point_in_window"]


def test_small_training_csv_calibrates_with_fewer_folds(tmp_path):
    three = ["Si", "MgO", "ZnS"]
    rows, summary = screen_candidates(
        three, np.array([1.1, 7.8, 3.6]), ["GaP"], model="median", alpha=0.2
    )
    assert len(rows) == 1
    assert summary["calibration_fit_fraction"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="At least two distinct compositions"):
        screen_candidates(["Si"], np.array([1.1]), ["GaP"], model="median")

    train, candidates = _write_inputs(
        tmp_path,
        formulas=three,
        targets=np.array([1.1, 7.8, 3.6]),
        candidates=["GaP"],
    )
    out = tmp_path / "three"
    cli.main(
        [
            "screen",
            "--train-csv",
            str(train),
            "--candidates-csv",
            str(candidates),
            "--model",
            "median",
            "--alpha",
            "0.2",
            "--out",
            str(out),
        ]
    )
    assert (out / "screen_results.csv").is_file()
    small_summary = json.loads((out / "screen_summary.json").read_text(encoding="utf-8"))
    assert small_summary["candidates"] == 1
    assert small_summary["calibration_fit_fraction"] == pytest.approx(2 / 3)


def test_ranking_prefers_centred_interval_over_narrow_one():
    centred = {
        "formula": "Centred",
        "decision": "accept",
        "prediction_eV": 2.0,
        "lower_eV": 1.0,
        "upper_eV": 3.0,
        "width_eV": 2.0,
    }
    narrow = {
        "formula": "Narrow",
        "decision": "accept",
        "prediction_eV": 1.9,
        "lower_eV": 1.85,
        "upper_eV": 1.93,
        "width_eV": 0.08,
    }
    ambiguous = {
        "formula": "Ambiguous",
        "decision": "ambiguous",
        "prediction_eV": 2.0,
        "lower_eV": 0.5,
        "upper_eV": 3.5,
        "width_eV": 3.0,
    }
    ordered = sorted([narrow, ambiguous, centred], key=_rank_key)
    # Acceptance beats ambiguity; among accepted rows the well-centred interval
    # wins even though its window is much wider than the off-centre narrow one.
    assert [row["formula"] for row in ordered] == ["Centred", "Narrow", "Ambiguous"]
    assert sorted([narrow, centred], key=_rank_key) == [centred, narrow]


def test_cli_reports_decisions_and_clipping(tmp_path):
    train, candidates = _write_inputs(
        tmp_path, targets=np.array([0.5] * 18 + [5.0] * 7, dtype=float)
    )
    args = [
        "screen",
        "--candidates-csv",
        str(candidates),
        "--train-csv",
        str(train),
        "--model",
        "median",
        "--alpha",
        "0.2",
        "--decision",
        "--out",
        str(tmp_path / "out"),
    ]
    cli.main(args)
    parsed = list(
        csv.DictReader((tmp_path / "out" / "screen_results.csv").open(encoding="utf-8"))
    )
    summary = json.loads((tmp_path / "out" / "screen_summary.json").read_text(encoding="utf-8"))
    assert all(row["decision"] for row in parsed)
    assert {row["decision"] for row in parsed} <= set(DECISIONS)
    assert set(summary["decision"]) == set(DECISIONS)
    assert summary["decision"]["uncalibrated"] == summary["uncalibrated"]
    assert summary["calibrated"] + summary["uncalibrated"] == summary["candidates"]
    assert all(float(row["lower_eV"]) >= 0.0 for row in parsed)
    assert json.dumps(summary, allow_nan=False)

    cli.main([*args, "--no-clip-nonnegative", "--no-decision", "--out", str(tmp_path / "raw")])
    raw = list(csv.DictReader((tmp_path / "raw" / "screen_results.csv").open(encoding="utf-8")))
    raw_summary = json.loads(
        (tmp_path / "raw" / "screen_summary.json").read_text(encoding="utf-8")
    )
    assert all(row["decision"] == "" for row in raw)
    assert "decision" not in raw_summary
    assert raw_summary["clip_nonnegative"] is False
    assert any(float(row["lower_eV"]) < 0.0 for row in raw)

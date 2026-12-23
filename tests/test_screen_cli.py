import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from prometheus_gap import cli, dataset
from prometheus_gap.screen import (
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
    assert [row["width_eV"] for row in passing] == sorted(row["width_eV"] for row in passing)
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

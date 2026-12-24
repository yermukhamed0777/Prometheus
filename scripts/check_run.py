"""Independently verify held-out assignments and pooled MAEs using the standard library."""

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def verify(folder: Path):
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with (folder / "predictions.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    n = report["audit"]["rows"]
    if len(rows) != 2 * n:
        raise ValueError("Unexpected number of predictions")
    targets = {}
    for protocol in ["composition", "system"]:
        group = [r for r in rows if r["protocol"] == protocol]
        if sorted(int(r["row"]) for r in group) != list(range(n)):
            raise ValueError("Missing or repeated held-out row")
        systems = defaultdict(set)
        by_formula = {}
        for r in group:
            pair = r["formula"], r["gap_eV"]
            if targets.setdefault(r["row"], pair) != pair:
                raise ValueError("Targets differ across protocols")
            systems[r["system"]].add(r["fold"])
            by_formula[r["formula"]] = r["fold"]
        if set(by_formula.values()) != {str(i) for i in range(report["fold_count"])}:
            raise ValueError("Invalid fold labels")
        for dup in report["audit"]["repeated_compositions"]:
            if len({by_formula[f] for f in dup["formulas"]}) != 1:
                raise ValueError("Equivalent formulas in multiple folds")
        overlap = [len(systems[r["system"]]) > 1 for r in group]
        if protocol == "system" and any(overlap):
            raise ValueError("Chemical system in multiple folds")
        if overlap != [bool(int(r["system_seen"])) for r in group]:
            raise ValueError("Inconsistent system overlap flags")
        if protocol == "composition":
            paired = {r["row"] for r, seen in zip(group, overlap) if seen}
        subsets = {
            "all": group,
            "zero": [r for r in group if float(r["gap_eV"]) == 0],
            "positive": [r for r in group if float(r["gap_eV"]) > 0],
            "seen_in_composition_split": [r for r in group if r["row"] in paired],
        }
        mae_count = 0
        for name, subset in subsets.items():
            reference = report["protocols"][protocol]["slices"][name]
            if len(subset) != reference["n"]:
                raise ValueError("Incorrect slice size")
            for model, metrics in reference["models"].items():
                mae = statistics.fmean(
                    abs(float(r["gap_eV"]) - float(r[model])) for r in subset
                )
                if not math.isclose(mae, metrics["mae_eV"], abs_tol=1e-12):
                    raise ValueError(f"Incorrect MAE for {protocol}/{name}/{model}")
                mae_count += 1
        print(
            f"{protocol}: verified {n:,} held-out rows, group assignments and {mae_count} MAEs"
        )


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/baseline"))

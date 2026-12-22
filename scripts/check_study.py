"""Independently verify the Phase 1 study from predictions.csv (standard library only).

Checks:
* row completeness per seed and protocol, fold labels and system/fold consistency;
* every weighted MAE, RMSE and R^2 in summary.json, recomputed from the CSV;
* paired ``system`` vs ``composition`` deltas on the matched rows;
* aggregate means against per-seed values and negative-prediction counts.
"""

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

WEIGHTINGS = ("row", "system_equal", "inverse_log")
MODELS = None  # derived from the predictions.csv header
SLICES = ("all", "positive", "zero", "seen_in_composition_split")
TOL = 1e-9


def weighted_metrics(rows, model, scheme, systems_count):
    sizes = systems_count
    total = 0.0
    for r in rows:
        size = sizes[r["system"]]
        if scheme == "row":
            w = 1.0
        elif scheme == "system_equal":
            w = 1.0 / (len(sizes) * size)
        else:
            w = 1.0 / math.log1p(size)
        total += w
        r.setdefault("_w", {})[scheme] = w
    mae = mse = 0.0
    mean = 0.0
    for r in rows:
        w = r["_w"][scheme] / total
        error = r["y"] - r["p"][model]
        mae += w * abs(error)
        mse += w * error * error
        mean += w * r["y"]
    spread = 0.0
    for r in rows:
        spread += (r["_w"][scheme] / total) * (r["y"] - mean) ** 2
    return mae, math.sqrt(mse), (1.0 - mse / spread if spread > 0 else None)


def close(a, b):
    return math.isclose(a, b, abs_tol=TOL, rel_tol=1e-12)


def verify(folder: Path):
    global MODELS
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with (folder / "predictions.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fixed = {"seed", "protocol", "row", "formula", "system", "fold", "system_seen", "gap_eV"}
    MODELS = tuple(name for name in rows[0] if name not in fixed)
    if not MODELS:
        raise ValueError("No model prediction columns found")
    seeds = report["seeds"]
    fold_count = report["fold_count"]
    n_rows = None
    by_key = defaultdict(list)
    for r in rows:
        row = {
            "row": int(r["row"]),
            "formula": r["formula"],
            "system": r["system"],
            "fold": int(r["fold"]),
            "seen": int(r["system_seen"]),
            "y": float(r["gap_eV"]),
            "p": {m: float(r[m]) for m in MODELS},
            "seed": int(r["seed"]),
            "protocol": r["protocol"],
        }
        by_key[(row["seed"], row["protocol"])].append(row)
    for seed in seeds:
        targets = None
        per_protocol = {}
        for protocol in ("composition", "system"):
            group = by_key[(seed, protocol)]
            if sorted(r["row"] for r in group) != list(range(len(group))):
                raise ValueError(f"Missing or repeated rows for seed {seed}/{protocol}")
            if n_rows is None:
                n_rows = len(group)
            if len(group) != n_rows:
                raise ValueError("Row count differs between seeds or protocols")
            if {r["fold"] for r in group} != set(range(fold_count)):
                raise ValueError("Invalid fold labels")
            systems = defaultdict(set)
            by_formula = defaultdict(set)
            for r in group:
                systems[r["system"]].add(r["fold"])
                by_formula[r["formula"]].add(r["fold"])
                if not all(math.isfinite(v) for v in r["p"].values()):
                    raise ValueError("Non-finite prediction")
            if protocol == "system" and any(len(v) > 1 for v in systems.values()):
                raise ValueError("Chemical system split across folds")
            seen = [len(systems[r["system"]]) > 1 for r in group]
            if seen != [bool(r["seen"]) for r in group]:
                raise ValueError("Inconsistent system_seen flags")
            signature = [
                (r["row"], r["formula"], r["system"], r["y"])
                for r in sorted(group, key=lambda x: x["row"])
            ]
            if targets is None:
                targets = signature
            elif targets != signature:
                raise ValueError("Rows differ across protocols")
            per_protocol[protocol] = group

        matched_rows = {r["row"] for r in per_protocol["composition"] if r["seen"]}
        slices = {
            "all": lambda r: True,
            "positive": lambda r: r["y"] > 0,
            "zero": lambda r: r["y"] == 0,
            "seen_in_composition_split": lambda r: r["row"] in matched_rows,
        }
        seed_report = next(entry for entry in report["per_seed"] if entry["seed"] == seed)
        checked = 0
        for protocol, group in per_protocol.items():
            for label, keep in slices.items():
                subset = [r for r in group if keep(r)]
                reference = seed_report["protocols"][protocol]["slices"][label]
                if len(subset) != reference["n"]:
                    raise ValueError(f"Slice size mismatch {seed}/{protocol}/{label}")
                sizes = Counter(r["system"] for r in subset)
                for scheme in WEIGHTINGS:
                    for model in MODELS:
                        mae, rmse, r2 = weighted_metrics(subset, model, scheme, sizes)
                        ref = reference["weightings"][scheme][model]
                        if not close(mae, ref["mae_eV"]) or not close(rmse, ref["rmse_eV"]):
                            raise ValueError(
                                f"Metric mismatch {seed}/{protocol}/{label}/{scheme}/{model}"
                            )
                        if r2 is None:
                            if ref["r2"] is not None:
                                raise ValueError("R2 should be null on a constant target")
                        elif not close(r2, ref["r2"]):
                            raise ValueError(
                                f"R2 mismatch {seed}/{protocol}/{label}/{scheme}/{model}"
                            )
                        checked += 1
            ref_neg = seed_report["protocols"][protocol]["negative_predictions"]["models"]
            for model in MODELS:
                if sum(1 for r in group if r["p"][model] < 0) != ref_neg[model]["count"]:
                    raise ValueError("Negative prediction count mismatch")

        for subset_name, keep in (
            ("matched", lambda r: r["row"] in matched_rows),
            ("positive", lambda r: r["row"] in matched_rows and r["y"] > 0),
        ):
            reference = seed_report["paired"][subset_name]
            group = [r for r in per_protocol["composition"] if keep(r)]
            group_sys = [r for r in per_protocol["system"] if keep(r)]
            if len(group) != reference["n"] or len(group_sys) != reference["n"]:
                raise ValueError("Paired row count mismatch")
            order = {r["row"]: r for r in group_sys}
            sizes = Counter(r["system"] for r in group)
            for scheme in WEIGHTINGS:
                for model in MODELS:
                    mae_c, _, _ = weighted_metrics(group, model, scheme, sizes)
                    mae_s, _, _ = weighted_metrics(
                        [order[r["row"]] for r in group], model, scheme, sizes
                    )
                    ref = reference["schemes"][scheme][model]
                    if not close(mae_c, ref["mae_composition"]) or not close(
                        mae_s, ref["mae_system"]
                    ):
                        raise ValueError(
                            f"Paired MAE mismatch {seed}/{subset_name}/{scheme}/{model}"
                        )
                    delta = mae_s - mae_c
                    if not close(delta, ref["delta_eV"]) or not close(
                        delta / mae_c, ref["relative_change"]
                    ):
                        raise ValueError(
                            f"Paired delta mismatch {seed}/{subset_name}/{scheme}/{model}"
                        )
                    lo, hi = ref["ci95_delta_eV"]
                    if not lo <= hi:
                        raise ValueError("Invalid confidence interval")
                    checked += 1
        print(
            f"seed {seed}: verified {n_rows:,} rows per protocol, {checked} weighted metrics and paired deltas"
        )

    aggregate = report["aggregate"]
    for protocol in ("composition", "system"):
        for label in SLICES:
            for scheme in WEIGHTINGS:
                for model in MODELS:
                    values = [
                        entry["protocols"][protocol]["slices"][label]["weightings"][scheme][
                            model
                        ]["mae_eV"]
                        for entry in report["per_seed"]
                    ]
                    ref = aggregate["protocols"][protocol]["slices"][label][scheme][model][
                        "mae_eV"
                    ]["mean"]
                    if not close(sum(values) / len(values), ref):
                        raise ValueError("Aggregate mean mismatch")
    print(f"aggregate: verified means over {len(seeds)} seeds")
    return len(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/phase1_multiseed")
    count = verify(folder)
    print(f"OK: {count:,} prediction rows")

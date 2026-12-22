"""Phase 1B: multi-seed chemical-system weighting study.

For each predeclared seed the same four fixed models run through both grouped
protocols, and the identical out-of-fold predictions are scored three ways
(``row``, ``system_equal``, ``inverse_log``) before a cluster bootstrap
compares the ``system`` protocol against ``composition`` on the rows that are
paired across both splits.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import analysis, dataset
from .chemistry import FEATURES, describe
from .experiment import FOLDS, evaluate
from .leakage import leakage_report

PAIRED_SLICES = ("matched", "positive")


def _seed_report(materials, y, systems, seed, n_boot, output=None):
    if output is None:
        output = evaluate(materials, y, seed)
    masks = analysis.slice_masks(y, output["composition"][1])
    predictions = {name: entry[2] for name, entry in output.items()}
    report = {
        "seed": seed,
        "protocols": {},
        "paired": {
            "matched": analysis.paired_delta(
                y,
                systems,
                predictions,
                masks["seen_in_composition_split"],
                n_boot=n_boot,
                return_samples=True,
            ),
            "positive": analysis.paired_delta(
                y,
                systems,
                predictions,
                masks["seen_in_composition_split"] & masks["positive"],
                n_boot=n_boot,
                return_samples=True,
            ),
        },
    }
    for protocol, (folds, seen, pred) in output.items():
        report["protocols"][protocol] = {
            "seen_system_rows": int(seen.sum()),
            "slices": {
                label: {
                    "n": int(mask.sum()),
                    "weightings": analysis.weighted_table(y, systems, pred, mask),
                }
                for label, mask in masks.items()
            },
            "negative_predictions": analysis.max_negative(y, pred),
        }
    return report, output, masks


def _aggregate_seed_reports(reports):
    models = list(reports[0]["protocols"]["composition"]["slices"]["all"]["weightings"]["row"])
    model_slices = list(reports[0]["protocols"]["composition"]["slices"])
    protocols = list(reports[0]["protocols"])
    mean_sd = {}

    def stats(values):
        values = [v for v in values if v is not None]
        if not values:
            return {"mean": None, "sd": None}
        return {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "n_seeds": len(values),
        }

    for protocol in protocols:
        mean_sd[protocol] = {"slices": {}}
        for label in model_slices:
            entry = {}
            for scheme in analysis.WEIGHTINGS:
                table = {}
                for model in models:
                    table[model] = {}
                    for metric in ("mae_eV", "rmse_eV", "r2"):
                        table[model][metric] = stats(
                            report["protocols"][protocol]["slices"][label]["weightings"][
                                scheme
                            ][model][metric]
                            for report in reports
                        )
                entry[scheme] = table
            mean_sd[protocol]["slices"][label] = entry

    paired = {}
    for subset in PAIRED_SLICES:
        paired[subset] = {
            "n_matched_per_seed": [report["paired"][subset]["n"] for report in reports],
            "schemes": {},
        }
        for scheme in analysis.WEIGHTINGS:
            table = {}
            for model in models:
                points = [
                    report["paired"][subset]["schemes"][scheme][model] for report in reports
                ]
                deltas = np.mean([p["samples_delta"] for p in points], axis=0)
                relatives = np.array([p["samples_relative"] for p in points])
                relatives = np.nanmean(relatives, axis=0)
                table[model] = {
                    "delta_mean_eV": float(np.mean([p["delta_eV"] for p in points])),
                    "delta_sd_eV": float(np.std([p["delta_eV"] for p in points], ddof=1)),
                    "relative_mean": float(np.mean([p["relative_change"] for p in points])),
                    "relative_sd": float(
                        np.std([p["relative_change"] for p in points], ddof=1)
                    ),
                    "mae_composition_mean": float(
                        np.mean([p["mae_composition"] for p in points])
                    ),
                    "mae_system_mean": float(np.mean([p["mae_system"] for p in points])),
                    "ci95_delta_eV": [
                        float(np.percentile(deltas, 2.5)),
                        float(np.percentile(deltas, 97.5)),
                    ],
                    "ci95_relative": [
                        float(np.percentile(relatives, 2.5)),
                        float(np.percentile(relatives, 97.5)),
                    ],
                    "per_seed_delta_eV": [p["delta_eV"] for p in points],
                    "per_seed_relative": [p["relative_change"] for p in points],
                }
            paired[subset]["schemes"][scheme] = table

    ranking = {
        "per_seed": [],
        "system_vs_composition_rank_changes": {
            scheme: {"all": 0, "positive": 0} for scheme in analysis.WEIGHTINGS
        },
        "row_vs_system_equal_rank_changes": {"composition": 0, "system": 0},
        "best_model_counts": {
            protocol: {scheme: {} for scheme in analysis.WEIGHTINGS} for protocol in protocols
        },
        "mean_mae_ranking": {},
    }
    for report in reports:
        entry = {"seed": report["seed"], "protocols": {}}
        for protocol in protocols:
            entry["protocols"][protocol] = {}
            for label in ("all", "positive"):
                entry["protocols"][protocol][label] = {}
                for scheme in analysis.WEIGHTINGS:
                    table = report["protocols"][protocol]["slices"][label]["weightings"][scheme]
                    order = analysis.rank_models({m: table[m]["mae_eV"] for m in models})
                    entry["protocols"][protocol][label][scheme] = order
                    if label == "all":
                        counts = ranking["best_model_counts"][protocol][scheme]
                        counts[order[0]] = counts.get(order[0], 0) + 1
        for scheme in analysis.WEIGHTINGS:
            for label in ("all", "positive"):
                if (
                    entry["protocols"]["composition"][label][scheme]
                    != entry["protocols"]["system"][label][scheme]
                ):
                    ranking["system_vs_composition_rank_changes"][scheme][label] += 1
        for protocol in protocols:
            row_order = entry["protocols"][protocol]["all"]["row"]
            equal_order = entry["protocols"][protocol]["all"]["system_equal"]
            if row_order != equal_order:
                ranking["row_vs_system_equal_rank_changes"][protocol] += 1
        ranking["per_seed"].append(entry)
    for protocol in protocols:
        ranking["mean_mae_ranking"][protocol] = {}
        for scheme in analysis.WEIGHTINGS:
            means = {
                model: mean_sd[protocol]["slices"]["all"][scheme][model]["mae_eV"]["mean"]
                for model in models
            }
            ranking["mean_mae_ranking"][protocol][scheme] = analysis.rank_models(means)

    negative = {}
    for protocol in protocols:
        negative[protocol] = {}
        for model in models:
            per_seed = [
                report["protocols"][protocol]["negative_predictions"]["models"][model]
                for report in reports
            ]
            negative[protocol][model] = {
                "count_total": int(sum(e["count"] for e in per_seed)),
                "rows_total": int(sum(e["rows"] for e in per_seed)),
                "fraction": float(
                    sum(e["count"] for e in per_seed) / sum(e["rows"] for e in per_seed)
                ),
                "min_eV": float(min(e["min_eV"] for e in per_seed)),
                "mean_magnitude_eV": float(
                    np.mean([e["mean_magnitude_eV"] for e in per_seed if e["count"]])
                )
                if any(e["count"] for e in per_seed)
                else 0.0,
                "per_seed_count": [e["count"] for e in per_seed],
            }
    return {"protocols": mean_sd, "paired": paired, "ranking": ranking, "negative": negative}


def _strip_samples(paired):
    for subset in paired.values():
        for table in subset["schemes"].values():
            for point in table.values():
                point.pop("samples_delta", None)
                point.pop("samples_relative", None)
    return paired


def _write_predictions(writer, seed, output, materials, y):
    for protocol, (folds, seen, predictions) in output.items():
        for i, material in enumerate(materials):
            writer.writerow(
                [
                    protocol,
                    seed,
                    i,
                    material.formula,
                    material.system,
                    folds[i],
                    int(seen[i]),
                    y[i],
                    *(v[i] for v in predictions.values()),
                ]
            )


def run_study(data_path, out, seeds, n_boot=analysis.N_BOOT, environment=None):
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")
    formulas, y = dataset.load(data_path)
    materials = list(map(describe, formulas))
    systems = np.array([m.system for m in materials])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        for index, seed in enumerate(seeds):
            report, output, masks = _seed_report(materials, y, systems, seed, n_boot)
            if index == 0:
                writer.writerow(
                    [
                        "protocol",
                        "seed",
                        "row",
                        "formula",
                        "system",
                        "fold",
                        "system_seen",
                        "gap_eV",
                        *output["composition"][2],
                    ]
                )
            _write_predictions(writer, seed, output, materials, y)
            print(f"seed {seed}: done", flush=True)
            reports.append(report)
    aggregate = _aggregate_seed_reports(reports)
    for report in reports:
        _strip_samples(report["paired"])
    summary = {
        "task": "matbench_expt_gap / Phase 1 chemical-system weighting study",
        "csv_sha256": dataset.CSV_SHA,
        "environment": environment or {},
        "seeds": list(seeds),
        "fold_count": FOLDS,
        "features": FEATURES,
        "weightings": list(analysis.WEIGHTINGS),
        "bootstrap": {"n_boot": n_boot, "cluster": "chemical_system"},
        "system_statistics": analysis.system_statistics(systems),
        "leakage": leakage_report(materials, y),
        "per_seed": reports,
        "aggregate": aggregate,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {out / 'summary.json'} and {out / 'predictions.csv'}")
    return summary

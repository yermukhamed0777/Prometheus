"""Run the data audit or a complete, inspectable CPU benchmark."""

import argparse
import csv
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import dataset
from .chemistry import FEATURES, describe
from .experiment import FOLDS, SEED, audit, evaluate, summarize


def environment():
    versions = {"python": platform.python_version()}
    for package in [
        "numpy",
        "scipy",
        "scikit-learn",
        "pymatgen",
        "pymatgen-core",
        "threadpoolctl",
    ]:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def run(path, out):
    formulas, y = dataset.load(path)
    materials = list(map(describe, formulas))
    output = evaluate(materials, y)
    report = {
        "task": "matbench_expt_gap / custom grouped CV",
        "csv_sha256": dataset.CSV_SHA,
        "environment": environment(),
        "seed": SEED,
        "fold_count": FOLDS,
        "features": FEATURES,
        "audit": audit(materials, y),
        "protocols": summarize(output, y),
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        for protocol, (folds, seen, predictions) in output.items():
            if protocol == "composition":
                writer.writerow(
                    [
                        "protocol",
                        "row",
                        "formula",
                        "system",
                        "fold",
                        "system_seen",
                        "gap_eV",
                        *predictions,
                    ]
                )
            for i, material in enumerate(materials):
                writer.writerow(
                    [
                        protocol,
                        i,
                        material.formula,
                        material.system,
                        folds[i],
                        int(seen[i]),
                        y[i],
                        *(v[i] for v in predictions.values()),
                    ]
                )
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Protocol      Model         MAE/eV   RMSE/eV      R2")
    for name, result in report["protocols"].items():
        for model, stats in result["slices"]["all"]["models"].items():
            print(
                f"{name:13} {model:12} {stats['mae_eV']:7.3f} {stats['rmse_eV']:9.3f} "
                f"{stats['r2']:7.3f}"
            )
    print(f"Saved {out / 'summary.json'} and {out / 'predictions.csv'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fetch = actions.add_parser("fetch", help="Download and verify experimental data")
    fetch.add_argument(
        "--mirror", action="store_true", help="Use pinned CSV instead of archive"
    )
    check = actions.add_parser("audit", help="Identify equivalent formulas and split overlap")
    train = actions.add_parser("run", help="Run both grouped evaluations")
    train.add_argument("--out", type=Path, default=Path("runs/baseline"))
    for sub in [fetch, check, train]:
        sub.add_argument("--data", type=Path, default=dataset.DEFAULT)
    args = parser.parse_args(argv)
    try:
        if args.action == "fetch":
            dataset.fetch(args.data, args.mirror)
            print(f"Verified {args.data}")
        elif args.action == "audit":
            formulas, y = dataset.load(args.data)
            print(json.dumps(audit(list(map(describe, formulas)), y), indent=2))
        else:
            run(args.data, args.out)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))

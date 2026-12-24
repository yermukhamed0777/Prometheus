"""Run the data audit or a complete, inspectable CPU benchmark."""

import argparse
import csv
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from . import analysis, dataset, mechanism, screen
from .chemistry import FEATURES, describe
from .experiment import FOLDS, SEED, audit, evaluate, summarize
from .leakage import leakage_report
from .study import run_study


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
    check.add_argument("--out", type=Path, default=None, help="Also write the audit JSON here")
    check.add_argument("--csv", type=Path, default=None, help="Audit an external CSV instead")
    check.add_argument("--formula-col", default="formula", help="Formula column in --csv")
    check.add_argument("--target-col", default="target", help="Target column in --csv")
    train = actions.add_parser("run", help="Run both grouped evaluations")
    train.add_argument("--out", type=Path, default=Path("runs/baseline"))
    study = actions.add_parser(
        "study", help="Phase 1: multi-seed weighting and cluster-bootstrap study"
    )
    study.add_argument("--out", type=Path, default=Path("runs/phase1_multiseed"))
    study.add_argument(
        "--seeds",
        type=int,
        default=len(analysis.STUDY_SEEDS),
        help=f"Use the first N predeclared seeds (max {len(analysis.STUDY_SEEDS)})",
    )
    study.add_argument("--n-boot", type=int, default=analysis.N_BOOT)
    sieve = actions.add_parser(
        "screen", help="Rank candidate formulas with regime-aware conformal windows"
    )
    sieve.add_argument(
        "--candidates-csv",
        dest="candidates",
        type=Path,
        required=True,
        help="Candidate formulas CSV",
    )
    sieve.add_argument(
        "--train-csv",
        dest="train",
        type=Path,
        default=None,
        help="Optional external training CSV",
    )
    sieve.add_argument("--formula-col", default="formula", help="Formula column in CSVs")
    sieve.add_argument("--target-col", default="target", help="Target column in --train CSV")
    sieve.add_argument("--model", default="forest", help="Base model name")
    sieve.add_argument("--alpha", type=float, default=0.10, help="Conformal miscoverage rate")
    sieve.add_argument("--min-target", type=float, default=None, help="Lower window bound (eV)")
    sieve.add_argument("--max-target", type=float, default=None, help="Upper window bound (eV)")
    sieve.add_argument(
        "--exclude-elements", nargs="*", default=[], help="Element symbols to exclude"
    )
    sieve.add_argument("--seed", type=int, default=SEED)
    sieve.add_argument(
        "--decision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit per-candidate decision labels (default: on)",
    )
    sieve.add_argument(
        "--clip-nonnegative",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clip interval lower bounds at 0 eV (default: on)",
    )
    sieve.add_argument("--out", type=Path, default=Path("runs/screening"))
    for sub in [fetch, check, train, study, sieve]:
        sub.add_argument("--data", type=Path, default=dataset.DEFAULT, help="Dataset CSV path")
    args = parser.parse_args(argv)
    try:
        if args.action == "fetch":
            dataset.fetch(args.data, args.mirror)
            print(f"Verified {args.data}")
        elif args.action == "audit":
            if args.csv is not None:
                formulas, y = dataset.load_csv(args.csv, args.formula_col, args.target_col)
                materials = []
                for index, formula in enumerate(formulas, start=2):
                    try:
                        materials.append(describe(formula))
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid formula {formula!r} on line {index}: {error}"
                        ) from error
            else:
                formulas, y = dataset.load(args.data)
                materials = list(map(describe, formulas))
            report = audit(materials, y)
            report["leakage"] = leakage_report(materials, y)
            report["cardinality"] = mechanism.cardinality_report(
                np.array([m.system for m in materials]), y
            )
            text = json.dumps(report, indent=2, allow_nan=False)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(text + "\n", encoding="utf-8")
            print(text)
        elif args.action == "study":
            if not 1 <= args.seeds <= len(analysis.STUDY_SEEDS):
                parser.error(f"--seeds must be between 1 and {len(analysis.STUDY_SEEDS)}")
            run_study(
                args.data,
                args.out,
                analysis.STUDY_SEEDS[: args.seeds],
                n_boot=args.n_boot,
                environment=environment(),
            )
        elif args.action == "screen":
            if args.train is not None:
                train_formulas, train_targets = dataset.load_csv(
                    args.train, args.formula_col, args.target_col
                )
            else:
                train_formulas, train_targets = dataset.load(args.data)
            candidates = screen.load_candidates(args.candidates, args.formula_col)
            rows, report = screen.screen_candidates(
                list(train_formulas),
                np.asarray(train_targets, dtype=float),
                candidates,
                model=args.model,
                alpha=args.alpha,
                min_target=args.min_target,
                max_target=args.max_target,
                exclude_elements=args.exclude_elements,
                clip_nonnegative=args.clip_nonnegative,
                decision=args.decision,
                seed=args.seed,
            )
            report["environment"] = environment()
            results, summary_path = screen.write_screen(rows, report, args.out)
            print(
                f"Screened {report['candidates']} candidates: "
                f"{report['passing']} passing, {report['excluded']} excluded, "
                f"{report['uncalibrated']} uncalibrated"
            )
            print(f"Saved {results} and {summary_path}")
        else:
            run(args.data, args.out)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

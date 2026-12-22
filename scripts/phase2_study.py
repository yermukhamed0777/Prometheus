"""Phase 2: neural + hurdle baselines and mechanism decomposition.

Runs the six predeclared models through both grouped protocols on the five
Phase 1 seeds, recomputes the matched positive-only paired penalty, and writes
the cardinality / leave-top-k / leverage decompositions from the held-out
predictions. No row-level predictions are written into ``docs/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from prometheus_gap import analysis, dataset, mechanism
from prometheus_gap.chemistry import describe
from prometheus_gap.experiment import FOLDS, evaluate

SEEDS = (18012019, 42, 101, 2024, 7777)
MODELS = ("median", "ridge", "forest", "boosting", "mlp", "hurdle")
PREDICTIONS_COLUMNS = (
    "protocol",
    "seed",
    "row",
    "formula",
    "system",
    "fold",
    "system_seen",
    "gap_eV",
    *MODELS,
)


def run(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    formulas, y = dataset.load(Path("data/matbench_expt_gap.csv"))
    materials = list(map(describe, formulas))
    systems = np.array([m.system for m in materials])
    reports = []
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=PREDICTIONS_COLUMNS)
        writer.writeheader()
        for seed in SEEDS:
            output = evaluate(materials, y, seed)
            masks = analysis.slice_masks(y, output["composition"][1])
            predictions = {name: entry[2] for name, entry in output.items()}
            selections = {
                "all": np.ones(len(y), dtype=bool),
                "positive": masks["positive"],
                "matched": masks["seen_in_composition_split"],
                "matched_positive": masks["seen_in_composition_split"] & masks["positive"],
            }
            report = {
                "seed": seed,
                "cardinality": {},
                "leave_top_k": {},
                "leverage": {},
                "paired": {},
            }
            for label, mask in selections.items():
                report["cardinality"][label] = mechanism.cardinality_stratification(
                    y[mask],
                    systems[mask],
                    {p: {m: v[m][mask] for m in MODELS} for p, v in predictions.items()},
                )
            mask = selections["matched_positive"]
            for model in MODELS:
                report["leave_top_k"][model] = mechanism.leave_top_k(
                    y,
                    systems,
                    predictions["composition"][model],
                    predictions["system"][model],
                    mask,
                    model,
                )
                report["leverage"][model] = mechanism.system_leverage(
                    y,
                    systems,
                    predictions["composition"][model],
                    predictions["system"][model],
                    mask,
                    model,
                )
                report["paired"] = analysis.paired_delta(
                    y,
                    systems,
                    predictions,
                    mask,
                )["schemes"]
            reports.append(report)
            for protocol in ("composition", "system"):
                folds, seen, pred = output[protocol]
                for row in range(len(y)):
                    writer.writerow(
                        {
                            "protocol": protocol,
                            "seed": seed,
                            "row": row,
                            "formula": formulas[row],
                            "system": systems[row],
                            "fold": int(folds[row]),
                            "system_seen": int(seen[row]),
                            "gap_eV": float(y[row]),
                            **{model: float(pred[model][row]) for model in MODELS},
                        }
                    )
            print(
                f"seed {seed}: paired positive delta "
                + ", ".join(
                    f"{m}={report['paired']['row'][m]['delta_eV']:.4f}" for m in MODELS
                ),
                flush=True,
            )
    (out / "mechanism.json").write_text(
        json.dumps(
            {"seeds": SEEDS, "models": MODELS, "fold_count": FOLDS, "reports": reports},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/phase2_mechanism"))

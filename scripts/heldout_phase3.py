"""Reproduce held-out interval coverage from the pinned experimental CSV."""

import csv
from pathlib import Path

import numpy as np

from prometheus_gap import dataset, uncertainty
from prometheus_gap.chemistry import describe
from prometheus_gap.holdout import intervals, partitions

SEEDS = (18012019, 42, 101, 2024, 7777)


def run(seed, output):
    formulas, y = dataset.load(dataset.DEFAULT)
    materials = [describe(f) for f in formulas]
    x = np.asarray([m.features for m in materials])
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{seed}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "seed",
                "protocol",
                "fold",
                "model",
                "scale",
                "mode",
                "alpha",
                "slice",
                "n",
                "covered",
                "width_sum_eV",
            )
        )
        for protocol in uncertainty.PROTOCOLS:
            groups = [m.system if protocol == "system" else m.key for m in materials]
            for fold, split in enumerate(partitions(groups, seed)):
                test = split[2]
                estimates = intervals(
                    materials, x, y, split, seed, ("forest", "mlp", "hurdle"), (0.1, 0.2)
                )
                for key, tags, lower, upper in estimates:
                    if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
                        raise ValueError("Unbounded interval in benchmark")
                    covered = (lower <= y[test]) & (y[test] <= upper)
                    for label in ("all", *uncertainty.REGIMES):
                        mask = np.ones(len(test), bool) if label == "all" else tags == label
                        if mask.any():
                            writer.writerow(
                                (
                                    seed,
                                    protocol,
                                    fold,
                                    *key,
                                    label,
                                    mask.sum(),
                                    covered[mask].sum(),
                                    (upper - lower)[mask].sum(),
                                )
                            )
                file.flush()
                print(seed, protocol, fold, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed, Path("runs/heldout_phase3"))

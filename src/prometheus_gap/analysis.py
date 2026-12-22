"""Phase 1 statistics on held-out predictions: weighting and cluster bootstrap.

Nothing here fits a model or changes a split. Every function takes the
out-of-fold predictions produced by :mod:`prometheus_gap.experiment` and
answers a question about how those predictions are scored.

Three weightings are defined for a row ``i`` in chemical system ``s`` with
``n_s`` rows in the evaluated slice and ``S`` systems in total:

``row``
    ``w_i = 1 / N``. The Phase 0 baseline; large systems dominate.
``system_equal``
    Every chemical system carries total weight ``1 / S``, so
    ``w_i = 1 / (S * n_s)``. Each system contributes equally to the score.
``inverse_log``
    ``w_i`` is proportional to ``1 / log(1 + n_s)``. A sensitivity check
    between the other two: singletons keep more weight than in
    ``system_equal`` but systems of size five and fifty are treated almost
    alike. If a finding survives this scheme it is not driven solely by
    singleton systems.
"""

from __future__ import annotations

import numpy as np

STUDY_SEEDS = (18012019, 42, 101, 2024, 7777)
WEIGHTINGS = ("row", "system_equal", "inverse_log")
SLICES = ("all", "positive", "zero", "seen_in_composition_split")
N_BOOT = 2000
BOOT_SEED = 20261222


def system_sizes(systems):
    """Return the number of rows in each row's chemical system."""
    systems = np.asarray(systems)
    if systems.ndim != 1:
        raise ValueError("systems must be one-dimensional")
    if systems.size == 0:
        raise ValueError("No rows to weight")
    _, inverse, counts = np.unique(systems, return_inverse=True, return_counts=True)
    return counts[inverse].astype(np.float64)


def weights(systems, scheme):
    """Per-row weights that sum to one. See module docstring."""
    if scheme not in WEIGHTINGS:
        raise ValueError(f"Unknown weighting: {scheme}")
    systems = np.asarray(systems)
    n = system_sizes(systems)
    if scheme == "row":
        w = np.ones_like(n)
    elif scheme == "system_equal":
        w = 1.0 / (len(np.unique(systems)) * n)
    else:
        w = 1.0 / np.log1p(n)
    return w / w.sum()


def weighted_scores(y, pred, w, systems=None):
    """Weighted MAE, RMSE and R^2. R^2 is None when the weighted target is constant.

    Raises on empty input, NaN/inf values, negative weights, a zero weight sum
    or normalised weights that do not sum to one.
    """
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    w = np.asarray(w, dtype=float)
    if y.size == 0 or y.shape != pred.shape or y.shape != w.shape:
        raise ValueError("Empty or mismatched arrays")
    if not (np.isfinite(y).all() and np.isfinite(pred).all() and np.isfinite(w).all()):
        raise ValueError("Non-finite target, prediction or weight")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be non-negative with a positive sum")
    w = w / w.sum()
    error = y - pred
    mae = float(w @ np.abs(error))
    mse = float(w @ error**2)
    centre = float(w @ y)
    spread = float(w @ (y - centre) ** 2)
    result = {
        "mae_eV": mae,
        "rmse_eV": float(np.sqrt(mse)),
        "r2": float(1.0 - mse / spread) if spread > 0 else None,
        "n": int(y.size),
    }
    if systems is not None:
        systems = np.asarray(systems)
        if systems.shape != y.shape:
            raise ValueError("systems must align with targets")
        result["systems"] = int(len(np.unique(systems)))
    return result


def slice_masks(y, matched):
    """Four predeclared slices. ``matched`` marks rows paired across protocols."""
    y = np.asarray(y, dtype=float)
    matched = np.asarray(matched, dtype=bool)
    if y.shape != matched.shape:
        raise ValueError("matched mask must align with targets")
    return {
        "all": np.ones(len(y), dtype=bool),
        "positive": y > 0,
        "zero": y == 0,
        "seen_in_composition_split": matched,
    }


def weighted_table(y, systems, predictions, mask):
    """Scores for each weighting and model on one row subset."""
    y = np.asarray(y, dtype=float)
    systems = np.asarray(systems)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("Empty slice")
    table = {}
    for scheme in WEIGHTINGS:
        w = weights(systems[mask], scheme)
        table[scheme] = {
            name: weighted_scores(y[mask], pred[mask], w, systems[mask])
            for name, pred in predictions.items()
        }
    return table


def cluster_error_sums(y, systems, predictions, mask):
    """Per-system row counts and summed absolute errors inside a slice."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise ValueError("Empty slice")
    systems = np.asarray(systems)[idx]
    y = np.asarray(y, dtype=float)[idx]
    clusters, inverse = np.unique(systems, return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    sums = {
        name: np.bincount(inverse, weights=np.abs(y - np.asarray(pred)[idx]))
        for name, pred in predictions.items()
    }
    return clusters, counts, sums


def _cluster_weights(counts, scheme):
    """Per-cluster total weight implied by a per-row weighting scheme."""
    counts = np.asarray(counts, dtype=float)
    if scheme == "row":
        return counts
    if scheme == "system_equal":
        return np.ones_like(counts)
    if scheme == "inverse_log":
        return counts / np.log1p(counts)
    raise ValueError(f"Unknown weighting: {scheme}")


def bootstrap_ratio_samples(cluster_weight, numerators, n_boot, seed):
    """Cluster-bootstrap samples of sum(numerator)/sum(weight).

    Clusters (chemical systems) are resampled with replacement, so every row
    of a sampled system moves together. Resampling at row level would treat
    correlated rows from one system as independent evidence.
    """
    numerators = {k: np.asarray(v, dtype=float) for k, v in numerators.items()}
    weight = np.asarray(cluster_weight, dtype=float)
    n_clusters = weight.size
    if n_clusters == 0:
        raise ValueError("No clusters to resample")
    if any(v.size != n_clusters for v in numerators.values()):
        raise ValueError("Numerators and weights must align with clusters")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    totals = weight[picks].sum(axis=1)
    return {k: v[picks].sum(axis=1) / totals for k, v in numerators.items()}


def paired_delta(
    y, systems, predictions, mask, n_boot=N_BOOT, seed=BOOT_SEED, return_samples=False
):
    """Compare the ``system`` protocol against ``composition`` on identical rows.

    Returns absolute delta in eV (system minus composition; positive means
    withholding whole systems makes the model worse) and relative change
    (delta divided by the composition MAE), each with a percentile 95%
    cluster-bootstrap interval. ``predictions`` must map protocol names to
    model->prediction mappings for the same rows.
    """
    y = np.asarray(y, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("Empty slice")
    _, counts, sums = cluster_error_sums(y, systems, predictions["composition"], mask)
    _, _, sums_sys = cluster_error_sums(y, systems, predictions["system"], mask)
    result = {"n": int(mask.sum()), "systems": int(counts.size), "schemes": {}}
    for scheme in WEIGHTINGS:
        weight = _cluster_weights(counts, scheme)
        comp_total = float(weight.sum())  # sum of per-row weights inside the slice
        table = {}
        for name in sums:
            point = {
                "mae_composition": float(weight @ (sums[name] / counts) / comp_total),
                "mae_system": float(weight @ (sums_sys[name] / counts) / comp_total),
            }
            point["delta_eV"] = point["mae_system"] - point["mae_composition"]
            point["relative_change"] = (
                point["delta_eV"] / point["mae_composition"]
                if point["mae_composition"] > 0
                else None
            )
            # Absolute-error numerators; the denominator is identical for both
            # protocols because the rows are the same.
            samples = bootstrap_ratio_samples(
                weight,
                {
                    "composition": weight * sums[name] / counts,
                    "system": weight * sums_sys[name] / counts,
                },
                n_boot,
                seed,
            )
            delta = samples["system"] - samples["composition"]
            point["ci95_delta_eV"] = [
                float(np.percentile(delta, 2.5)),
                float(np.percentile(delta, 97.5)),
            ]
            base = samples["composition"]
            relative = delta / np.where(base > 0, base, np.nan)
            if np.isfinite(relative).all():
                point["ci95_relative"] = [
                    float(np.percentile(relative, 2.5)),
                    float(np.percentile(relative, 97.5)),
                ]
            else:
                point["ci95_relative"] = None
            if return_samples:
                point["samples_delta"] = delta
                point["samples_relative"] = relative
            table[name] = point
        result["schemes"][scheme] = table
    return result


def negative_predictions(y, predictions):
    """Count physically invalid negative predictions per model."""
    y = np.asarray(y, dtype=float)
    output = {}
    for name, pred in predictions.items():
        pred = np.asarray(pred, dtype=float)
        if not np.isfinite(pred).all():
            raise ValueError(f"Non-finite predictions for {name}")
        below = pred[pred < 0]
        output[name] = {
            "count": int(below.size),
            "rows": int(pred.size),
            "fraction": float(below.size / pred.size),
            "min_eV": float(pred.min()),
            "mean_magnitude_eV": float(-below.mean()) if below.size else 0.0,
        }
    return output


def max_negative(y, predictions):
    """Combined negative-prediction summary across models."""
    per_model = negative_predictions(y, predictions)
    return {
        "models": per_model,
        "any_model_count": int(
            (np.column_stack([np.asarray(p) for p in predictions.values()]) < 0)
            .any(axis=1)
            .sum()
        ),
    }


def system_statistics(systems, top=15):
    """Describe how strongly the dataset over-represents some chemical systems."""
    systems = np.asarray(systems)
    names, counts = np.unique(systems, return_counts=True)
    order = np.lexsort((names, -counts))
    rows = counts.sum()
    histogram = {str(int(k)): int(v) for k, v in zip(*np.unique(counts, return_counts=True))}
    return {
        "rows": int(rows),
        "systems": int(names.size),
        "largest_size": int(counts.max()),
        "mean_rows_per_system": float(rows / names.size),
        "size_histogram": histogram,
        "top_systems": [{"system": str(names[i]), "rows": int(counts[i])} for i in order[:top]],
        "fraction_rows_singleton": float(counts[counts == 1].sum() / rows),
        "fraction_rows_size_ge_5": float(counts[counts >= 5].sum() / rows),
        "fraction_systems_singleton": float((counts == 1).mean()),
        "rows_in_largest_system": int(counts.max()),
    }


def rank_models(mae_by_model):
    """Order models by MAE, ties broken by name for reproducibility."""
    return [name for name, _ in sorted(mae_by_model.items(), key=lambda kv: (kv[1], kv[0]))]

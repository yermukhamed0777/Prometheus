"""Phase 2 mechanism decomposition on held-out predictions.

The Phase 1 study showed that the positive-only ``comp -> system`` penalty is
larger when rows are weighted equally (+31%) than when each chemical system is
weighted equally (+10%). These functions localise that gap:

* :func:`cardinality_stratification` splits rows by chemical-system size
  ``n_s`` and scores both protocols inside each bucket;
* :func:`leave_top_k` removes the largest systems one by one and records how
  the row- and system-weighted penalties collapse;
* :func:`system_leverage` attributes the row-weighted penalty to individual
  systems.

Nothing here fits a model, changes a fold, or looks at targets outside the
supplied out-of-fold predictions.
"""

from __future__ import annotations

import numpy as np

from . import analysis

BUCKETS = (("1", 1, 1), ("2-4", 2, 4), ("5-15", 5, 15), (">15", 16, None))


def system_size_map(systems):
    names, counts = np.unique(np.asarray(systems), return_counts=True)
    return dict(zip(names.tolist(), counts.tolist()))


def cardinality_report(systems, y=None):
    """Counts of systems and rows per ``n_s`` bucket (for any external CSV)."""
    systems = np.asarray(systems)
    y = np.asarray(y, dtype=float) if y is not None else None
    if systems.ndim != 1 or systems.size == 0:
        raise ValueError("systems must be a non-empty one-dimensional array")
    sizes = np.array([system_size_map(systems)[s] for s in systems])
    output = {}
    for label, low, high in BUCKETS:
        mask = (sizes >= low) & (sizes <= high if high is not None else True)
        entry = {
            "n": int(mask.sum()),
            "systems": int(len(np.unique(systems[mask]))) if mask.any() else 0,
            "row_fraction": float(mask.mean()),
        }
        if y is not None and mask.any():
            entry["zero_fraction"] = float((y[mask] == 0).mean())
        output[label] = entry
    return output


def cardinality_stratification(y, systems, predictions, max_buckets=True):
    """Per-bucket MAE under both protocols for each model.

    ``predictions`` maps protocol -> model -> out-of-fold predictions aligned
    with ``y`` and ``systems``. Rows are restricted to those present in the
    paired slices a caller selects before calling.
    """
    y = np.asarray(y, dtype=float)
    systems = np.asarray(systems)
    if y.shape != systems.shape or y.size == 0:
        raise ValueError("Targets and systems must align and be non-empty")
    if set(predictions) != {"composition", "system"}:
        raise ValueError("predictions must contain composition and system protocols")
    models = list(predictions["composition"])
    if list(predictions["system"]) != models:
        raise ValueError("Model sets differ between protocols")
    sizes = analysis.system_sizes(systems)
    output = {}
    for label, low, high in BUCKETS:
        mask = sizes >= low
        if high is not None:
            mask &= sizes <= high
        if not mask.any():
            continue
        table = {
            "n": int(mask.sum()),
            "systems": int(len(np.unique(systems[mask]))),
            "row_fraction": float(mask.mean()),
            "models": {},
        }
        for model in models:
            comp = float(np.mean(np.abs(y[mask] - predictions["composition"][model][mask])))
            sys = float(np.mean(np.abs(y[mask] - predictions["system"][model][mask])))
            table["models"][model] = {
                "mae_composition": comp,
                "mae_system": sys,
                "delta_eV": sys - comp,
            }
        output[label] = table
    return output


def _paired_mae_delta(y, systems, comp, sys, mask, scheme):
    """Weighted MAE delta (system minus composition) on one row subset."""
    sub_y = y[mask]
    sub_systems = systems[mask]
    w = analysis.weights(sub_systems, scheme)
    comp_mae = float(w @ np.abs(sub_y - comp[mask]))
    sys_mae = float(w @ np.abs(sub_y - sys[mask]))
    return comp_mae, sys_mae, sys_mae - comp_mae


def leave_top_k(y, systems, comp, sys, mask, model, max_k=25):
    """Remove the ``k`` largest systems in the slice and recompute penalties."""
    y = np.asarray(y, dtype=float)
    systems = np.asarray(systems)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("Empty slice")
    comp = np.asarray(comp, dtype=float)
    sys = np.asarray(sys, dtype=float)
    names, counts = np.unique(systems[mask], return_counts=True)
    order = np.lexsort((names, -counts))
    ranked = names[order]
    max_k = min(max_k, len(ranked) - 1)
    rows = []
    for k in range(max_k + 1):
        keep = mask & ~np.isin(systems, ranked[:k])
        if not keep.any():
            break
        entry = {
            "k": k,
            "systems_removed": k,
            "rows_removed": int(mask.sum() - keep.sum()),
            "rows_remaining": int(keep.sum()),
            "systems_remaining": int(len(np.unique(systems[keep]))),
        }
        for scheme in ("row", "system_equal"):
            c_mae, s_mae, delta = _paired_mae_delta(y, systems, comp, sys, keep, scheme)
            entry[scheme] = {
                "mae_composition": c_mae,
                "mae_system": s_mae,
                "delta_eV": delta,
                "relative_change": delta / c_mae if c_mae > 0 else None,
            }
        rows.append(entry)
    return {
        "model": model,
        "removed_systems": [
            {"system": str(name), "rows": int(count)}
            for name, count in zip(ranked[:max_k], counts[order][:max_k])
        ],
        "curve": rows,
    }


def system_leverage(y, systems, comp, sys, mask, model, scheme="row", top=15):
    """Attribute the weighted protocol penalty to individual chemical systems.

    For every system ``s`` the contribution to the weighted delta is its total
    weight times the mean absolute-error difference inside that system. Shares
    sum to one over all systems in the slice.
    """
    y = np.asarray(y, dtype=float)
    systems = np.asarray(systems)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("Empty slice")
    clusters, counts, sums_comp = analysis.cluster_error_sums(y, systems, {"p": comp}, mask)
    _, _, sums_sys = analysis.cluster_error_sums(y, systems, {"p": sys}, mask)
    cluster_weight = analysis._cluster_weights(counts, scheme)
    total_weight = float(cluster_weight.sum())
    contribution = cluster_weight * (sums_sys["p"] - sums_comp["p"]) / counts
    delta_by_cluster = contribution / total_weight
    total_delta = float(delta_by_cluster.sum())
    order = np.argsort(-np.abs(delta_by_cluster), kind="stable")
    rows = []
    for index in order[:top]:
        rows.append(
            {
                "system": str(clusters[index]),
                "n_s": int(counts[index]),
                "mae_composition": float(sums_comp["p"][index] / counts[index]),
                "mae_system": float(sums_sys["p"][index] / counts[index]),
                "delta_eV": float(delta_by_cluster[index]),
                "share_of_delta": float(delta_by_cluster[index] / total_delta)
                if total_delta != 0
                else None,
            }
        )
    return {
        "model": model,
        "scheme": scheme,
        "total_delta_eV": total_delta,
        "systems_in_slice": int(counts.size),
        "top": rows,
    }

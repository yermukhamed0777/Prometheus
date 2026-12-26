"""Three disjoint group partitions for split-conformal evaluation."""

import numpy as np
from threadpoolctl import threadpool_limits

from . import uncertainty as uq
from .experiment import grouped_folds, models


def partitions(groups, seed):
    """Hold out each outer fold once. Reserve one fifth of remaining groups."""
    groups = np.asarray(groups)
    for fold, (pool, test) in enumerate(grouped_folds(groups, seed)):
        fit, cal = next(grouped_folds(groups[pool], seed + fold + 1))
        yield pool[fit], pool[cal], test


def intervals(materials, x, y, split, seed, names, alphas):
    """Yield test intervals without reading any outer-test target."""
    fit, cal, test = split
    domain = uq.DomainClassifier.fit(materials[i] for i in fit)
    held = np.concatenate([cal, test])
    tags = [domain.tag(materials[i]) for i in held]
    regimes = np.array([tag["regime"] for tag in tags])
    counts = np.array([tag["train_chemsys_count"] for tag in tags])
    n = len(cal)
    for name in names:
        with threadpool_limits(limits=1):
            model = models(seed)[name].fit(x[fit], y[fit])
            pred = model.predict(x[held])
            scales = {"absolute": np.ones(len(held))}
            if name == "forest":
                scales["local"] = uq.forest_spread(model, x[held]) + uq.DEFAULT_EPS
        errors = np.abs(y[cal] - pred[:n])
        for method, scale in scales.items():
            for alpha in alphas:
                q = uq.calibrate_mondrian(errors / scale[:n], regimes[:n], alpha, counts[:n])
                pooled = np.full(len(test), q["quantiles"]["all"])
                specific = np.array(
                    [
                        uq.quantile_for(q, regime, int(count))[0]
                        for regime, count in zip(regimes[n:], counts[n:])
                    ]
                )
                for mode, radius in (("global", pooled), ("mondrian", specific)):
                    half = radius * scale[n:]
                    yield (
                        (name, method, mode, alpha),
                        regimes[n:],
                        pred[n:] - half,
                        pred[n:] + half,
                    )

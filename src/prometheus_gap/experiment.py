"""Fixed baselines and two predeclared, independently grouped evaluations."""

from collections import defaultdict

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 18012019
FOLDS = 5


class HurdleRegressor(RegressorMixin, BaseEstimator):
    """Two-stage baseline: metal/non-metal classifier, then a gap regressor.

    Stage one predicts ``y > 0``; stage two fits only on positive training
    targets. Both stages and the scaler are fit inside :meth:`fit` on the
    training fold alone, so no validation target touches preprocessing.
    """

    def __init__(self, seed=SEED):
        self.seed = seed

    def fit(self, x, y):
        y = np.asarray(y, dtype=float)
        positive = y > 0
        self.scaler_ = StandardScaler().fit(x)
        scaled = self.scaler_.transform(x)
        self.majority_ = bool(positive.mean() >= 0.5)
        self.classifier_ = None
        if positive.any() and not positive.all():
            self.classifier_ = LogisticRegression(max_iter=2000, class_weight="balanced")
            self.classifier_.fit(scaled, positive)
        self.regressor_ = None
        if positive.any():
            self.regressor_ = RandomForestRegressor(
                n_estimators=100, random_state=self.seed, n_jobs=1
            )
            self.regressor_.fit(scaled[positive], y[positive])
        return self

    def predict(self, x):
        scaled = self.scaler_.transform(x)
        if self.classifier_ is None:
            is_positive = np.full(len(scaled), self.majority_ and self.regressor_ is not None)
        else:
            is_positive = self.classifier_.predict(scaled).astype(bool)
        output = np.zeros(len(scaled), dtype=float)
        if self.regressor_ is not None and is_positive.any():
            output[is_positive] = self.regressor_.predict(scaled[is_positive])
        return output


def models(seed=SEED):
    return {
        "median": DummyRegressor(strategy="median"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "forest": RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1),
        "boosting": GradientBoostingRegressor(n_estimators=100, random_state=seed),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1e-4,
                learning_rate_init=1e-3,
                max_iter=300,
                tol=1e-4,
                random_state=seed,
            ),
        ),
        "hurdle": HurdleRegressor(seed=seed),
    }


def grouped_folds(groups, seed=SEED):
    groups = np.asarray(groups)
    cv = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for train, test in cv.split(groups, groups=groups):
        if set(groups[train]).intersection(groups[test]):
            raise RuntimeError("Train/test group overlap")
        yield train, test


def audit(materials, y):
    # Reconstruct the reference row split solely to measure overlap.
    fold_id = np.empty(len(y), dtype=int)
    cv = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, test) in enumerate(cv.split(y)):
        fold_id[test] = fold
    buckets = defaultdict(list)
    for i, material in enumerate(materials):
        buckets[material.key].append(i)
    duplicates = []
    for indices in buckets.values():
        if len(indices) > 1:
            duplicates.append(
                {
                    "formulas": [materials[i].formula for i in indices],
                    "gap_eV": y[indices].tolist(),
                    "row_folds": fold_id[indices].tolist(),
                }
            )
    return {
        "rows": len(y),
        "zero_gap": int((y == 0).sum()),
        "unique_compositions": len(buckets),
        "systems": len({m.system for m in materials}),
        "repeated_compositions": duplicates,
    }


def scores(y, pred):
    return {
        "mae_eV": float(mean_absolute_error(y, pred)),
        "rmse_eV": float(root_mean_squared_error(y, pred)),
        "r2": float(r2_score(y, pred)) if np.ptp(y) > 0 else None,
    }


def evaluate(materials, y, seed=SEED):
    x = np.array([m.features for m in materials])
    keys = np.array([m.key for m in materials])
    systems = np.array([m.system for m in materials])
    output = {}
    for protocol, groups in (("composition", keys), ("system", systems)):
        folds = np.full(len(y), -1)
        seen = np.zeros(len(y), dtype=bool)
        predictions = {name: np.full(len(y), np.nan) for name in models(seed)}
        for fold, (train, test) in enumerate(grouped_folds(groups, seed)):
            if np.intersect1d(keys[train], keys[test]).size or (folds[test] >= 0).any():
                raise RuntimeError("Composition overlap or repeated test row")
            folds[test] = fold
            seen[test] = np.isin(systems[test], systems[train])
            with threadpool_limits(limits=1):
                for name, model in models(seed).items():
                    model.fit(x[train], y[train])
                    predictions[name][test] = model.predict(x[test])
        if (folds < 0).any() or not np.isfinite(list(predictions.values())).all():
            raise RuntimeError("Missing or invalid held-out predictions")
        output[protocol] = (folds, seen, predictions)
    return output


def summarize(output, y):
    # Fix this mask across both protocols so each comparison uses the same rows.
    masks = {
        "all": np.ones(len(y), dtype=bool),
        "positive": y > 0,
        "zero": y == 0,
        "seen_in_composition_split": output["composition"][1],
    }
    result = {}
    for protocol, (folds, seen, predictions) in output.items():
        result[protocol] = {
            "seen_system_rows": int(seen.sum()),
            "slices": {
                label: {
                    "n": int(mask.sum()),
                    "models": {k: scores(y[mask], v[mask]) for k, v in predictions.items()},
                }
                for label, mask in masks.items()
                if mask.any()
            },
            "folds": [
                {
                    "fold": fold,
                    "n": int((folds == fold).sum()),
                    "models": {
                        k: scores(y[folds == fold], v[folds == fold])
                        for k, v in predictions.items()
                    },
                }
                for fold in range(FOLDS)
            ],
        }
    return result

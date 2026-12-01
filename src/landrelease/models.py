# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Model registry.

Covers the five model families the paper evaluates - Logistic Regression, Random Forest,
XGBoost, the feedforward network and the graph network (unweighted and distance-weighted) -
behind one interface, plus the other gradient-boosting libraries as drop-in alternatives.

Every model is wrapped in a :class:`Model`, which owns the preprocessing as well as the
estimator. That matters for honesty of evaluation: the imputer, the scaler and the one-hot
encoder are fitted *inside* each cross-validation fold, so no statistic of the held-out
block ever reaches the training data. It also gives the graph models a way to receive the
point coordinates they need, which a plain scikit-learn pipeline has no channel for.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from landrelease.config import Config
from landrelease.features import UNKNOWN, FeatureSpec, feature_spec
from landrelease.nn import FNNClassifier, GCNClassifier

#: Model names, mapped to whether they need standardised inputs and point coordinates.
REGISTRY: dict[str, dict[str, Any]] = {
    "logistic_regression": {"scale": True, "coords": False},
    "random_forest": {"scale": False, "coords": False},
    "xgboost": {"scale": False, "coords": False},
    "lightgbm": {"scale": False, "coords": False},
    "catboost": {"scale": False, "coords": False},
    "fnn": {"scale": True, "coords": False},
    "gnn": {"scale": True, "coords": True},
    "gnn_weighted": {"scale": True, "coords": True},
}

#: Paper-comparable defaults, applied unless the config overrides them.
DEFAULTS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"max_iter": 2000, "class_weight": "balanced"},
    "random_forest": {"n_estimators": 500, "min_samples_leaf": 2, "class_weight": "balanced", "n_jobs": -1},
    "fnn": {"hidden": (64, 32), "dropout": 0.2, "lr": 1e-3, "epochs": 400, "patience": 50},
    "gnn": {"gcn_layers": 2, "epochs": 400, "patience": 50},
    "gnn_weighted": {"gcn_layers": 2, "epochs": 400, "patience": 50},
}


def build_estimator(name: str, **kw: Any):
    """Instantiate a bare classifier by name (no preprocessing attached)."""
    if name == "random_forest":
        return RandomForestClassifier(**kw)
    if name == "logistic_regression":
        return LogisticRegression(**kw)
    if name == "fnn":
        return FNNClassifier(**kw)
    if name in {"gnn", "gnn_weighted"}:
        return GCNClassifier(**kw)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        kw.setdefault("verbosity", -1)
        return LGBMClassifier(**kw)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(**kw)
    if name == "catboost":
        from catboost import CatBoostClassifier

        kw.setdefault("verbose", False)
        return CatBoostClassifier(**kw)
    raise ValueError(f"Unknown model: {name}. Known models: {sorted(REGISTRY)}")


# Kept as the historical name of :func:`build_estimator`.
get_model = build_estimator


def build_preprocessor(spec: FeatureSpec, scale: bool) -> ColumnTransformer:
    """Median-impute (and optionally standardise) numerics; one-hot the categoricals.

    ``handle_unknown="ignore"`` matters here: a category present only in a held-out spatial
    block - a health-facility type or a controlling authority that occurs in one province -
    must not make prediction fail.
    """
    numeric_steps: list[tuple] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    transformers: list[tuple] = []
    if spec.numeric:
        transformers.append(("num", Pipeline(numeric_steps), list(spec.numeric)))
    if spec.categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value=UNKNOWN)),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                list(spec.categorical),
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


@dataclass
class Model:
    """A preprocessing transformer plus a classifier, sharing one fit/predict surface."""

    name: str
    estimator: Any
    spec: FeatureSpec
    preprocessor: ColumnTransformer
    requires_coords: bool = False

    classes_ = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y, coords: np.ndarray | None = None) -> Model:
        X = _as_frame(X, self.spec)
        matrix = self.preprocessor.fit_transform(X)
        if self.requires_coords:
            if coords is None:
                raise ValueError(f"model {self.name!r} requires point coordinates")
            self.estimator.fit(matrix, y, coords=np.asarray(coords, dtype="float64"))
        else:
            self.estimator.fit(matrix, y)
        return self

    def predict_proba(self, X: pd.DataFrame, coords: np.ndarray | None = None) -> np.ndarray:
        X = _as_frame(X, self.spec)
        matrix = self.preprocessor.transform(X)
        if self.requires_coords:
            if coords is None:
                raise ValueError(f"model {self.name!r} requires point coordinates")
            return self.estimator.predict_proba(matrix, coords=np.asarray(coords, dtype="float64"))
        return self.estimator.predict_proba(matrix)

    def predict(self, X: pd.DataFrame, coords: np.ndarray | None = None) -> np.ndarray:
        return (self.positive_proba(X, coords) >= 0.5).astype(int)

    def positive_proba(self, X: pd.DataFrame, coords: np.ndarray | None = None) -> np.ndarray:
        """Probability of the hazard class, located by class label rather than by position."""
        proba = self.predict_proba(X, coords)
        classes = list(getattr(self.estimator, "classes_", [0, 1]))
        index = classes.index(1) if 1 in classes else proba.shape[1] - 1
        return np.asarray(proba)[:, index]

    def encoded_feature_names(self) -> list[str]:
        """Column names after preprocessing (one-hot expanded), for importance reporting."""
        try:
            return [str(c) for c in self.preprocessor.get_feature_names_out()]
        except (AttributeError, NotFittedError, ValueError):  # not fitted, or an older sklearn
            return list(self.spec.columns)


def _as_frame(X, spec: FeatureSpec) -> pd.DataFrame:
    """Accept a DataFrame or an array, returning a frame with the spec's columns in order."""
    if isinstance(X, pd.DataFrame):
        missing = [c for c in spec.columns if c not in X.columns]
        if missing:
            raise KeyError(f"feature frame is missing columns: {missing}")
        return X[spec.columns]
    array = np.asarray(X)
    if array.shape[1] != len(spec.columns):
        raise ValueError(f"expected {len(spec.columns)} columns, got {array.shape[1]}")
    return pd.DataFrame(array, columns=spec.columns)


def _resolve_params(cfg: Config, name: str) -> dict[str, Any]:
    """Defaults, then config overrides, then the seed and the graph settings.

    A model listed in ``models.pinned`` skips :data:`DEFAULTS`: only what the config names is passed, and the library's
    own default (held by the lock) supplies the rest.
    """
    pinned = name in cfg.models.pinned
    params: dict[str, Any] = {} if pinned else dict(DEFAULTS.get(name, {}))
    params.update(cfg.models.get_params(name))

    if name in {"gnn", "gnn_weighted"}:
        params.setdefault("k", cfg.graph.k)
        params.setdefault("weight_scale_m", cfg.graph.weight_scale_m)
        # "GNN" is the paper's plain neighbour connection; "GNN with weights" adds the
        # distance to those neighbours.
        params.setdefault("weight", "none" if name == "gnn" else cfg.graph.weight)

    seed_key = "random_seed" if name == "catboost" else "random_state"
    params.setdefault(seed_key, model_seed(cfg))
    return params


def model_seed(cfg: Config) -> int:
    """The models' seed: ``models.seed`` when set, else ``project.seed``. Permutation importance uses it too."""
    return cfg.project.seed if cfg.models.seed is None else cfg.models.seed


def parameter_report(cfg: Config) -> dict[str, dict[str, Any]]:
    """Per enabled model: pinned or not, the parameters the config names, and those :data:`DEFAULTS` would supply."""
    report: dict[str, dict[str, Any]] = {}
    for name in cfg.models.enabled:
        named = sorted(cfg.models.get_params(name))
        pinned = name in cfg.models.pinned
        supplied = [] if pinned else sorted(set(DEFAULTS.get(name, {})) - set(named))
        report[name] = {"pinned": pinned, "named": named, "from_defaults": supplied}
    return report


def estimator_params(estimator: Any) -> dict[str, Any]:
    """``estimator.get_params(deep=False)`` as strict JSON values: what the model was actually built with.

    The network models of :mod:`landrelease.nn` are not scikit-learn estimators; their constructor arguments, read
    back from the attributes of the same name, stand in for ``get_params``.
    """
    if hasattr(estimator, "get_params"):
        params = estimator.get_params(deep=False)
    else:
        names = [n for n in inspect.signature(type(estimator).__init__).parameters if n not in ("self", "kwargs")]
        params = {name: getattr(estimator, name) for name in names if hasattr(estimator, name)}
    return {key: _json_value(value) for key, value in sorted(params.items())}


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else repr(value)
    if isinstance(value, list | tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return repr(value)


def build_model(cfg: Config, name: str, feature_set: str | None = None, columns: Sequence[str] | None = None) -> Model:
    """Build a configured, unfitted :class:`Model` for ``name``, on ``columns`` of the set if given."""
    if name not in REGISTRY:
        raise ValueError(f"Unknown model: {name}. Known models: {sorted(REGISTRY)}")
    traits = REGISTRY[name]
    spec = feature_spec(cfg, feature_set, columns)
    estimator = build_estimator(name, **_resolve_params(cfg, name))
    return Model(
        name=name,
        estimator=estimator,
        spec=spec,
        preprocessor=build_preprocessor(spec, scale=traits["scale"]),
        requires_coords=traits["coords"],
    )

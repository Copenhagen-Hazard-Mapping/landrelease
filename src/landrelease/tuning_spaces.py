# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The search spaces of the nested search, one per model, small and around the current defaults (plan section 6.3).

**Random forest**: ``min_samples_leaf`` 1-20 (log), ``max_features`` {sqrt, 0.2, 0.33, 0.5}, ``max_depth`` {None, 8,
12, 16}, ``max_samples`` {None, 0.5, 0.7}; 500 trees and ``class_weight`` stay as configured. **LightGBM**:
``num_leaves`` 4-31 (log), ``min_child_samples`` 10-80 (log), ``n_estimators`` 100-1,000 (log; the learning rate stays
as configured), ``reg_lambda`` 1e-8-10 (log; :data:`LGBM_ZERO` stands for the library's 0), ``colsample_bytree`` and
``subsample`` 0.5-1 (``subsample_freq`` 1 only when ``subsample`` < 1, so that 1 is the library's default exactly).

**Trial 0 is the config's current defaults** (:func:`trial_zero`): each searched parameter as the configured model
resolves it (``models.build_model``, library defaults included). A default outside its space is refused rather than
clipped, because trial 0 must be the model the search is compared with. Adding a model means adding its space here.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

try:
    import optuna
    from optuna.distributions import BaseDistribution, CategoricalDistribution, FloatDistribution, IntDistribution
except ImportError as missing:  # pragma: no cover - the optional extra is installed where the search runs
    raise ImportError("the nested search needs the optional 'tuning' extra (Optuna)") from missing

from landrelease import repeats
from landrelease.config import Config
from landrelease.models import Model, build_model

#: LightGBM's ``reg_lambda`` of 0 inside a log-scaled space.
LGBM_ZERO = 1e-8

DISTRIBUTIONS: dict[str, dict[str, BaseDistribution]] = {
    "random_forest": {
        "min_samples_leaf": IntDistribution(1, 20, log=True),
        "max_features": CategoricalDistribution(["sqrt", 0.2, 0.33, 0.5]),
        "max_depth": CategoricalDistribution([None, 8, 12, 16]),
        "max_samples": CategoricalDistribution([None, 0.5, 0.7]),
    },
    "lightgbm": {
        "num_leaves": IntDistribution(4, 31, log=True),
        "min_child_samples": IntDistribution(10, 80, log=True),
        "n_estimators": IntDistribution(100, 1000, log=True),
        "reg_lambda": FloatDistribution(LGBM_ZERO, 10.0, log=True),
        "colsample_bytree": FloatDistribution(0.5, 1.0),
        "subsample": FloatDistribution(0.5, 1.0),
    },
}


def _suggest(trial: optuna.Trial, name: str, distribution: BaseDistribution) -> Any:
    if isinstance(distribution, IntDistribution):
        return trial.suggest_int(name, distribution.low, distribution.high, log=distribution.log)
    if isinstance(distribution, FloatDistribution):
        return trial.suggest_float(name, distribution.low, distribution.high, log=distribution.log)
    return trial.suggest_categorical(name, distribution.choices)


def _space(model: str) -> Callable[[optuna.Trial], dict[str, Any]]:
    def space(trial: optuna.Trial) -> dict[str, Any]:
        return {name: _suggest(trial, name, dist) for name, dist in DISTRIBUTIONS[model].items()}

    return space


#: Per model, the function that asks a trial for its parameters.
SPACES: dict[str, Callable[[optuna.Trial], dict[str, Any]]] = {model: _space(model) for model in DISTRIBUTIONS}


def to_params(model: str, values: dict[str, Any]) -> dict[str, Any]:
    """A trial's values as estimator parameters: LightGBM's :data:`LGBM_ZERO` is 0, and bagging needs a frequency."""
    params = dict(values)
    if model == "lightgbm":
        if "reg_lambda" in params and params["reg_lambda"] <= LGBM_ZERO:
            params["reg_lambda"] = 0.0
        if params.get("subsample", 1.0) < 1.0:
            params["subsample_freq"] = 1
    return params


def with_params(cfg: Config, model: str, params: dict[str, Any]) -> Config:
    """``cfg`` with ``params`` over the model's configured parameters; every other setting as it was."""
    merged = dict(cfg.models.params)
    merged[model] = {**dict(merged.get(model) or {}), **params}
    return dataclasses.replace(cfg, models=dataclasses.replace(cfg.models, params=merged))


def build(cfg: Config, model: str, params: dict[str, Any]) -> Model:
    """The configured model with ``params`` over its parameters, on one thread (plan section 6.12)."""
    return repeats._one_thread(build_model(with_params(cfg, model, params), model, cfg.features.feature_set))


def _inside(distribution: BaseDistribution, value: Any) -> bool:
    if isinstance(distribution, CategoricalDistribution):
        return value in distribution.choices
    return value is not None and distribution.low <= value <= distribution.high


def trial_zero(cfg: Config, model: str) -> dict[str, Any]:
    """The searched parameters as the configured model has them now; refused when one lies outside its space."""
    resolved = build_model(cfg, model, cfg.features.feature_set).estimator.get_params()
    zero = {name: resolved[name] for name in DISTRIBUTIONS[model]}
    if model == "lightgbm" and zero["reg_lambda"] == 0:
        zero["reg_lambda"] = LGBM_ZERO
    outside = sorted(name for name, dist in DISTRIBUTIONS[model].items() if not _inside(dist, zero[name]))
    if outside:
        raise ValueError(
            f"{model}: the current {', '.join(outside)} lie outside the search space; trial 0 would not be the defaults"
        )
    return zero

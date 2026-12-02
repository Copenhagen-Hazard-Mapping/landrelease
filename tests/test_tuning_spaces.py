# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 3, the search spaces (plan section 6.3; synthetic config only).

Written before :mod:`landrelease.tuning_spaces`. Pinned: trial 0 is the config's current defaults, exactly (the model
it builds has the parameters ``build_model`` gives); trial 0 lies inside the space and Optuna asks it back unchanged;
a default outside the space is refused; every name in a space is a parameter of the estimator; LightGBM's "0" and
its bagging switch. Added 2026-12-02 (owner): the bounds before the pilot; under a config that pins its
models and names no parameter, trial 0 is the libraries' defaults; a best value on a bound of its space is found.
"""

from __future__ import annotations

import numpy as np
import optuna
import pytest
from tuning_fixtures import config_dict

from landrelease import repeats
from landrelease import tuning_spaces as TS
from landrelease.config import Config
from landrelease.models import build_model


@pytest.fixture
def cfg(tmp_path) -> Config:
    import yaml

    from landrelease.config import load_config

    path = tmp_path / "configs" / "run.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(config_dict()))
    return load_config(path)


def _estimator_params(model) -> dict:
    params = repeats._one_thread(model).estimator.get_params()
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in params.items()}


@pytest.mark.parametrize("name", list(TS.SPACES))
def test_trial_zero_builds_exactly_the_current_defaults(cfg, name):
    zero = TS.trial_zero(cfg, name)
    tuned = TS.build(cfg, name, TS.to_params(name, zero))
    assert _estimator_params(tuned) == _estimator_params(build_model(cfg, name, cfg.features.feature_set))


@pytest.mark.parametrize("name", list(TS.SPACES))
def test_trial_zero_lies_in_the_space_and_comes_back_unchanged(cfg, name):
    zero = TS.trial_zero(cfg, name)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
    study.enqueue_trial(zero)
    trial = study.ask()
    assert TS.SPACES[name](trial) == zero


@pytest.mark.parametrize("name", list(TS.SPACES))
def test_every_name_in_a_space_is_a_parameter_of_the_estimator(cfg, name):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2))
    suggested = TS.SPACES[name](study.ask())
    known = build_model(cfg, name, cfg.features.feature_set).estimator.get_params()
    assert set(TS.to_params(name, suggested)) <= set(known)


def test_a_default_outside_the_space_is_refused(cfg):
    import dataclasses

    params = dict(cfg.models.params)
    params["lightgbm"] = {**params["lightgbm"], "n_estimators": 50}
    outside = dataclasses.replace(cfg, models=dataclasses.replace(cfg.models, params=params))
    with pytest.raises(ValueError, match="n_estimators"):
        TS.trial_zero(outside, "lightgbm")


def test_lightgbm_zero_and_bagging():
    zero = TS.to_params("lightgbm", {"reg_lambda": TS.LGBM_ZERO, "subsample": 1.0, "colsample_bytree": 1.0})
    assert zero["reg_lambda"] == 0.0 and "subsample_freq" not in zero
    bagged = TS.to_params("lightgbm", {"reg_lambda": 0.5, "subsample": 0.7})
    assert bagged["subsample_freq"] == 1 and bagged["reg_lambda"] == 0.5


def test_the_built_model_runs_on_one_thread(cfg):
    for name in TS.SPACES:
        model = TS.build(cfg, name, {})
        key = repeats.THREAD_PARAMS[name]
        assert model.estimator.get_params()[key] == 1


def test_the_model_seed_is_the_configs(cfg):
    import dataclasses

    seeded = dataclasses.replace(cfg, models=dataclasses.replace(cfg.models, seed=17))
    assert TS.build(seeded, "random_forest", {}).estimator.get_params()["random_state"] == 17


def test_the_bounds_are_those_set_before_the_pilot():
    """Owner, 2026-12-02: ``min_samples_leaf`` up to 50, as smoother forests may transfer better; the rest unchanged."""
    rf, lgbm = TS.DISTRIBUTIONS["random_forest"], TS.DISTRIBUTIONS["lightgbm"]
    assert (rf["min_samples_leaf"].low, rf["min_samples_leaf"].high, rf["min_samples_leaf"].log) == (1, 50, True)
    assert rf["max_features"].choices == ("sqrt", 0.2, 0.33, 0.5)
    assert rf["max_depth"].choices == (None, 8, 12, 16) and rf["max_samples"].choices == (None, 0.5, 0.7)
    assert (lgbm["n_estimators"].low, lgbm["n_estimators"].high, lgbm["n_estimators"].log) == (100, 1000, True)
    assert (lgbm["num_leaves"].low, lgbm["num_leaves"].high) == (4, 31)
    assert (lgbm["min_child_samples"].low, lgbm["min_child_samples"].high) == (10, 80)
    assert (lgbm["reg_lambda"].low, lgbm["reg_lambda"].high) == (TS.LGBM_ZERO, 10.0)
    assert (lgbm["colsample_bytree"].low, lgbm["colsample_bytree"].high) == (0.5, 1.0)
    assert (lgbm["subsample"].low, lgbm["subsample"].high) == (0.5, 1.0)


def test_a_pinned_config_without_parameters_starts_from_the_libraries_defaults(tmp_path):
    import yaml

    from landrelease.config import load_config

    d = config_dict()
    names = ["random_forest", "lightgbm"]
    d["models"] = {"enabled": names, "pinned": list(names)}
    path = tmp_path / "configs" / "pinned.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(d))
    cfg = load_config(path)
    assert TS.trial_zero(cfg, "random_forest") == {
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "max_depth": None,
        "max_samples": None,
    }
    assert TS.trial_zero(cfg, "lightgbm") == {
        "num_leaves": 31,
        "min_child_samples": 20,
        "n_estimators": 100,
        "reg_lambda": TS.LGBM_ZERO,
        "colsample_bytree": 1.0,
        "subsample": 1.0,
    }


def test_values_on_a_bound_are_found_and_categoricals_never():
    rf = {"min_samples_leaf": 50, "max_features": "sqrt", "max_depth": None, "max_samples": 0.5}
    assert TS.on_bound("random_forest", rf) == [("min_samples_leaf", "upper", 50)]
    assert TS.on_bound("random_forest", rf | {"min_samples_leaf": 1}) == [("min_samples_leaf", "lower", 1)]
    assert TS.on_bound("random_forest", rf | {"min_samples_leaf": 2}) == []
    lgbm = {
        "num_leaves": 31,
        "min_child_samples": 20,
        "n_estimators": 100,
        "reg_lambda": TS.LGBM_ZERO,
        "colsample_bytree": 0.999,
        "subsample": 0.7,
    }
    assert TS.on_bound("lightgbm", lgbm) == [
        ("num_leaves", "upper", 31),
        ("n_estimators", "lower", 100),
        ("reg_lambda", "lower", TS.LGBM_ZERO),
        ("colsample_bytree", "upper", 1.0),
    ]


def test_a_float_counts_as_on_its_bound_within_a_share_of_its_range():
    near = 1.0 - 0.5 * TS.FLOAT_BOUND_SHARE * 0.9  # inside the share of the linear range 0.5-1.0
    far = 1.0 - 0.5 * TS.FLOAT_BOUND_SHARE * 1.1
    base = {"num_leaves": 8, "min_child_samples": 20, "n_estimators": 200, "reg_lambda": 0.1, "colsample_bytree": 0.7}
    assert TS.on_bound("lightgbm", base | {"subsample": near}) == [("subsample", "upper", 1.0)]
    assert TS.on_bound("lightgbm", base | {"subsample": far}) == []

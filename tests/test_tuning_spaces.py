# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 3, the search spaces (plan section 6.3; synthetic config only).

Written before :mod:`landrelease.tuning_spaces`. Pinned: trial 0 is the config's current defaults, exactly (the model
it builds has the parameters ``build_model`` gives); trial 0 lies inside the space and Optuna asks it back unchanged;
a default outside the space is refused; every name in a space is a parameter of the estimator; LightGBM's "0" and
its bagging switch.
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

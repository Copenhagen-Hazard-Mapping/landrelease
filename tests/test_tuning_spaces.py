# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 3, the search spaces (plan section 6.3; synthetic config only).

Written before :mod:`landrelease.tuning_spaces`. Pinned: trial 0 is the config's current defaults, exactly (the model
it builds has the parameters ``build_model`` gives); trial 0 lies inside the space and Optuna asks it back unchanged;
a default outside the space is refused; every name in a space is a parameter of the estimator; LightGBM's "0" and
its bagging switch. Added 2026-12-02 (owner): the bounds before the pilot; under a config that pins its
models and names no parameter, trial 0 is the libraries' defaults; a best value on a bound of its space is found.
Added 2026-12-02 after the pilot (owner, from the LightGBM tuning guide's list against over-fitting; a hypothesis for
transfer): ``min_child_samples`` 10-300, ``extra_trees`` and ``path_smooth`` with trial 0 at the library's values,
which reach the booster; ``path_smooth`` > 0 needs a leaf of at least 2 rows, which the space guarantees.
"""

from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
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
    passed = set(TS.LIBRARY_DEFAULTS.get(name, {}))  # LightGBM parameters outside the sklearn signature
    assert set(TS.to_params(name, suggested)) <= set(known) | passed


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
    mcs = lgbm["min_child_samples"]
    assert (mcs.low, mcs.high, mcs.log) == (10, 300, True)  # 10-80 until the pilot (owner, 2026-12-02)
    assert lgbm["extra_trees"].choices == (False, True)
    smooth = lgbm["path_smooth"]
    assert (smooth.low, smooth.high, smooth.log) == (TS.PATH_SMOOTH_ZERO, 1000.0, True)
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
        "extra_trees": False,
        "path_smooth": TS.PATH_SMOOTH_ZERO,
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
        "extra_trees": True,
        "path_smooth": TS.PATH_SMOOTH_ZERO,
    }
    assert TS.on_bound("lightgbm", lgbm) == [
        ("num_leaves", "upper", 31),
        ("n_estimators", "lower", 100),
        ("reg_lambda", "lower", TS.LGBM_ZERO),
        ("colsample_bytree", "upper", 1.0),
        ("path_smooth", "lower", TS.PATH_SMOOTH_ZERO),
    ]
    inside = lgbm | {
        "num_leaves": 8,
        "n_estimators": 200,
        "reg_lambda": 0.1,
        "colsample_bytree": 0.7,
        "path_smooth": 10.0,
    }
    assert TS.on_bound("lightgbm", inside | {"path_smooth": 1000.0}) == [("path_smooth", "upper", 1000.0)]
    assert TS.on_bound("lightgbm", inside | {"path_smooth": 10.0}) == []
    assert TS.on_bound("lightgbm", inside | {"min_child_samples": 300}) == [("min_child_samples", "upper", 300)]


def test_a_float_counts_as_on_its_bound_within_a_share_of_its_range():
    near = 1.0 - 0.5 * TS.FLOAT_BOUND_SHARE * 0.9  # inside the share of the linear range 0.5-1.0
    far = 1.0 - 0.5 * TS.FLOAT_BOUND_SHARE * 1.1
    base = {"num_leaves": 8, "min_child_samples": 20, "n_estimators": 200, "reg_lambda": 0.1, "colsample_bytree": 0.7}
    assert TS.on_bound("lightgbm", base | {"subsample": near}) == [("subsample", "upper", 1.0)]
    assert TS.on_bound("lightgbm", base | {"subsample": far}) == []


def test_path_smooth_zero_and_its_leaf_size_condition():
    """LightGBM docs: ``path_smooth`` > 0 requires ``min_data_in_leaf`` (``min_child_samples``) of at least 2."""
    assert TS.to_params("lightgbm", {"path_smooth": TS.PATH_SMOOTH_ZERO})["path_smooth"] == 0.0
    assert TS.to_params("lightgbm", {"path_smooth": 5.0})["path_smooth"] == 5.0
    assert TS.DISTRIBUTIONS["lightgbm"]["min_child_samples"].low >= 2
    assert TS.LIBRARY_DEFAULTS["lightgbm"] == {"extra_trees": False, "path_smooth": 0.0}


def test_extra_trees_and_path_smooth_reach_the_booster(cfg):
    rng = np.random.default_rng(0)
    model = TS.build(cfg, "lightgbm", TS.to_params("lightgbm", {"extra_trees": True, "path_smooth": 5.0}))
    n = 200
    X = pd.DataFrame({c: rng.normal(size=n) for c in model.spec.numeric})
    for c in model.spec.categorical:
        X[c] = rng.choice(["a", "b"], size=n)
    model.fit(X[model.spec.columns], (rng.random(n) < 0.5).astype(int))
    booster = model.estimator.booster_.params
    assert booster["extra_trees"] is True and booster["path_smooth"] == 5.0


def test_trial_zero_passes_no_library_default_the_config_does_not_name(cfg):
    """So that trial 0 builds the very estimator the config builds, ``get_params`` included."""
    zero = TS.to_params("lightgbm", TS.trial_zero(cfg, "lightgbm"))
    params = TS.build(cfg, "lightgbm", zero).estimator.get_params()
    assert "extra_trees" not in params and "path_smooth" not in params
    chosen = TS.build(cfg, "lightgbm", zero | {"extra_trees": True}).estimator.get_params()
    assert chosen["extra_trees"] is True

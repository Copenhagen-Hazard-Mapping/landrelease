# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Owner, 2026-12-08: one fixed LightGBM setting, tested once over seeded repeats. Synthetic only.

Written before the step's commands. Pinned: a config layered on a run's config (``extends``) with only a
``models.lightgbm`` block keeps every other setting and path of the run, so a repeat reads the run's samples and
splits and writes only its own set; the fit receives the run's LightGBM parameters with the candidate's over them,
``subsample_freq`` 1 as the search adds it, the repeat's seed and one thread; and that estimator is the one the search
built for the same values (:func:`landrelease.tuning_spaces.build`).
"""

from __future__ import annotations

import dataclasses

import pytest
import yaml
from conftest import _small_config_dict

from landrelease import repeats
from landrelease import tuning_spaces as TS
from landrelease.config import load_config
from landrelease.models import _resolve_params, build_model

pytest.importorskip("lightgbm")

#: The run's configured LightGBM block, as the method configs set it.
CONFIGURED = {"n_estimators": 1000, "learning_rate": 0.03, "num_leaves": 31, "class_weight": "balanced"}
#: The median of the best values of an earlier nested search, as they are.
CANDIDATE = {
    "num_leaves": 23,
    "min_child_samples": 16,
    "n_estimators": 161,
    "reg_lambda": 4.49e-05,
    "colsample_bytree": 0.5873,
    "subsample": 0.7847,
    "extra_trees": True,
    "path_smooth": 2.27,
}


@pytest.fixture
def configs(tmp_path):
    base = _small_config_dict()
    base["models"] = {"enabled": ["random_forest", "lightgbm"], "lightgbm": dict(CONFIGURED)}
    folder = tmp_path / "configs"
    folder.mkdir()
    (folder / "run.yaml").write_text(yaml.safe_dump(base))
    layered = {"extends": "run.yaml", "models": {"lightgbm": {**CANDIDATE, "subsample_freq": 1}}}
    (folder / "run_lgbm22.yaml").write_text(yaml.safe_dump(layered))
    return load_config(folder / "run.yaml"), load_config(folder / "run_lgbm22.yaml")


def test_the_layered_config_changes_the_lightgbm_parameters_only(configs):
    run, candidate = configs
    for name in ("paths", "evaluation", "sampling", "features", "project", "predict", "field_map"):
        assert getattr(candidate, name) == getattr(run, name), name
    assert candidate.models.enabled == run.models.enabled
    assert candidate.models.params.get("random_forest") == run.models.params.get("random_forest")
    assert candidate.path("samples") == run.path("samples") and candidate.path("repeats") == run.path("repeats")


def test_a_seeded_repeat_fit_receives_the_run_values_with_the_candidates_over_them(configs):
    _, candidate = configs
    seeded = repeats.repeat_config(candidate, repeats.SEEDED, 7, ["lightgbm"])
    expected = {**CONFIGURED, **CANDIDATE, "subsample_freq": 1, "random_state": 7}
    assert _resolve_params(seeded, "lightgbm") == expected
    estimator = repeats._one_thread(build_model(seeded, "lightgbm")).estimator
    params = estimator.get_params()
    assert {k: params[k] for k in expected} == expected
    assert params["n_jobs"] == 1 and params["learning_rate"] == 0.03 and params["class_weight"] == "balanced"


def test_the_fit_is_the_estimator_the_search_built_for_the_same_values(configs):
    run, candidate = configs
    seeded_run = repeats.repeat_config(run, repeats.SEEDED, 7, ["lightgbm"])
    seeded_candidate = repeats.repeat_config(candidate, repeats.SEEDED, 7, ["lightgbm"])
    searched = TS.build(seeded_run, "lightgbm", TS.to_params("lightgbm", dict(CANDIDATE))).estimator.get_params()
    fixed = repeats._one_thread(build_model(seeded_candidate, "lightgbm")).estimator.get_params()
    assert fixed == searched


def test_without_subsample_freq_the_subsample_would_not_take_effect(configs):
    """Why the config names ``subsample_freq``: LightGBM bags only when it is above 0, and its default is 0."""
    run, _ = configs
    plain = dataclasses.replace(run.models, params={"lightgbm": {**CONFIGURED, **CANDIDATE}})
    params = build_model(dataclasses.replace(run, models=plain), "lightgbm").estimator.get_params()
    assert params["subsample"] == CANDIDATE["subsample"] and params["subsample_freq"] == 0

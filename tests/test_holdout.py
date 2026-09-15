# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Protection of the held-out study areas.

A held-out region is spent by being used, and there are two ways to spend it. The obvious one
is looking at its score repeatedly and picking whatever scored best. The quieter one is
tuning on cross-validation folds that contain rows drawn from inside it, which lets the
region steer model selection without anyone reading a study-area number at all. These tests
cover both.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from landrelease.config import StudyAreaCfg
from landrelease.pipeline import Pipeline, _development_fingerprint


def _with_area(cfg, fraction=0.4):
    """Reserve the northern ``fraction`` of the scene as a study area."""
    minx, miny, maxx, maxy = cfg.synthetic.bounds
    cut = miny + (maxy - miny) * (1 - fraction)
    return dataclasses.replace(
        cfg,
        evaluation=dataclasses.replace(
            cfg.evaluation,
            study_areas=[StudyAreaCfg(name="north", bounds=[minx, cut, maxx, maxy], description="reserved")],
        ),
    )


@pytest.fixture
def featured_with_area(scene):
    cfg = _with_area(scene)
    pipe = Pipeline(cfg)
    return cfg, pipe, pipe.run_features(pipe.run_sampling())


def test_study_areas_are_not_scored_unless_asked(featured_with_area):
    _cfg, pipe, features = featured_with_area
    report = pipe.run_experiments(features)
    assert report["study_areas"]["evaluated"] is False
    assert "holdout=True" in report["study_areas"]["reason"]
    assert report["study_areas"]["areas"] == ["north"]
    # no metric may appear anywhere in the default report
    assert "roc_auc" not in json.dumps(report["study_areas"])


def test_holdout_rows_are_removed_from_everything_that_is_tuned_on(featured_with_area):
    """The quiet leak: cross-validating over rows inside the reserved region."""
    cfg, pipe, features = featured_with_area
    report = pipe.run_experiments(features)
    split = report["development"]
    assert split["n_holdout"] > 0, "the fixture must actually reserve some rows"
    assert split["n_development"] + split["n_holdout"] == len(features)
    assert split["held_out_areas"] == ["north"]

    # and the study-area fit trains on exactly those development rows
    scored = pipe.run_experiments(features, holdout=True)["study_areas"]["areas"]["north"]
    any_model = next(iter(scored["models"].values()))
    assert any_model["n_train"] == split["n_development"]
    assert any_model["n_test"] == split["n_holdout"]


def test_with_no_study_areas_development_is_everything(featured):
    """The shipped default declares none; nothing about the existing numbers may move."""
    scene, features = featured
    report = Pipeline(scene).run_experiments(features)
    assert report["development"]["n_holdout"] == 0
    assert report["development"]["n_development"] == len(features)
    assert report["study_areas"] == {}


def test_every_look_is_appended_to_the_audit_log(featured_with_area):
    cfg, pipe, features = featured_with_area
    assert not cfg.path("holdout_log").exists()

    first = pipe.run_experiments(features, holdout=True)["study_areas"]
    assert first["n_prior_evaluations"] == 0
    second = pipe.run_experiments(features, holdout=True)["study_areas"]
    assert second["n_prior_evaluations"] == 1

    lines = [json.loads(x) for x in cfg.path("holdout_log").read_text().splitlines() if x.strip()]
    assert [e["evaluation_index"] for e in lines] == [1, 2]
    assert {"utc", "areas", "models", "feature_set", "fingerprint", "n_development", "n_holdout"} <= set(lines[0])
    assert lines[0]["areas"] == ["north"]


def test_a_run_that_does_not_ask_for_the_holdout_leaves_no_trace(featured_with_area):
    cfg, pipe, features = featured_with_area
    pipe.run_experiments(features)
    assert not cfg.path("holdout_log").exists(), "a run that scored nothing must not spend a look"


def test_the_fingerprint_separates_a_repeat_from_a_new_candidate(featured_with_area):
    """One candidate looked at twice is one look; two candidates are two rounds of selection."""
    cfg, pipe, features = featured_with_area
    same = _development_fingerprint(cfg)
    assert _development_fingerprint(cfg) == same, "the fingerprint must be stable"

    tuned = dataclasses.replace(
        cfg, models=dataclasses.replace(cfg.models, params={**cfg.models.params, "random_forest": {"n_estimators": 11}})
    )
    assert _development_fingerprint(tuned) != same

    # changing only the study area does not change the candidate
    moved = dataclasses.replace(
        cfg,
        evaluation=dataclasses.replace(
            cfg.evaluation,
            study_areas=[StudyAreaCfg(name="elsewhere", bounds=[0, 0, 1, 1], description="")],
        ),
    )
    assert _development_fingerprint(moved) == same


def test_a_corrupt_log_line_does_not_lose_the_count(featured_with_area):
    cfg, pipe, features = featured_with_area
    pipe.run_experiments(features, holdout=True)
    path = cfg.path("holdout_log")
    path.write_text(path.read_text() + "{ this is not json\n")
    report = pipe.run_experiments(features, holdout=True)["study_areas"]
    assert report["n_prior_evaluations"] == 1, "the readable records must still be counted"


def test_everything_inside_a_study_area_is_refused_rather_than_silently_empty(scene):
    minx, miny, maxx, maxy = scene.synthetic.bounds
    cfg = dataclasses.replace(
        scene,
        evaluation=dataclasses.replace(
            scene.evaluation,
            study_areas=[
                StudyAreaCfg(
                    name="all", bounds=[minx - 1e6, miny - 1e6, maxx + 1e6, maxy + 1e6], description="the whole scene"
                )
            ],
        ),
    )
    pipe = Pipeline(cfg)
    features = pipe.run_features(pipe.run_sampling())
    with pytest.raises(ValueError, match="nothing is left to develop on"):
        pipe.run_experiments(features)


def test_cli_exposes_the_opt_in_and_defaults_to_off():
    from landrelease.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["experiment", "-c", "x.yaml"]).holdout is False
    assert parser.parse_args(["experiment", "-c", "x.yaml", "--holdout"]).holdout is True

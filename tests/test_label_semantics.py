# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What ``label = 1`` is allowed to mean.

The hazard corpus records three outcomes, and they are not interchangeable. ``positive``
means items were found. ``zero`` means a findings list was parsed and was empty - the ground
was surveyed and found *clear*. ``unknown`` means the report does not say. Sampling a
positive inside a ``zero`` polygon teaches the opposite of what that record establishes,
which is the failure these tests exist to prevent.
"""

from __future__ import annotations

import dataclasses

import geopandas as gpd
import numpy as np
import pytest
from conftest import skip_unless_readable
from shapely.geometry import Point

from landrelease import io, sampling
from landrelease.config import LABEL_STATES, SamplingCfg

REPO_HAZARDS = "data/raw/hazards.gpkg"


def _hazards(states):
    return gpd.GeoDataFrame(
        {sampling.LABEL_STATE_COL: list(states)},
        geometry=[Point(i * 2000, 0).buffer(400) for i in range(len(states))],
        crs="EPSG:32638",
    )


def _states_of(frame):
    return frame[sampling.LABEL_STATE_COL].value_counts().to_dict()


def test_label_states_constant_matches_what_the_importer_produces():
    """`config.LABEL_STATES` is the validation vocabulary; `hazards.label_state` is its source."""
    from landrelease.hazards import label_state

    produced = {
        label_state(3, [{"item": "AP"}]),  # items found
        label_state(0, [{"item": "AP"}]),  # findings parsed, none present
        label_state(0, None),  # no findings table parsed at all
        label_state(None, None),  # no count at all
    }
    assert produced <= set(LABEL_STATES)
    assert produced == {"positive", "zero", "unknown"}


def test_a_surveyed_clear_polygon_supplies_no_positives():
    hazards = _hazards(["positive", "positive", "unknown", "zero"])
    got = sampling.sample_positives(hazards, 2, np.random.default_rng(0), states=SamplingCfg().positive_label_states)
    assert "zero" not in _states_of(got)
    assert _states_of(got) == {"positive": 4, "unknown": 2}


def test_the_default_policy_admits_positive_and_unknown_but_not_zero():
    assert SamplingCfg().positive_label_states == ["positive", "unknown"]


def test_an_evidenced_only_policy_drops_the_weak_supervision():
    hazards = _hazards(["positive", "unknown", "unknown", "zero"])
    got = sampling.sample_positives(hazards, 2, np.random.default_rng(0), states=["positive"])
    assert _states_of(got) == {"positive": 2}


def test_the_evidenced_only_policy_is_a_superset_of_the_blank_findings_exclusion():
    """Part 3 of the CHM decision excludes an `unknown` record with a blank findings field; `[positive]`
    excludes that record *and* one whose findings value is 0. The two are not the same set."""
    hazards = _hazards(["positive", "unknown", "unknown"])
    hazards["label_evidence"] = ["finds", "none", "none"]
    hazards["source_count"] = [2.0, np.nan, 0.0]

    admitted = sampling.positive_source_mask(hazards, ["positive"])
    got = sampling.sample_positives(hazards, 2, np.random.default_rng(0), states=["positive"])

    assert admitted.tolist() == [True, False, False]
    assert _states_of(got) == {"positive": 2}


def test_a_layer_with_no_label_state_column_is_unaffected():
    """A deployment bringing plain polygons must behave exactly as before."""
    hazards = _hazards(["positive"] * 5).drop(columns=[sampling.LABEL_STATE_COL])
    got = sampling.sample_positives(hazards, 2, np.random.default_rng(0), states=SamplingCfg().positive_label_states)
    assert len(got) == 10
    assert set(got[sampling.LABEL_STATE_COL]) == {sampling.STATE_UNDECLARED}


def test_states_the_policy_does_not_recognise_raise_instead_of_emptying_the_dataset():
    hazards = _hazards(["confirmed"] * 4)
    with pytest.raises(ValueError, match="no hazard polygon is eligible"):
        sampling.sample_positives(hazards, 2, np.random.default_rng(0), states=["positive", "unknown"])


@pytest.mark.parametrize("states", [["nope"], [], ["positive", "bogus"]])
def test_the_config_refuses_an_unknown_label_state(states):
    with pytest.raises(ValueError, match="positive_label_states"):
        SamplingCfg(positive_label_states=states)


def test_negatives_carry_no_label_state(scene):
    samples = sampling.build_samples(scene)
    negatives = samples[samples[sampling.LABEL_COL] == 0]
    assert set(negatives[sampling.LABEL_STATE_COL]) == {sampling.STATE_UNDECLARED}


def test_label_state_reaches_the_feature_table(featured):
    _cfg, features = featured
    assert sampling.LABEL_STATE_COL in features.columns


def test_an_excluded_polygon_still_shapes_the_negatives(scene):
    """'Not usable as a positive' is not the same claim as 'ordinary ground'.

    An `unknown` record the strict policy excludes supplies nothing at all: no positive, and no
    negative of any stratum inside it.
    """
    import dataclasses

    hazards = io.read_vec(scene.path("hazards"))
    hazards[sampling.LABEL_STATE_COL] = ["unknown"] + ["positive"] * (len(hazards) - 1)
    io.write_vec(hazards, scene.path("hazards"))
    strict = dataclasses.replace(
        scene, sampling=dataclasses.replace(scene.sampling, positive_label_states=["positive"])
    )

    samples = sampling.build_samples(strict)
    excluded = hazards.to_crs(samples.crs).geometry.iloc[0]
    inside = samples.geometry.within(excluded)
    assert not inside.any(), "no sample may be drawn inside an excluded hazard polygon"


def test_released_land_supplies_only_zero_land_negatives(scene):
    """A `zero` record is released land: the random and hard strata still avoid it, and the only
    samples inside it are `zero_land` negatives."""
    hazards = io.read_vec(scene.path("hazards"))
    hazards[sampling.LABEL_STATE_COL] = ["zero"] + ["positive"] * (len(hazards) - 1)
    io.write_vec(hazards, scene.path("hazards"))

    on = dataclasses.replace(scene, sampling=dataclasses.replace(scene.sampling, zero_land_fraction=0.25))
    samples = sampling.build_samples(on)
    released = hazards.to_crs(samples.crs).geometry.iloc[0]
    inside = samples[samples.geometry.within(released)]
    assert len(inside) > 0
    assert set(inside[sampling.SOURCE_COL]) == {sampling.ZERO_LAND}
    assert set(inside[sampling.LABEL_COL]) == {0}


def test_the_policy_is_recorded_with_the_model_and_in_the_report(scene):
    import joblib

    from landrelease.pipeline import Pipeline

    pipe = Pipeline(scene)
    result = pipe.run_training(pipe.run_features(pipe.run_sampling()))
    bundle = joblib.load(next(iter(result.model_paths.values())))
    assert bundle["positive_label_states"] == scene.sampling.positive_label_states
    assert bundle["label_state_counts"], "a bundle must say what its positives were made of"

    report = pipe.run_experiments()
    assert report["sampling"]["positive_label_states"] == scene.sampling.positive_label_states
    assert report["sampling"]["label_state_counts"]


def test_the_method_configs_strict_policy_travels_with_the_model_and_the_report(scene):
    """Run under `configs/ml_phase.yaml`'s policy, the bundle and the experiment report both say `[positive]`."""
    import dataclasses
    from pathlib import Path

    import joblib

    from landrelease.config import load_config
    from landrelease.pipeline import Pipeline

    method = load_config(Path(__file__).resolve().parents[1] / "configs" / "ml_phase.yaml")
    policy = method.sampling.positive_label_states
    strict = dataclasses.replace(scene, sampling=dataclasses.replace(scene.sampling, positive_label_states=policy))

    pipe = Pipeline(strict)
    result = pipe.run_training(pipe.run_features(pipe.run_sampling()))
    bundle = joblib.load(next(iter(result.model_paths.values())))
    report = pipe.run_experiments()

    assert bundle["positive_label_states"] == ["positive"]
    assert report["sampling"]["positive_label_states"] == ["positive"]


def test_check_reports_the_label_breakdown(scene):
    from landrelease.check import ERROR, WARN, check_config

    hazards = io.read_vec(scene.path("hazards"))
    hazards[sampling.LABEL_STATE_COL] = (["positive"] * 4 + ["unknown"] * 6 + ["zero"] * 2)[: len(hazards)]
    io.write_vec(hazards, scene.path("hazards"))

    report = check_config(scene)
    labels = [f.message for f in report.findings if f.scope == "labels"]
    # The breakdown now carries the per-state verdict inline rather than in a second finding,
    # so this asserts more than it did: the count *and* what the policy makes of that state.
    assert any("label_state on" in m and "hazard polygon(s)" in m for m in labels)
    assert any("zero 2 (excluded)" in m for m in labels)
    assert any("positive 4 (admitted)" in m for m in labels)
    assert not report.of(ERROR)

    # and a layer that declares nothing is told what happens to it today
    io.write_vec(hazards.drop(columns=[sampling.LABEL_STATE_COL]), scene.path("hazards"))
    warned = [f.message for f in check_config(scene).of(WARN) if f.scope == "labels"]
    assert any("no 'label_state' column" in m for m in warned)
    assert any("admitted as positive evidence today" in m for m in warned)


@pytest.mark.parametrize("_", [0])
def test_the_repo_corpus_excludes_its_one_surveyed_clear_polygon(_):
    """Regression guard on the real corpus, skipped where it is not present."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / REPO_HAZARDS
    skip_unless_readable(path, "hazard corpus")  # not in version control, and may be read-denied
    hazards = io.read_vec(path)
    if sampling.LABEL_STATE_COL not in hazards.columns:  # pragma: no cover
        pytest.skip("corpus carries no label_state column")
    admitted = sampling.positive_source_mask(hazards, SamplingCfg().positive_label_states)
    excluded = hazards.loc[~admitted, sampling.LABEL_STATE_COL].tolist()
    assert set(excluded) <= {"zero"}, f"only surveyed-clear records may be excluded, got {set(excluded)}"
    assert (hazards[sampling.LABEL_STATE_COL] == "zero").sum() == len(excluded)


@pytest.fixture
def unreadable(tmp_path):
    """A file and a directory under ``tmp_path`` with mode 000, restored before cleanup."""
    import os

    if os.geteuid() == 0:  # pragma: no cover - root reads through mode 000
        pytest.skip("running as root: mode 000 does not deny a read")
    file, directory = tmp_path / "hazards.gpkg", tmp_path / "raw"
    file.write_bytes(b"synthetic")
    directory.mkdir()
    for path in (file, directory):
        path.chmod(0o000)
    yield file, directory
    for path in (file, directory):
        path.chmod(0o700)


def test_an_unreadable_corpus_skips_with_the_reason(unreadable):
    file, directory = unreadable
    for path in (file, directory):
        with pytest.raises(pytest.skip.Exception, match="exists but cannot be read: Permission denied"):
            skip_unless_readable(path, "hazard corpus")


def test_a_missing_corpus_skips_as_not_present(tmp_path):
    with pytest.raises(pytest.skip.Exception, match="hazard corpus not present at"):
        skip_unless_readable(tmp_path / "hazards.gpkg", "hazard corpus")


def test_a_readable_corpus_does_not_skip(tmp_path):
    (tmp_path / "hazards.gpkg").write_bytes(b"synthetic")
    skip_unless_readable(tmp_path / "hazards.gpkg", "hazard corpus")
    skip_unless_readable(tmp_path, "hazard corpus")

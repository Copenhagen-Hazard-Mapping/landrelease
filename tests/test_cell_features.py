# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The cell-feature cache: the prediction grid's features built once per dataset and read by every repeat.

Cell features depend on the feature settings, the input layers and the grid, never on a seed, so one table serves
every seed, baseline and trial of a dataset. The cache is keyed by those inputs; a consumer whose config would
build different features finds no cache rather than a wrong one.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import geopandas as gpd
import numpy as np
import pytest
from conftest import _small_config_dict

from landrelease import cell_features, synthetic
from landrelease.config import Config
from landrelease.pipeline import Pipeline


@pytest.fixture(scope="module")
def predicted(tmp_path_factory):
    logging.disable(logging.WARNING)
    try:
        d = _small_config_dict()
        d["evaluation"]["permutation_importance"] = {"enabled": False}
        cfg = Config.from_dict(d, root=tmp_path_factory.mktemp("cellcache"))
        synthetic.generate(cfg)
        pipe = Pipeline(cfg)
        pipe.run_training(pipe.run_features(pipe.run_sampling()))
        predictions = pipe.run_predict("random_forest")
        built = cell_features.build(cfg)
        return cfg, gpd.read_file(predictions), built
    finally:
        logging.disable(logging.NOTSET)


def test_the_cache_holds_what_predict_scored(predicted):
    cfg, predictions, _ = predicted
    grid, feats = cell_features.load(cfg)
    assert len(grid) == len(feats) == len(predictions)
    assert np.array_equal(grid["cell_id"].to_numpy(), predictions["cell_id"].to_numpy())
    from landrelease.predict import _bundle

    bundle = _bundle(Pipeline(cfg), "random_forest")
    cols = bundle["feature_columns"]
    usable = feats[cols].notna().any(axis=1).to_numpy()
    risk = np.full(len(feats), np.nan)
    risk[usable] = bundle["model"].positive_proba(feats.loc[usable, cols])
    assert np.allclose(risk, predictions["risk"].to_numpy(), equal_nan=True, rtol=0, atol=0)


def test_the_cache_lives_under_its_key_and_records_it(predicted):
    cfg, _, built = predicted
    assert built == cell_features.cache_dir(cfg)
    assert built.parent == cfg.path("cell_features")
    recorded = json.loads((built / cell_features.KEY_NAME).read_text())
    assert recorded == json.loads(json.dumps(cell_features.cache_key(cfg)))


def test_a_config_building_other_features_finds_no_cache(predicted):
    cfg, _, _ = predicted
    other = dataclasses.replace(cfg, predict=dataclasses.replace(cfg.predict, grid_resolution_m=3000))
    assert cell_features.cache_dir(other) != cell_features.cache_dir(cfg)
    with pytest.raises(FileNotFoundError, match="cell-features"):
        cell_features.load(other)


def test_a_seed_does_not_change_the_key(predicted):
    cfg, _, _ = predicted
    seeded = dataclasses.replace(
        cfg,
        project=dataclasses.replace(cfg.project, seed=7),
        evaluation=dataclasses.replace(cfg.evaluation, fold_seed=3),
        models=dataclasses.replace(cfg.models, seed=3),
    )
    assert cell_features.cache_key(seeded) == cell_features.cache_key(cfg)


def test_an_input_changed_after_the_build_is_refused(predicted, tmp_path):
    cfg, _, built = predicted
    recorded = json.loads((built / cell_features.KEY_NAME).read_text())
    tampered = dict(recorded, landrelease_version="0.0.0-other")
    (built / cell_features.KEY_NAME).write_text(json.dumps(tampered))
    try:
        with pytest.raises(ValueError, match="does not match"):
            cell_features.load(cfg)
    finally:
        (built / cell_features.KEY_NAME).write_text(json.dumps(recorded))


def test_building_twice_refuses_to_overwrite(predicted):
    cfg, _, _ = predicted
    with pytest.raises(FileExistsError):
        cell_features.build(cfg)


def test_the_cli_builds_the_cache_and_refuses_a_second_build(tmp_path):
    import yaml

    from landrelease import cli
    from landrelease.config import load_config

    path = tmp_path / "configs" / "run.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(_small_config_dict()))
    cfg = load_config(path)
    synthetic.generate(cfg)
    assert cli.main(["cell-features", "--config", str(path)]) == 0
    grid, feats = cell_features.load(load_config(path))
    assert len(grid) == len(feats) > 0
    assert cli.main(["cell-features", "--config", str(path)]) == 1

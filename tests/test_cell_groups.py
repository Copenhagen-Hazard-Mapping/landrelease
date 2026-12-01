# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Cells assigned once to a cross-validation group, and hazard ground split by group.

``oof.assign_cells`` gives each cell the fold of the model that never saw its ground. A repeat or a nested search
needs that answer for many splits of the same groups, so the cell is assigned once to its **group**, by the same
precedence, and any split's fold follows as ``group -> fold``. The hazard ground under each cell is split by group
the same way, so dropping an outer test fold's groups drops exactly their ground.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from conftest import _small_config_dict

from landrelease import areal, oof, oof_metrics, predict, sampling, synthetic
from landrelease.config import Config
from landrelease.oof_io import _hazard_cells
from landrelease.pipeline import Pipeline


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    logging.disable(logging.WARNING)
    try:
        d = _small_config_dict()
        d["evaluation"]["permutation_importance"] = {"enabled": False}
        cfg = Config.from_dict(d, root=tmp_path_factory.mktemp("cells"))
        synthetic.generate(cfg)
        pipe = Pipeline(cfg)
        samples = pipe.run_sampling()
        pipe.run_training(pipe.run_features(samples))
        grid = predict._prediction_grid(pipe)
        squares = areal.cell_squares(grid, cfg.predict.grid_resolution_m)
        hazards, cells = _hazard_cells(cfg, grid, squares)
        return cfg, samples, grid, squares, hazards, cells
    finally:
        logging.disable(logging.NOTSET)


def _group_assignment(cfg, samples):
    anchor = (float(samples["x"].min()), float(samples["y"].min()))
    return oof.group_assignment(samples, anchor, cfg.evaluation.block_size_m, samples[sampling.GROUP_COL].to_numpy())


def _group_to_fold(samples) -> dict[int, int]:
    pairs = samples[[sampling.GROUP_COL, sampling.FOLD_COL]].drop_duplicates()
    assert not pairs[sampling.GROUP_COL].duplicated().any(), "a group sits in two folds"
    return dict(zip(pairs[sampling.GROUP_COL].astype(int), pairs[sampling.FOLD_COL].astype(int), strict=True))


def test_the_fold_of_a_cell_follows_from_its_group(trained):
    cfg, samples, grid, _, _, cells = trained
    import json

    assignment = json.loads((cfg.path("models") / oof.FOLDS_DIR / oof.ASSIGNMENT_NAME).read_text())
    x, y = grid["x"].to_numpy(), grid["y"].to_numpy()
    by_fold = oof.assign_cells(x, y, assignment, cells.touches)
    by_group = oof.assign_cell_groups(x, y, _group_assignment(cfg, samples), cells.touches)
    to_fold = _group_to_fold(samples)
    folds = np.array([to_fold[int(g)] for g in by_group["group"]])
    assert np.array_equal(folds, by_fold["fold"].to_numpy())
    assert (by_group["group"].to_numpy() >= 0).all()


def test_the_group_rule_names_the_same_precedence(trained):
    cfg, samples, grid, _, _, cells = trained
    by_group = oof.assign_cell_groups(
        grid["x"].to_numpy(), grid["y"].to_numpy(), _group_assignment(cfg, samples), cells.touches
    )
    assert set(by_group["rule"]) <= set(oof.RULES)
    assert list(by_group.columns) == ["rule", "group"]


def test_a_block_or_record_in_two_groups_is_refused(trained):
    cfg, samples, *_ = trained
    groups = samples[sampling.GROUP_COL].to_numpy().copy()
    groups[0] = groups.max() + 1  # the first row's block now belongs to two groups
    anchor = (float(samples["x"].min()), float(samples["y"].min()))
    clash = samples[sampling.BLOCK_COL].to_numpy() == samples[sampling.BLOCK_COL].iloc[0]
    if clash.sum() < 2:
        pytest.skip("the first block holds one row in this scene")
    with pytest.raises(ValueError, match="group"):
        oof.group_assignment(samples, anchor, cfg.evaluation.block_size_m, groups)


def _record_groups(cfg, samples) -> dict[str, int]:
    return _group_assignment(cfg, samples)["records"]


@pytest.mark.parametrize("label", ["targets", "every label_state"])
def test_hazard_ground_by_group_sums_to_the_union(trained, label):
    cfg, samples, _, squares, hazards, cells = trained
    record_ids = hazards["_record_id"].astype(str).to_numpy()
    labels = [oof_metrics.TARGETS] if label == "targets" else [k for k in cells.overlaps if k != oof_metrics.TARGETS]
    for name in labels:
        subset = (
            areal.split_released_land(hazards)[0]
            if name == oof_metrics.TARGETS
            else hazards[hazards[sampling.LABEL_STATE_COL].astype(str) == name]
        )
        ids = subset["_record_id"].astype(str).to_numpy()
        by_group = oof_metrics.hazard_ground_by_group(squares, subset, ids, _record_groups(cfg, samples))
        per_cell = np.bincount(by_group["cell"], weights=by_group["area_m2"], minlength=len(squares))
        assert np.allclose(per_cell, cells.overlaps[name], rtol=0, atol=1e-6), name
    assert len(record_ids)


def test_a_groups_ground_is_its_records_union(trained):
    cfg, samples, _, squares, hazards, _ = trained
    targets = areal.split_released_land(hazards)[0]
    ids = targets["_record_id"].astype(str).to_numpy()
    record_groups = _record_groups(cfg, samples)
    by_group = oof_metrics.hazard_ground_by_group(squares, targets, ids, record_groups)
    for group in sorted({g for g in record_groups.values()})[:5]:
        members = targets[np.isin(ids, [r for r, g in record_groups.items() if g == group])]
        expected = areal.hazard_overlap(squares, members)
        got = by_group[by_group["group"] == group]
        per_cell = np.bincount(got["cell"], weights=got["area_m2"], minlength=len(squares))
        assert np.allclose(per_cell, expected, rtol=0, atol=1e-6)


def test_ground_of_unsampled_records_is_group_minus_one_and_not_counted_twice(trained):
    cfg, samples, _, squares, hazards, cells = trained
    targets = areal.split_released_land(hazards)[0]
    ids = targets["_record_id"].astype(str).to_numpy()
    record_groups = dict(list(_record_groups(cfg, samples).items())[1:])  # one sampled record now counts as unsampled
    by_group = oof_metrics.hazard_ground_by_group(squares, targets, ids, record_groups)
    assert (by_group["group"] == oof_metrics.UNSAMPLED_GROUP).any()
    per_cell = np.bincount(by_group["cell"], weights=by_group["area_m2"], minlength=len(squares))
    assert np.allclose(per_cell, cells.overlaps[oof_metrics.TARGETS], rtol=0, atol=1e-6)


def test_ground_by_group_is_sparse(trained):
    cfg, samples, _, squares, hazards, _ = trained
    targets = areal.split_released_land(hazards)[0]
    ids = targets["_record_id"].astype(str).to_numpy()
    frame = oof_metrics.hazard_ground_by_group(squares, targets, ids, _record_groups(cfg, samples))
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["cell", "group", "area_m2"]
    assert (frame["area_m2"] > 0).all()
    assert not frame.duplicated(["cell", "group"]).any()

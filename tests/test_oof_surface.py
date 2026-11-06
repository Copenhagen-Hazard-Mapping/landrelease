# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Out-of-fold evaluation, group 2: which fold model scores each grid cell, and the surface it makes.

The rule, as the owner decided it on 2026-10-19 for the out-of-fold evaluation:
record first; records of several folds take the fold of the record with the largest intersection
in the cell (``mixed``); then the cell's own block; then the nearest block holding samples, ties by
block index; a rule pointing at a skipped fold leaves the cell unassessed. Exactly one fold model
per cell, never a mean.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import shapely

from landrelease import areal, oof
from landrelease import features as F
from landrelease.model_store import _load_model
from landrelease.pipeline import Pipeline

SIZE = 1000.0


def _assignment(blocks, records=None, skipped=()):
    """Blocks as ``[(bx, by, fold), ...]`` on a 1 km grid anchored at the origin."""
    return {
        "anchor": [0.0, 0.0],
        "block_size_m": SIZE,
        "blocks": [list(b) for b in sorted(blocks)],
        "records": records or {},
        "scored_folds": sorted({f for _, _, f in blocks if f >= 0}),
        "skipped_folds": list(skipped),
    }


def _touches(rows):
    """``[(cell, record_id, area_m2), ...]``."""
    return pd.DataFrame(rows, columns=["cell", "record_id", "area_m2"])


def _centre(bx, by):
    """The centre of block ``(bx, by)``: a cell there sits in that block."""
    return (bx + 0.5) * SIZE, (by + 0.5) * SIZE


def _assign(cells_xy, assignment, touches=None):
    x = np.array([c[0] for c in cells_xy])
    y = np.array([c[1] for c in cells_xy])
    return oof.assign_cells(x, y, assignment, _touches(touches or []))


# --------------------------------------------------------------------------- the rule


def test_a_cell_on_a_sampled_record_takes_the_records_fold_before_its_blocks():
    assignment = _assignment([(0, 0, 0)], records={"r2": 2})
    cells = _assign([_centre(0, 0)], assignment, [(0, "r2", 100.0)])
    assert cells["rule"].tolist() == ["record"]
    assert cells["fold"].tolist() == [2]


def test_records_of_two_folds_take_the_fold_of_the_larger_intersection_and_are_counted():
    assignment = _assignment([(0, 0, 0)], records={"r1": 1, "r3": 3})
    cells = _assign([_centre(0, 0)], assignment, [(0, "r1", 40.0), (0, "r3", 60.0)])
    assert cells["rule"].tolist() == ["mixed"]
    assert cells["fold"].tolist() == [3]

    counts = oof.rule_counts(cells, np.array([90.0]))
    assert counts["mixed"] == {"cells": 1, "unassessed": 0, "hazard_area_m2": 90.0}


def test_a_cell_in_a_sampled_block_on_no_sampled_record_takes_its_blocks_fold():
    assignment = _assignment([(3, 1, 4)], records={"r9": 2})
    # touching a record that was never sampled changes nothing: it is not in the assignment
    cells = _assign([_centre(3, 1)], assignment, [(0, "unsampled", 500.0)])
    assert cells["rule"].tolist() == ["block"]
    assert cells["fold"].tolist() == [4]


def test_a_cell_in_an_empty_block_takes_the_nearest_sampled_blocks_fold_ties_by_block_index():
    # (5, 0) is 2 blocks from both (3, 0) and (7, 0); (3, 0) comes first in block order
    assignment = _assignment([(3, 0, 1), (7, 0, 2), (20, 20, 0)])
    cells = _assign([_centre(5, 0)], assignment)
    assert cells["rule"].tolist() == ["nearest"]
    assert cells["fold"].tolist() == [1]


def test_a_rule_pointing_at_a_skipped_fold_leaves_the_cell_unassessed_and_counted():
    skipped = oof.SKIPPED_FOLD
    assignment = _assignment([(0, 0, skipped), (5, 5, 1)], records={"rs": skipped}, skipped=[0])
    cells = _assign(
        [_centre(0, 0), _centre(9, 9), _centre(5, 5)],
        assignment,
        [(2, "rs", 10.0)],
    )
    assert cells["rule"].tolist() == ["block", "nearest", "record"]
    assert cells["fold"].tolist() == [skipped, 1, skipped]

    counts = oof.rule_counts(cells, np.zeros(3))
    assert counts["block"]["unassessed"] == 1
    assert counts["record"]["unassessed"] == 1
    assert counts["nearest"] == {"cells": 1, "unassessed": 0, "hazard_area_m2": 0.0}


def test_a_rule_four_cell_takes_the_fold_of_the_nearest_sampled_block():
    assignment = _assignment([(0, 0, 3), (10, 0, 4)])
    cells = _assign([_centre(2, 0), _centre(8, 0)], assignment)
    assert cells["rule"].tolist() == ["nearest", "nearest"]
    assert cells["fold"].tolist() == [3, 4]


def test_an_edge_shared_with_a_polygon_is_no_touch():
    squares = shapely.box(np.array([0.0, 10.0]), np.array([0.0, 0.0]), np.array([10.0, 20.0]), np.array([10.0, 10.0]))
    hazards = pd.DataFrame({"geometry": [shapely.box(10.0, 0.0, 30.0, 10.0)]})
    cell_idx, hazard_idx, area = areal.hazard_incidence(squares, hazards)
    # square 0 only shares its east edge with the polygon; square 1 lies inside it
    assert cell_idx.tolist() == [1]
    assert hazard_idx.tolist() == [0]
    assert area.tolist() == [100.0]


# --------------------------------------------------------------------------- through predict


@pytest.fixture
def predicted(scene):
    pipe = Pipeline(scene)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    pipe.run_predict()
    return scene, pipe


def test_a_block_cell_is_scored_by_that_folds_model_on_its_own_features(predicted):
    scene, pipe = predicted
    surface = pd.read_parquet(scene.path("oof_surface"))
    grid = pipe._prediction_grid()
    assert len(surface) == len(grid) * len(scene.models.enabled)
    assert set(surface["rule"]) <= {"record", "mixed", "block", "nearest"}

    block = surface[(surface["rule"] == "block") & (surface["fold"] >= 0)]
    assert len(block)
    feats = F.FeatureBuilder(scene, crs=pipe.crs).transform(grid)
    folds_dir = scene.path("models") / oof.FOLDS_DIR
    for (name, fold), rows in block.groupby(["model", "fold"]):
        bundle = _load_model(folds_dir / f"{name}_fold{fold}.joblib")
        expected = bundle["model"].positive_proba(feats.iloc[rows["cell_id"].to_numpy()][bundle["feature_columns"]])
        np.testing.assert_allclose(rows["score"].to_numpy(), expected, rtol=0, atol=1e-12)


def test_predict_refuses_fold_models_of_another_run(scene):
    pipe = Pipeline(scene)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    path = scene.path("models") / oof.FOLDS_DIR / oof.ASSIGNMENT_NAME
    assignment = json.loads(path.read_text())
    path.write_text(json.dumps({**assignment, "run_id": "0000000000000000-20260101T000000Z"}))
    with pytest.raises(oof.FoldModelError, match="run"):
        pipe.run_predict()

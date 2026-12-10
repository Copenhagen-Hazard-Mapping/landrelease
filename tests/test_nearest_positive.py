# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The baseline ``nearest_positive`` (owner, 2026-12-09): a held-out cell scored by its distance to the nearest
positive record of the training folds. Synthetic data only.

Pinned here: it wins where positives cluster and the features are noise; it is at chance where the held-out fold
lies far from every training record and its positives are spread at random; it never uses a record of the held-out
fold or of a group a held-out row belongs to, and says so when asked to.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import shapely
from sklearn.ensemble import RandomForestClassifier

from landrelease import cell_sample as CS
from landrelease import evaluation as E
from landrelease import nearest_positive as NP

STEP = 100.0


def _square(x: float, y: float, side: float = 60.0) -> shapely.Polygon:
    return shapely.box(x - side / 2, y - side / 2, x + side / 2, y + side / 2)


def _table(points: np.ndarray, keys: list[list[str]], geoms: dict[str, shapely.Geometry], groups: np.ndarray):
    return NP.Table(points[:, 0], points[:, 1], keys, np.asarray(groups), geoms)


def _frame(n: int) -> pd.DataFrame:
    return pd.DataFrame({NP.ROW_COLUMN: np.arange(n)})


# --------------------------------------------------------------------------- distances


def test_the_distance_is_to_the_record_polygon_and_zero_inside_it():
    geoms = np.array([shapely.box(0, 0, 100, 100), shapely.box(1000, 0, 1100, 100)])
    d = NP.distances(np.array([50.0, 300.0, 1050.0, 600.0]), np.array([50.0, 50.0, 250.0, 50.0]), geoms)
    assert d.tolist() == pytest.approx([0.0, 200.0, 150.0, 400.0])


def test_without_a_training_record_every_distance_is_infinite_and_the_score_zero():
    d = NP.distances(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([], dtype=object))
    assert np.isinf(d).all()
    assert NP.score_of(d).tolist() == [0.0, 0.0]
    assert NP.score_of(np.array([0.0, 1000.0])).tolist() == pytest.approx([1.0, 0.5])


# --------------------------------------------------------------------------- what it may use


def test_it_learns_the_records_of_the_positive_training_rows_only():
    points = np.array([[0.0, 0.0], [10.0, 0.0], [5000.0, 0.0], [9000.0, 0.0]])
    keys = [["a"], ["b"], [], ["c"]]
    geoms = {"a": _square(0, 0), "b": _square(10, 0), "c": _square(9000, 0)}
    model = NP.NearestPositive(_table(points, keys, geoms, np.array([0, 0, 1, 2])))
    model.fit(_frame(4).iloc[[0, 1, 2]], np.array([1, 0, 0]))  # b keys a negative row: not a positive record
    assert model.used == frozenset({"a"})
    assert model.positive_proba(_frame(4).iloc[[3]]).tolist() == pytest.approx([NP.score_of(np.array([8970.0]))[0]])


def test_a_held_out_record_among_the_training_records_is_refused():
    points = np.array([[0.0, 0.0], [10.0, 0.0]])
    model = NP.NearestPositive(_table(points, [["a"], ["a"]], {"a": _square(0, 0)}, np.array([0, 1])))
    model.fit(_frame(2).iloc[[0]], np.array([1]))
    with pytest.raises(NP.LeakError, match="held-out"):
        model.positive_proba(_frame(2).iloc[[1]])


def test_a_held_out_row_of_a_training_group_is_refused():
    points = np.array([[0.0, 0.0], [10.0, 0.0]])
    model = NP.NearestPositive(_table(points, [["a"], []], {"a": _square(0, 0)}, np.array([4, 4])))
    model.fit(_frame(2).iloc[[0]], np.array([1]))
    with pytest.raises(NP.LeakError, match="group"):
        model.positive_proba(_frame(2).iloc[[1]])


def test_a_record_without_geometry_is_refused():
    model = NP.NearestPositive(_table(np.zeros((1, 2)), [["gone"]], {}, np.array([0])))
    with pytest.raises(ValueError, match="no geometry"):
        model.fit(_frame(1), np.array([1]))


def test_in_the_cross_validation_no_fold_uses_a_record_it_holds_out():
    """``evaluation.fit_folds`` with the stand-in: every fold's records are those of the other folds' positives."""
    rng = np.random.default_rng(0)
    n_groups, per_group = 10, 6
    groups = np.repeat(np.arange(n_groups), per_group)
    points = np.column_stack([groups * 2000.0 + rng.uniform(0, 500, len(groups)), rng.uniform(0, 500, len(groups))])
    labels = np.tile([1, 1, 0, 0, 0, 0], n_groups)
    keys = [[f"r{g}"] if y else [] for g, y in zip(groups, labels, strict=True)]
    geoms = {f"r{g}": _square(g * 2000.0 + 250, 250, 400) for g in range(n_groups)}
    table = _table(points, keys, geoms, groups)
    run = E.fit_folds(lambda: NP.NearestPositive(table), _frame(len(groups)), labels, groups, n_splits=5, fold_seed=3)
    assert len(run.fits) == 5
    for fit in run.fits:
        held = {f"r{g}" for g in np.unique(groups[fit.test_idx])}
        assert fit.model.used and not fit.model.used & held
        assert fit.model.used == {f"r{g}" for g in range(n_groups)} - held


# --------------------------------------------------------------------------- when it wins and when it cannot


def _grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    return (i.ravel() + 0.5) * STEP, (j.ravel() + 0.5) * STEP


def _capture(score: np.ndarray, ground: np.ndarray, budget: float) -> float:
    sample = CS.CellSample(np.arange(len(score)), np.zeros(len(score)), np.ones(len(score)), ground, float(len(score)))
    return CS.capture(score, sample, [budget])[0]


def test_it_wins_where_positives_cluster_and_the_features_are_noise():
    """Clusters of records; each held-out record lies beside a training record of its cluster. The forest sees noise
    only; the distance ranks the clusters' surroundings first."""
    rng = np.random.default_rng(5)
    cx, cy = _grid(80)
    centres = rng.uniform(800, 7200, size=(6, 2))
    sites = np.vstack([c + rng.normal(0, 120, size=(10, 2)) for c in centres])
    held = np.zeros(len(sites), dtype=bool)
    held[::2] = True  # every second record of each cluster is held out
    train_geoms = np.array([_square(x, y, 150) for x, y in sites[~held]])
    test_geoms = [_square(x, y, 150) for x, y in sites[held]]
    squares = shapely.box(cx - STEP / 2, cy - STEP / 2, cx + STEP / 2, cy + STEP / 2)
    ground = shapely.area(shapely.intersection(squares, shapely.union_all(test_geoms)))
    known = shapely.intersects(squares, shapely.union_all(train_geoms))
    ground[known] = 0.0
    nearest = -NP.distances(cx, cy, train_geoms)
    nearest[known] = np.nan  # ground known at training is not ranked

    noise = rng.normal(size=(len(cx), 3))
    inside = shapely.intersects(squares, shapely.union_all(train_geoms))
    y = inside.astype(int)
    forest = RandomForestClassifier(n_estimators=50, random_state=0).fit(noise, y).predict_proba(noise)[:, 1]
    forest[known] = np.nan
    for budget in (0.05, 0.10):
        assert _capture(nearest, ground, budget) > 0.5
        assert _capture(nearest, ground, budget) > _capture(forest, ground, budget) + 0.3


def test_it_is_at_chance_where_the_held_out_fold_is_far_from_every_training_record():
    """Training records far to the west; the held-out fold's records spread at random: the distance orders the fold
    from west to east, which says nothing about where its records lie."""
    rng = np.random.default_rng(11)
    cx, cy = _grid(60)
    cx = cx + 100_000.0  # the held-out fold, 100 km east of the training records
    train_geoms = np.array([_square(x, y, 200) for x, y in rng.uniform(0, 3000, size=(20, 2))])
    test = np.column_stack([rng.uniform(100_000, 106_000, 300), rng.uniform(0, 6000, 300)])
    squares = shapely.box(cx - STEP / 2, cy - STEP / 2, cx + STEP / 2, cy + STEP / 2)
    ground = shapely.area(shapely.intersection(squares, shapely.union_all([_square(x, y, 60) for x, y in test])))
    nearest = -NP.distances(cx, cy, train_geoms)
    for budget in (0.05, 0.10):
        assert _capture(nearest, ground, budget) == pytest.approx(budget, abs=0.05)

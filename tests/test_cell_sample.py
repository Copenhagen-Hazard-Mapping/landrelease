# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 3, the cell subsample the search scores (owner, 2026-12-01; synthetic and hand-made only).

Written before :mod:`landrelease.cell_sample`. Pinned: every cell with hazard ground is kept, the background is a
seeded draw weighted so that the budgets stay shares of the whole area; with every cell kept, the weighted capture
equals the report's ``positive_area_covered_share`` at each budget; by hand on a small case; cells no model scored
leave the area.
"""

from __future__ import annotations

import numpy as np
import pytest

from landrelease import cell_sample as CS
from landrelease import oof_metrics


def _cells(n=1000, hazards=40, seed=0):
    rng = np.random.default_rng(seed)
    ground = np.zeros(n)
    ground[rng.choice(n, hazards, replace=False)] = rng.uniform(1, 100, hazards)
    return np.arange(10, 10 + n), ground, rng.integers(0, 30, n)


def test_every_ground_cell_is_kept_and_the_background_is_weighted():
    cells, ground, groups = _cells()
    sample = CS.draw(cells, ground, groups, background=96, seed=[42, 0, 2])
    assert set(cells[ground > 0]) <= set(sample.cell.tolist())
    kept_ground = sample.ground > 0
    assert (sample.weight[kept_ground] == 1).all()
    assert (~kept_ground).sum() == 96
    assert sample.weight[~kept_ground] == pytest.approx(np.full(96, 960 / 96))
    assert sample.n_area == 1000
    assert sample.weight.sum() == pytest.approx(1000)
    assert (np.diff(sample.cell) > 0).all()


def test_the_draw_is_seeded():
    cells, ground, groups = _cells()
    a = CS.draw(cells, ground, groups, background=50, seed=[42, 0, 2])
    b = CS.draw(cells, ground, groups, background=50, seed=[42, 0, 2])
    c = CS.draw(cells, ground, groups, background=50, seed=[42, 1, 2])
    assert np.array_equal(a.cell, b.cell)
    assert not np.array_equal(a.cell, c.cell)


def test_no_background_size_or_a_large_one_keeps_every_cell_at_weight_one():
    cells, ground, groups = _cells(n=200)
    for background in (None, 10_000):
        sample = CS.draw(cells, ground, groups, background=background, seed=[1])
        assert np.array_equal(sample.cell, cells)
        assert (sample.weight == 1).all()
        assert np.array_equal(sample.group, groups)


@pytest.mark.parametrize("seed", range(5))
def test_with_every_cell_kept_capture_is_the_reports(seed):
    cells, ground, groups = _cells(n=500, hazards=30, seed=seed)
    score = np.random.default_rng(seed + 100).uniform(0, 1, len(cells))
    score[::7] = 0.5  # ties, broken by position as the report breaks them
    sample = CS.draw(cells, ground, groups, background=None, seed=[seed])
    ours = CS.capture(score, sample)
    assessed = np.ones(len(cells), dtype=bool)
    for budget, value in zip(oof_metrics.BUDGETS, ours, strict=True):
        flagged = np.zeros(len(cells), dtype=bool)
        flagged[oof_metrics.rank_order(score)[: oof_metrics.budget_count(budget, len(cells))]] = True
        assert value == pytest.approx(oof_metrics._covered(ground, assessed, flagged))


def test_capture_by_hand():
    # 4 ground cells (weight 1) and 2 background cells standing for 48 cells each: an area of 100 cells.
    sample = CS.CellSample(
        cell=np.arange(6),
        group=np.zeros(6, dtype=np.int64),
        weight=np.array([1, 1, 1, 1, 48, 48], dtype=float),
        ground=np.array([10.0, 20.0, 30.0, 40.0, 0.0, 0.0]),
        n_area=100,
    )
    score = np.array([0.9, 0.1, 0.8, 0.2, 0.95, 0.05])
    # order: bg(48) 0.95, c0 0.9, c2 0.8, c3 0.2, c1 0.1, bg 0.05; cumulative weights 48, 49, 50, 51, 52, 100
    # 1 % -> 1 cell: nothing fits; 2 % -> 2: nothing; 5 % -> 5: nothing; 10 % -> 10: nothing (the background is first)
    assert CS.capture(score, sample) == [0.0, 0.0, 0.0, 0.0]
    score[4] = 0.0
    # order: c0, c2, c3, c1, bg, bg; cumulative 1, 2, 3, 4, 52, 100
    assert CS.capture(score, sample) == pytest.approx([0.1, 0.4, 1.0, 1.0])
    assert CS.objective(CS.capture(score, sample)) == pytest.approx(0.625)


def test_cells_no_model_scored_leave_the_area():
    cells, ground, groups = _cells(n=300)
    sample = CS.draw(cells, ground, groups, background=50, seed=[3])
    keep = np.ones(len(sample.cell), dtype=bool)
    keep[: len(keep) // 3] = False
    kept = sample.subset(keep)
    assert kept.n_area == pytest.approx(sample.weight[keep].sum())
    assert len(kept.cell) == keep.sum()


def test_a_sample_without_ground_has_no_capture():
    sample = CS.CellSample(np.arange(3), np.zeros(3, dtype=np.int64), np.ones(3), np.zeros(3), 3)
    assert CS.capture(np.array([0.1, 0.2, 0.3]), sample) == [None] * len(oof_metrics.BUDGETS)
    assert CS.objective([None] * 4) is None


def _by_hand():
    sample = CS.CellSample(
        cell=np.arange(6),
        group=np.zeros(6, dtype=np.int64),
        weight=np.array([1, 1, 1, 1, 48, 48], dtype=float),
        ground=np.array([10.0, 20.0, 30.0, 40.0, 0.0, 0.0]),
        n_area=100,
    )
    return sample, np.array([0.9, 0.1, 0.8, 0.2, 0.0, 0.05])


def test_the_flagged_cells_of_a_budget_by_hand():
    sample, score = _by_hand()
    # order: c0, c2, c3, c1, bg 0.05, bg 0.0; cumulative 1, 2, 3, 4, 52, 100; 2 % -> 2 cells: c0 and c2
    assert CS.flagged(score, sample, 0.02).tolist() == [True, False, True, False, False, False]
    assert CS.flagged(score, sample, 0.10).tolist() == [True, True, True, True, False, False]


@pytest.mark.parametrize("budget", oof_metrics.BUDGETS)
def test_the_flagged_cells_hold_the_captured_ground(budget):
    cells, ground, groups = _cells(n=400)
    sample = CS.draw(cells, ground, groups, background=60, seed=[5])
    score = np.random.default_rng(1).random(len(sample.cell))
    score[::7] = np.nan  # unscored cells are never flagged
    flagged = CS.flagged(score, sample, budget)
    assert not flagged[::7].any()
    capture = CS.capture(score, sample, [budget])[0]
    assert sample.ground[flagged].sum() / sample.ground.sum() == pytest.approx(capture, abs=1e-12)


def test_the_tenths_of_the_ranking_by_area():
    sample, score = _by_hand()
    # cumulative weights in rank order 1, 2, 3, 4, 52, 100 of an area of 100: tenths by the cell's cumulative weight
    tenth = CS.tenths(score, sample)
    assert tenth.tolist() == [0, 0, 0, 0, 9, 5]  # cell 4 (score 0.0) ranks last
    score[1] = np.nan
    assert CS.tenths(score, sample)[1] == -1

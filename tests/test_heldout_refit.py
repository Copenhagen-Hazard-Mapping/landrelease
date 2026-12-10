# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The shared refit of the diagnostics after the search (owner, 2026-12-04), on a synthetic tuning set.

Written before :mod:`landrelease.heldout_refit`. Pinned: a stored outer cell sample scored (a) by the block
cross-validation fold models of its seed, each cell by the model of its group's fold, exactly as a seeded repeat
scores the cell, and (b) by the defaults fitted on the outer training rows, exactly the stored held-out score; the
cells left unscored counted; which stored files exist; the highest capture attainable; the per-site view; a sample
without one group.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

from landrelease import cell_sample as CS
from landrelease import heldout_refit as HR
from landrelease import nearest_positive as NP
from landrelease import repeats
from landrelease import tuning as T
from landrelease import tuning_prepare as TP
from landrelease import tuning_spaces as TS
from landrelease.sampling import RECORDS_COL

SEED = 42
PAIRS = [(SEED, f) for f in range(N_OUTER)]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("refit")
    path, cfg = build_run(root)
    set_dir = root / "tuning_set"
    TP.prepare(cfg, set_dir, PAIRS, TP.Settings(km=KM, n_folds=N_OUTER, outer_seed=OUTER_SEED, background=30))
    return path, cfg, set_dir, root


def test_b_is_the_stored_held_out_score_of_the_defaults(prepared):
    path, _, set_dir, _ = prepared
    inputs = T.load_inputs(path, set_dir, SEED, 1, "random_forest")
    expected = T.outer_scores(inputs, TS.to_params("random_forest", TS.trial_zero(inputs.cfg, "random_forest")))
    scores = HR.outer_defaults_scores(inputs)
    assert np.isfinite(scores).all()
    assert CS.capture(scores, inputs.outer) == expected["captures"]


def test_a_scores_each_cell_as_the_seeded_repeat_does(prepared):
    path, cfg, set_dir, root = prepared
    inputs = T.load_inputs(path, set_dir, SEED, 0, "random_forest")
    scores = HR.block_scores(inputs)
    seeded = repeats.repeat_config(cfg, repeats.SEEDED, SEED, ["random_forest"])
    repeat_set, repeat_dir = root / "repeat_set", root / "repeat_set" / "seed_42"
    repeats.prepare(seeded, repeat_set)
    repeats.fit(seeded, repeat_set, repeat_dir, "random_forest", "seed_42")
    repeat = pd.read_parquet(repeat_dir / repeats.PARTS / "random_forest.cells.parquet")["score"].to_numpy()
    expected = repeat[inputs.outer.cell]
    assert np.array_equal(np.isnan(scores), np.isnan(expected))
    assert np.allclose(scores[~np.isnan(scores)], expected[~np.isnan(expected)], rtol=0, atol=1e-12)


def test_cells_of_a_skipped_block_fold_are_left_unscored_and_counted():
    sample = CS.CellSample(np.arange(4), np.array([7, 7, 8, 9]), np.ones(4), np.array([1.0, 0, 0, 2.0]), 4)
    fold_of_group = pd.Series({7: 0, 8: 1, 9: 2})
    cell_fold = HR.cell_block_folds(sample, fold_of_group, scored=[0, 2])
    assert cell_fold.tolist() == [0, 0, -1, 2]
    assert HR.n_unscored(np.array([0.1, 0.2, np.nan, 0.4])) == 1


def test_the_stored_files_are_checked_and_named(prepared):
    _, _, set_dir, _ = prepared
    lines = HR.available(set_dir, [(SEED, 0), (SEED, 3), (1, 0)], ["random_forest"])
    text = "\n".join(lines)
    assert "shared files: prepared.json yes, outer_split.parquet yes, cells.parquet yes, ground.parquet yes" in text
    assert "outer cell samples: 1 of 3 pairs stored; missing: seed 42 fold 3, seed 1 fold 0" in text
    assert "study records: 0 of 3 stored" in text
    assert str(set_dir) not in text


def test_the_highest_capture_attainable_ranks_by_ground():
    weight, ground = np.array([1, 1, 1, 1, 48, 48.0]), np.array([10.0, 20, 30, 40, 0, 0])
    sample = CS.CellSample(np.arange(6), np.zeros(6, dtype=np.int64), weight, ground, 100)
    # budgets 1, 2, 5, 10 % of 100 cells: 1 cell holds 40 of 100, 2 hold 70, 4 or more hold all
    assert HR.highest_capture(sample) == pytest.approx([0.4, 0.7, 1.0, 1.0])


def test_the_per_site_view_counts_sites_with_a_flagged_cell():
    sample = CS.CellSample(np.array([3, 5, 8, 9]), np.zeros(4, dtype=np.int64), np.ones(4), np.ones(4), 4)
    flagged = np.array([True, False, False, True])
    # site 0 touches cells 3 and 5 (3 flagged); site 1 touches 8 only; site 2 touches 9 and 20 (20 not in the sample)
    touch_cell, touch_site = np.array([3, 5, 8, 9, 20]), np.array([0, 0, 1, 2, 2])
    assert HR.site_hits(sample, flagged, touch_cell, touch_site) == (3, 2)
    assert HR.site_hits(sample, flagged, np.array([30]), np.array([0])) == (0, 0)


def test_a_sample_without_one_group_drops_its_cells_and_its_ground():
    sample = CS.CellSample(np.arange(4), np.array([1, 1, 2, 3]), np.array([1, 1, 1, 5.0]), np.array([5.0, 3, 4, 0]), 8)
    group_ground = np.array([5.0, 1.0, 2.0, 0.0])  # the group's ground in each cell; cell 2 holds 2 of it
    kept = HR.without_group(sample, 1, group_ground)
    assert kept.cell.tolist() == [2, 3]
    assert kept.ground.tolist() == [2.0, 0.0]
    assert kept.n_area == pytest.approx(6.0)


def test_the_group_ground_of_a_sample_and_the_largest_group(prepared):
    _, _, set_dir, _ = prepared
    sample, _ = TP.read_sample(set_dir, TP.OUTER, SEED, 0)
    ground = pd.read_parquet(set_dir / TP.SHARED / TP.GROUND)
    largest = HR.largest_group(set_dir)
    sampled = ground[ground["group"] >= 0].groupby("group")["area_m2"].sum()
    assert largest == int(sampled.idxmax())
    per_cell = HR.group_ground(set_dir, sample, largest)
    assert per_cell.shape == sample.ground.shape and (per_cell <= sample.ground + 1e-9).all()
    on = ground[ground["group"] == largest].groupby("cell")["area_m2"].sum()
    assert per_cell.sum() == pytest.approx(float(on.reindex(sample.cell).fillna(0).sum()))


def test_the_stored_defaults_score_is_read_from_the_study_record(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    record = {"outer": {"defaults": {"objective": 0.25}, "best": {"objective": 0.2}}}
    (results / "study_seed42_fold1_lightgbm.json").write_text(json.dumps(record))
    assert HR.stored_defaults(tmp_path, 42, 1, "lightgbm") == 0.25
    assert HR.stored_defaults(tmp_path, 42, 2, "lightgbm") is None


def test_one_block_fit_serves_every_outer_fold_of_its_seed(prepared):
    path, _, set_dir, _ = prepared
    fits = {}
    first = HR.score_pair(path, set_dir, SEED, 0, "lightgbm", fits)
    assert list(fits) == [(SEED, "lightgbm")]
    cached = fits[(SEED, "lightgbm")]
    second = HR.score_pair(path, set_dir, SEED, 1, "lightgbm", fits)
    assert fits[(SEED, "lightgbm")] is cached
    fresh = HR.block_scores(T.load_inputs(path, set_dir, SEED, 1, "lightgbm"))
    assert np.array_equal(np.isnan(second.block), np.isnan(fresh))
    assert np.allclose(second.block[~np.isnan(fresh)], fresh[~np.isnan(fresh)], rtol=0, atol=1e-12)
    assert len(first.block) == len(first.sample.cell)


def test_the_held_out_score_alone_fits_no_block_cv(prepared):
    path, _, set_dir, _ = prepared
    alone = HR.score_held_out(path, set_dir, SEED, 2, "random_forest")
    both = HR.score_pair(path, set_dir, SEED, 2, "random_forest", {})
    assert alone.block is None
    assert np.array_equal(alone.outer, both.outer)


# --------------------------------------------------------------------------- added 2026-12-04 (owner, items B and C)


def test_the_random_expectation_of_the_sites_found():
    weight = np.array([1, 1, 1, 97.0])
    sample = CS.CellSample(np.array([3, 5, 8, 9]), np.zeros(4, dtype=np.int64), weight, np.ones(4), 100)
    # 10 % of 100 cells flags 10: each cell at chance 0.1, a cell of weight w standing for w cells. Site 0 has two
    # cells of weight 1, site 1 one, site 2 the cell of weight 97 (its cell 20 is not in the sample)
    touch_cell, touch_site = np.array([3, 5, 8, 9, 20]), np.array([0, 0, 1, 2, 2])
    n, expected = HR.site_chance(sample, 0.10, touch_cell, touch_site)
    assert n == 3
    assert expected == pytest.approx((1 - 0.9**2) + 0.1 + (1 - 0.9**97))
    assert HR.site_chance(sample, 0.10, np.array([30]), np.array([0])) == (0, 0.0)


def test_the_random_expectation_counts_a_site_cell_once():
    sample = CS.CellSample(np.array([3]), np.zeros(1, dtype=np.int64), np.ones(1), np.ones(1), 100)
    n, expected = HR.site_chance(sample, 0.05, np.array([3, 3]), np.array([0, 0]))
    assert n == 1 and expected == pytest.approx(0.05)


def test_pooled_samples_are_sorted_by_cell_with_their_scores():
    a = CS.CellSample(np.array([2, 7]), np.array([1, 1]), np.array([1.0, 3]), np.array([5.0, 0]), 4)
    b = CS.CellSample(np.array([0, 5]), np.array([2, 2]), np.array([1.0, 1]), np.array([0.0, 2]), 2)
    pooled, order = HR.pool([a, b])
    assert pooled.cell.tolist() == [0, 2, 5, 7]
    assert pooled.group.tolist() == [2, 1, 2, 1] and pooled.weight.tolist() == [1, 1, 1, 3]
    assert pooled.ground.tolist() == [0, 5, 2, 0] and pooled.n_area == pytest.approx(6.0)
    assert np.concatenate([np.array([0.9, 0.1]), np.array([0.3, 0.4])])[order].tolist() == [0.3, 0.9, 0.4, 0.1]


def test_category_codes_are_the_sorted_labels_and_missing_last():
    codes, labels = HR.category_codes(pd.Series(["uxo", None, "mine", "uxo"]))
    assert labels == ["mine", "uxo"]
    assert codes.tolist() == [1, 2, 0, 1]


def test_the_ground_of_each_category_is_its_records_union():
    import geopandas as gpd
    from shapely.geometry import box

    squares = np.array([box(0, 0, 10, 10), box(10, 0, 20, 10)], dtype=object)
    records = gpd.GeoDataFrame(
        geometry=[box(0, 0, 4, 10), box(2, 0, 6, 10), box(5, 0, 15, 10)]  # 0 and 1 overlap; 2 overlaps 1
    )
    ground = HR.category_ground(squares, records, np.array([0, 0, 1]))
    got = {(int(r.cell), int(r.category)): r.area_m2 for r in ground.itertuples()}
    # category 0: the union of 0 and 1, x 0..6 -> 60 in cell 0; category 1: x 5..15 -> 50 in cell 0, 50 in cell 1
    assert got == pytest.approx({(0, 0): 60.0, (0, 1): 50.0, (1, 1): 50.0})


def test_the_categorical_attributes_take_a_maximum():
    import geopandas as gpd
    from shapely.geometry import Point

    records = gpd.GeoDataFrame(
        {"_record_id": ["r1", "r2", "r3", "r4"], "two": list("abab"), "three": list("abca")},
        geometry=[Point(0, 0)] * 4,
    )
    assert HR.categorical_attributes(records, 3) == ["two", "three"]
    assert HR.categorical_attributes(records, 2) == ["two"]


# --------------------------------------------------------------------------- added 2026-12-04 (owner, item 1b)


def _reference_ground(squares, records, codes):
    """The definition, slowly: per category and square, the area of the category's union inside the square."""
    import shapely

    out = {}
    for c in np.unique(codes):
        union = shapely.union_all(np.asarray(records.geometry.to_numpy())[codes == c])
        for i, square in enumerate(squares):
            area = shapely.area(shapely.intersection(square, union))
            if area > 0:
                out[(i, int(c))] = area
    return out


def test_the_ground_per_category_from_each_records_cells_equals_the_union_per_category():
    import geopandas as gpd
    import shapely
    from shapely.geometry import box

    rng = np.random.default_rng(3)
    squares = np.array([box(x, y, x + 10, y + 10) for x in range(0, 60, 10) for y in range(0, 40, 10)], dtype=object)
    centres = rng.uniform(0, 55, (40, 2)) * [1, 40 / 60]
    geoms = [shapely.buffer(shapely.Point(x, y), r) for (x, y), r in zip(centres, rng.uniform(1, 9, 40), strict=True)]
    records = gpd.GeoDataFrame(geometry=geoms)  # overlapping within and across categories
    codes = rng.integers(0, 3, 40)
    cells = HR.record_cells(squares, records)
    got = HR.ground_by_category(cells, codes)
    got = {(int(r.cell), int(r.category)): r.area_m2 for r in got.itertuples()}
    expected = _reference_ground(squares, records, codes)
    assert got.keys() == expected.keys()
    assert [got[k] for k in sorted(got)] == pytest.approx([expected[k] for k in sorted(expected)], rel=1e-9)
    assert HR.category_ground(squares, records, codes).shape[0] == len(expected)


def test_the_record_cells_are_computed_once_for_every_attribute():
    import geopandas as gpd
    from shapely.geometry import box

    squares = np.array([box(0, 0, 10, 10), box(10, 0, 20, 10)], dtype=object)
    records = gpd.GeoDataFrame(geometry=[box(0, 0, 4, 10), box(2, 0, 6, 10), box(5, 0, 15, 10)])
    cells = HR.record_cells(squares, records)
    assert sorted(zip(cells.cell.tolist(), cells.row.tolist(), strict=True)) == [(0, 0), (0, 1), (0, 2), (1, 2)]
    one = HR.ground_by_category(cells, np.array([0, 0, 1]))
    other = HR.ground_by_category(cells, np.array([0, 1, 1]))
    assert one["area_m2"].sum() == pytest.approx(60 + 100)
    assert other["area_m2"].sum() == pytest.approx(40 + 130)  # category 1: x 2..15 -> 80 + 50


# --------------------------------------------------------------------------- the nearest-positive baseline (2026-12-09)


def _cell_xy(cfg, sample: CS.CellSample) -> tuple[np.ndarray, np.ndarray]:
    grid = repeats._cached_grid(cfg)
    return grid["x"].to_numpy()[sample.cell], grid["y"].to_numpy()[sample.cell]


def test_nearest_positive_on_a_held_out_region_uses_the_outer_training_records_only(prepared):
    """b: the distance to the positive records of the buffered outer training rows; none of the held-out fold."""
    path, cfg, set_dir, _ = prepared
    scored = HR.score_pair(path, set_dir, SEED, 2, NP.NAME, {})
    inputs = T.load_inputs(path, set_dir, SEED, 2, "random_forest")
    clean = inputs.rows.clean
    train = T._buffered(inputs, inputs.outer_train, inputs.outer_test)
    pairs = zip(clean[RECORDS_COL].iloc[train], clean["label"].iloc[train], strict=True)
    keys = {k for keys, y in pairs if y for k in keys}
    held = {k for keys in clean[RECORDS_COL].iloc[inputs.outer_test] for k in keys}
    assert keys and not keys & held
    geoms = NP.record_geometries(cfg, repeats._cached_grid(cfg).crs)
    x, y = _cell_xy(cfg, scored.sample)
    expected = -NP.distances(x, y, np.array([geoms[k] for k in sorted(keys)], dtype=object))
    assert scored.model == NP.NAME and scored.stored is None
    assert np.allclose(scored.outer, expected, rtol=0, atol=1e-9)


def test_nearest_positive_under_block_cv_scores_each_cell_by_its_groups_fold(prepared):
    """a: each cell by the records of the folds that did not hold its group out, as the repeat's baseline does."""
    path, _, set_dir, _ = prepared
    scored = HR.score_pair(path, set_dir, SEED, 0, NP.NAME, {})
    assert scored.block is not None and np.isfinite(scored.block).any()
    assert (scored.block[np.isfinite(scored.block)] <= 0).all()  # minus a distance
    assert HR.n_unscored(scored.block) < len(scored.block)

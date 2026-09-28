# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Cross-validation groups: connected components over blocks and hazard records.

A block is linked to every record it holds a point of; two records are linked when their polygons
overlap with positive area. Each component is one group, so no record and no block falls in two
folds. A group above 10 % of the rows is refused rather than capped - a cap would split it and
re-open the leak. The dead zone between folds stays at the edges between groups, never inside one.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from landrelease import evaluation as E
from landrelease import records, sampling

CRS = "EPSG:32638"


def _layer(polygons, ids) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({records.RECORD_ID_COL: list(ids)}, geometry=list(polygons), crs=CRS)


def test_two_blocks_linked_by_one_record_become_one_group_and_an_unlinked_block_stays_alone():
    blocks = np.array([0, 1, 2])
    keys = [["A"], ["A"], []]

    assert records.record_groups(blocks, keys, []).tolist() == [0, 0, 1]


def test_records_bridged_by_a_third_that_holds_no_point_merge_with_their_blocks():
    """A = [0, 100], C = [50, 1050], B = [1000, 1100] along x: A and B meet only through C."""
    layer = _layer([box(0, 0, 100, 100), box(1000, 0, 1100, 100), box(50, 0, 1050, 100)], ["A", "B", "C"])
    pairs = records.overlapping_record_pairs(layer)

    assert pairs == [("A", "C"), ("B", "C")]
    assert records.record_groups(np.array([0, 1, 2]), [["A"], ["B"], []], pairs).tolist() == [0, 0, 1]


def test_two_records_sharing_only_an_edge_do_not_link():
    layer = _layer([box(0, 0, 100, 100), box(100, 0, 200, 100)], ["A", "D"])

    assert records.overlapping_record_pairs(layer) == []


def test_a_chain_of_blocks_linked_pairwise_merges_into_one():
    blocks = np.array([0, 1, 1, 2, 3])
    keys = [["A"], ["A"], ["B"], ["B"], []]

    assert records.record_groups(blocks, keys, []).tolist() == [0, 0, 0, 0, 1]


def test_without_record_keys_the_groups_are_the_blocks_exactly():
    blocks = np.array([3, 0, 2, 0, 1])

    assert records.record_groups(blocks, [[]] * 5, []).tolist() == [3, 0, 2, 0, 1]


def test_a_group_above_ten_percent_of_the_rows_is_refused_naming_it_and_its_size():
    over = np.array([0] * 11 + list(range(1, 90)))
    at_limit = np.array([0] * 10 + list(range(1, 91)))

    with pytest.raises(ValueError, match=r"group 0 holds 11 of 100 rows \(11\.0 %\).*limit of 10 rows"):
        records.refuse_oversized_groups(over)
    records.refuse_oversized_groups(at_limit)


def test_the_dead_zone_applies_between_groups_and_never_inside_one():
    """Blocks 0 | 1 | 2 along x, 1 km each; blocks 0 and 1 are one group, block 2 another.

    The grid anchors at the smallest x, 0. Two training rows 10 m from an edge: one beside block 1
    (its own group), one beside block 2 (the test group). Only the second is dropped.
    """
    x = np.array([0.0, 990.0, 1990.0, 2500.0])
    y = np.array([500.0, 500.0, 500.0, 500.0])
    groups = np.array([0, 0, 0, 1])
    grid = E.BlockGrid.build(x, y, groups, 1000.0)

    assert grid.training_rows(np.array([0, 1, 2]), {1}, 50.0).tolist() == [0, 1]


def test_no_record_and_no_block_is_split_across_folds_on_a_synthetic_scene(scene):
    from landrelease.pipeline import Pipeline

    samples = Pipeline(scene).run_sampling()
    folds_of_record: dict[str, set[int]] = {}
    for key, fold in zip(samples[sampling.RECORDS_COL], samples[sampling.FOLD_COL]):
        for record in key:
            folds_of_record.setdefault(record, set()).add(int(fold))

    assert folds_of_record, "the scene must key records, or this test proves nothing"
    assert all(len(f) == 1 for f in folds_of_record.values())
    assert (samples.groupby(sampling.BLOCK_COL)[sampling.FOLD_COL].nunique() == 1).all()
    assert (samples.groupby(sampling.GROUP_COL)[sampling.FOLD_COL].nunique() == 1).all()


def test_training_refuses_a_recorded_split_whose_largest_group_exceeds_the_limit(scene):
    from landrelease.pipeline import Pipeline

    pipe = Pipeline(scene)
    features = pipe.run_features(pipe.run_sampling())
    rows = np.arange(len(features))
    features[sampling.GROUP_COL] = np.where(rows < len(features) // 5, 0, rows)

    with pytest.raises(ValueError, match=r"group 0 holds"):
        pipe._block_groups(features)


# --------------------------------------------------------------------------- what the artefacts say


def test_cross_validation_records_the_group_count_and_the_largest_group():
    """One group of 30 rows and 70 singletons: 71 groups, the largest 30 rows."""
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    y = np.tile([0, 1], 50)
    groups = np.array([0] * 30 + list(range(1, 71)))
    res = E.spatial_cross_validate(
        lambda: RandomForestClassifier(n_estimators=10, random_state=0), X, y, groups, n_splits=3
    )

    assert res["n_groups"] == 71
    assert res["largest_group_rows"] == 30


def test_the_metrics_document_says_what_a_group_is_and_names_the_largest_group():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "metrics.md").read_text()
    n_groups_row = next(line for line in text.splitlines() if line.startswith("| `n_groups`"))

    assert "hazard record" in n_groups_row and "block" in n_groups_row
    assert "| `largest_group_rows` |" in text

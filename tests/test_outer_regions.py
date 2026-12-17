# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The nested search's outer split by region (owner, 2026-12-01: grid 100 km, 5 folds, seed 42; synthetic only).

Written before :mod:`landrelease.outer_regions`. Pinned: a group goes whole to the region holding most of its rows;
the outer folds are the seeded balanced assignment of whole regions, the same as ``scripts/region_counts.py`` gave
the owner; cells and the unsampled ground follow their group; the split survives a round trip through its file.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

from landrelease import oof_metrics, repeats
from landrelease import outer_regions as OR
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    _, cfg = build_run(tmp_path_factory.mktemp("outer"))
    return repeats.training_rows(Pipeline(cfg))


@pytest.fixture(scope="module")
def counts_script():
    spec = importlib.util.spec_from_file_location("region_counts_for_outer", REPO / "scripts" / "region_counts.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["region_counts_for_outer"] = module
    spec.loader.exec_module(module)
    return module


def _split(rows) -> OR.OuterSplit:
    clean = rows.clean
    return OR.OuterSplit.build(clean["x"].to_numpy(), clean["y"].to_numpy(), rows.groups, KM, N_OUTER, OUTER_SEED)


def test_grid_regions_are_squares_from_the_lower_left_corner():
    x = np.array([10.0, 99_999.0, 100_010.0, 250_000.0])
    y = np.array([5.0, 5.0, 5.0, 120_000.0])
    region = OR.grid_regions(x, y, 100)
    assert region[0] == region[1] != region[2]
    assert len(set(region.tolist())) == 3


def test_a_group_goes_whole_to_its_majority_region_ties_to_the_lower():
    of_group, split = OR.group_regions(np.array([1, 1, 1, 2, 2, 3, 5, 5]), np.array([10, 10, 20, 30, 30, 20, 9, 4]))
    assert of_group.to_dict() == {1: 10, 2: 30, 3: 20, 5: 4}
    assert split == 2


def test_every_group_has_one_fold_and_every_fold_has_rows(rows):
    split = _split(rows)
    folds = split.fold_of(rows.groups)
    assert set(np.unique(folds).tolist()) == set(range(N_OUTER))
    per_group = pd.Series(folds).groupby(rows.groups).nunique()
    assert (per_group == 1).all()


def test_the_split_is_the_one_the_region_counts_gave(rows, counts_script):
    split = _split(rows)
    frame = rows.clean[["x", "y"]].assign(group=rows.groups, label=rows.clean["label"]).reset_index(drop=True)
    region = counts_script.grid_regions(frame["x"].to_numpy(), frame["y"].to_numpy(), KM)
    reading = counts_script.read("grid", frame, region, None, N_OUTER, OUTER_SEED)
    folds = split.fold_of(rows.groups)
    rows_per_fold = pd.Series(folds).value_counts().sort_index()
    assert rows_per_fold.tolist() == reading.folds["rows"].tolist()
    assert split.n_regions == reading.n_regions and split.n_split_groups == reading.n_split


def test_the_split_is_reproducible(rows):
    assert _split(rows).frame().equals(_split(rows).frame())


def test_the_unsampled_ground_and_unknown_groups_have_no_fold(rows):
    split = _split(rows)
    assert split.fold_of(np.array([oof_metrics.UNSAMPLED_GROUP, 10**9])).tolist() == [OR.NO_FOLD, OR.NO_FOLD]


def test_the_split_survives_its_file(rows, tmp_path):
    split = _split(rows)
    path = tmp_path / "outer_split.parquet"
    split.write(path)
    again = OR.OuterSplit.read(path)
    assert again.frame().equals(split.frame())
    assert (again.km, again.n_folds, again.seed, again.n_split_groups) == (
        split.km,
        split.n_folds,
        split.seed,
        split.n_split_groups,
    )
    assert again.fold_of(rows.groups).tolist() == split.fold_of(rows.groups).tolist()


def test_too_few_regions_for_the_folds_is_refused(rows):
    clean = rows.clean
    with pytest.raises(ValueError, match="region"):
        OR.OuterSplit.build(clean["x"].to_numpy(), clean["y"].to_numpy(), rows.groups, 10_000, N_OUTER, OUTER_SEED)


def test_the_largest_group_and_its_fold_are_named(rows):
    split = _split(rows)
    sizes = pd.Series(rows.groups).value_counts()
    largest = int(sizes.index[sizes.to_numpy() == sizes.max()].min())
    assert split.largest_group_fold(rows.groups) == int(split.fold_of(np.array([largest]))[0])

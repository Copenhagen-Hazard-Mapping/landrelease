# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/fold_errors.py``: error analysis of one outer fold and the largest group (owner, 2026-12-04).

Written before the script. Pinned: the share of the largest group's hazard ground, and of the fold's other hazard
ground, in each tenth of the fold's score ranking; the capture without the largest group; the per-site view; per
feature the group's median as a percentile of the other hazard cells, the 10 that differ most, and the missing
shares; the group's records and sites; the categorical attributes of the records as shares with category indices,
labels and attribute names only with ``--show-labels``; and no path in the output.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

from landrelease import tuning_prepare as TP

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("fold_errors", REPO / "scripts" / "fold_errors.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["fold_errors"] = module
    spec.loader.exec_module(module)
    return module


E = _load()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("fold_errors")
    path, cfg = build_run(root)
    set_dir = root / "tuning_set"
    pairs = [(42, f) for f in range(N_OUTER)]
    TP.prepare(cfg, set_dir, pairs, TP.Settings(km=KM, n_folds=N_OUTER, outer_seed=OUTER_SEED, background=30))
    return path, set_dir, root


def test_the_shares_of_ground_per_tenth():
    tenth = np.array([0, 0, 3, 9, -1])
    ground = np.array([1.0, 3.0, 2.0, 4.0, 10.0])  # the unscored cell's ground is in no tenth
    shares = E.tenth_shares(tenth, ground)
    assert shares == pytest.approx([0.4, 0, 0, 0.2, 0, 0, 0, 0, 0, 0.4])
    assert E.tenth_shares(tenth, np.zeros(5)) == [None] * 10


def test_the_percentile_of_the_groups_median_among_the_others():
    others = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    # median 3 of the group: below it 2 of 4, at it 1 of 4: the midpoint 2.5 of 4 -> 62.5
    assert E.percentile_of(np.array([2.0, 3.0, 9.0, np.nan]), others) == pytest.approx(62.5)
    assert E.percentile_of(np.array([np.nan]), others) is None


def test_the_features_differing_most_and_the_missing_shares():
    group = pd.DataFrame({"a": [10.0, 11, 12], "b": [2.0, 2.5, np.nan], "cat_x": ["p", "q", "p"]})
    others = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [1.0, 2, 3, 4], "cat_x": ["p", None, "q", "q"]})
    rows = E.feature_rows(group, others)
    assert [r.name for r in rows][:2] == ["a", "b"]  # a: percentile 100 (50 from the middle); b: 2.25 -> 50
    a = rows[0]
    assert a.percentile == pytest.approx(100.0) and a.missing_group == 0 and a.missing_others == 0
    cat = next(r for r in rows if r.name == "cat_x")
    assert cat.percentile is None and cat.missing_others == pytest.approx(0.25)
    assert next(r for r in rows if r.name == "b").missing_group == pytest.approx(1 / 3)


def test_the_categories_are_printed_as_indices_unless_labels_are_shown():
    values = pd.Series(["mine", "uxo", None, "mine"])
    in_group = np.array([True, True, True, False])
    hidden = E.category_text(values, in_group, show_labels=False)
    assert hidden == "group [0] 0.3333, [1] 0.3333, [missing] 0.3333; others [0] 1.0000, [1] 0.0000, [missing] 0.0000"
    shown = E.category_text(values, in_group, show_labels=True)
    assert "mine [0] 0.3333" in shown and "uxo [1] 0.3333" in shown


def test_the_categorical_attributes_are_the_few_valued_text_columns():
    records = gpd.GeoDataFrame(
        {
            "_record_id": ["r1", "r2", "r3", "r4"],
            "kind": ["a", "b", "a", "a"],
            "note": ["x1", "x2", "x3", "x4"],  # one value per record: not categorical
            "depth": [1.0, 2.0, 3.0, 4.0],
            "geometry": [Point(0, 0)] * 4,
        }
    )
    assert E.categorical_attributes(records) == ["kind"]


def test_the_report_names_no_label_without_the_option(prepared, capsys):
    path, set_dir, root = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    assert E.main(argv + ["--fold", "1"]) == 0
    out = capsys.readouterr().out
    assert "largest group (by hazard ground): share of all hazard ground" in out
    assert "outer fold 1 | random_forest | largest group's hazard ground by tenth of the ranking" in out
    assert "other hazard ground of the fold by tenth" in out
    assert "capture without the largest group" in out
    assert "sites found" in out
    assert "outer fold 1 | random_forest | sites found at random (expected share per budget)" in out
    assert "features differing most" in out and "missing share per feature" in out
    assert "records in the largest group" in out
    assert "attribute 1:" in out or "no categorical attribute" in out
    assert str(root) not in out

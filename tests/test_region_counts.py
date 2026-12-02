# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/region_counts.py``: candidate held-out regions for the leave-region-out outer split (synthetic only).

Written before the script (owner, 2026-12-01). Pinned: a cross-validation group is never cut by a region; rows,
positives and hazard ground are counted once each; the outer folds are the seeded balanced assignment of whole
regions; the owner's two criteria read as yes or no; nothing printed names a path; fewer regions than folds is said,
not raised.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import _small_config_dict
from shapely.geometry import box

from landrelease import cell_features, folds, oof_metrics, outer_regions, repeat_runner, repeats
from landrelease.config import load_config
from landrelease.pipeline import Pipeline
from landrelease.sampling import LABEL_COL

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rc():
    spec = importlib.util.spec_from_file_location("region_counts", REPO / "scripts" / "region_counts.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["region_counts"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A synthetic run with one seeded repeat set, for its ``shared/ground_by_group.parquet``."""
    logging.disable(logging.WARNING)
    try:
        d = _small_config_dict()
        d["models"]["enabled"] = ["logistic_regression"]
        d["evaluation"]["permutation_importance"] = {"enabled": False}
        path = tmp_path_factory.mktemp("regions") / "configs" / "run.yaml"
        path.parent.mkdir(parents=True)
        path.write_text(yaml.safe_dump(d))
        cfg = load_config(path)
        pipe = Pipeline(cfg)
        pipe.generate_synthetic()
        pipe.run_all()
        cell_features.build(cfg)
        set_dir = repeat_runner.run_set(path, repeats.SEEDED, [42], workers=1, name="regions")
        return path, cfg, set_dir
    finally:
        logging.disable(logging.NOTSET)


def _frame(rc, cfg):
    return rc.sample_frame(Pipeline(cfg))


def _ground(rc, set_dir):
    return rc.group_ground(set_dir)


def test_a_group_goes_whole_to_the_region_holding_most_of_its_rows(rc):
    frame = pd.DataFrame({"group": [1, 1, 1, 2, 2, 3], "x": 0.0, "y": 0.0, LABEL_COL: 0})
    region = np.array([10, 10, 20, 30, 30, 20])
    of_group, split = rc.group_regions(frame["group"].to_numpy(), region)
    assert of_group.to_dict() == {1: 10, 2: 30, 3: 20}
    assert split == 1


def test_a_tie_between_regions_goes_to_the_lower_region(rc):
    of_group, split = rc.group_regions(np.array([5, 5]), np.array([9, 4]))
    assert of_group.to_dict() == {5: 4}
    assert split == 1


def test_grid_regions_are_squares_of_the_given_size(rc):
    x = np.array([0.0, 99_999.0, 100_000.0, 250_000.0])
    y = np.array([0.0, 0.0, 0.0, 120_000.0])
    region = rc.grid_regions(x, y, 100)
    assert region[0] == region[1]
    assert len(set(region.tolist())) == 3


def test_every_row_positive_and_group_is_counted_once(rc, run):
    _, cfg, set_dir = run
    frame = _frame(rc, cfg)
    for region in (rc.grid_regions(frame["x"].to_numpy(), frame["y"].to_numpy(), 1), rc.cluster_regions(frame, 4, 42)):
        reading = rc.read("unit", frame, region, _ground(rc, set_dir), 3, 42)
        assert int(reading.rows.sum()) == len(frame)
        assert int(reading.positives.sum()) == int((frame[LABEL_COL] == 1).sum())
        assert reading.n_groups == frame["group"].nunique()
        assert int(reading.folds["rows"].sum()) == len(frame)
        assert reading.folds["ground_share"].sum() == pytest.approx(1.0)


def test_the_outer_folds_are_the_seeded_assignment_of_whole_regions(rc, run):
    _, cfg, _ = run
    frame = _frame(rc, cfg)
    region = rc.cluster_regions(frame, 5, 42)
    reading = rc.read("unit", frame, region, None, 3, 42)
    of_group, _ = rc.group_regions(frame["group"].to_numpy(), region)
    per_row = frame["group"].map(of_group).to_numpy()
    expected = folds.seeded_group_folds(per_row, 3, 42)
    positives = pd.Series(frame[LABEL_COL].to_numpy() == 1).groupby(expected).sum()
    assert reading.folds["positives"].tolist() == positives.tolist()
    assert reading.folds["ground_share"].isna().all()


def test_the_ground_comes_from_the_set_without_the_unsampled_ground(rc, run):
    _, _, set_dir = run
    ground = _ground(rc, set_dir)
    table = pd.read_parquet(set_dir / repeats.SHARED / repeats.GROUND)
    sampled = table[table["group"] != oof_metrics.UNSAMPLED_GROUP]
    assert oof_metrics.UNSAMPLED_GROUP not in ground.index
    assert ground.sum() == pytest.approx(sampled["area_m2"].sum())


def test_the_criteria_read_yes_and_no(rc):
    folds_table = pd.DataFrame({"rows": [10, 10], "positives": [30, 29], "ground_share": [0.4, 0.6]})
    reading = rc.Reading("unit", 4, 0, 4, pd.Series([5, 5, 5, 5]), pd.Series([15, 15, 15, 14]), None, folds_table)
    text = "\n".join(rc.lines(reading, 30, 0.4))
    assert "no fold with fewer than 30 positives: no" in text
    assert "no fold above 0.40 of the hazard ground: no" in text
    ok = rc.Reading("unit", 4, 0, 4, pd.Series([5] * 4), pd.Series([15] * 4), None, folds_table.assign(positives=30))
    assert "no fold with fewer than 30 positives: yes" in "\n".join(rc.lines(ok, 30, 0.6))


def test_fewer_regions_than_folds_is_said_not_raised(rc, run):
    _, cfg, _ = run
    frame = _frame(rc, cfg)
    reading = rc.read("unit", frame, np.zeros(len(frame), dtype=np.int64), None, 3, 42)
    assert reading.folds is None
    assert any("not possible" in line for line in rc.lines(reading, 30, 0.4))


def test_units_from_a_file_put_every_sample_in_the_nearest_unit(rc, run, tmp_path):
    _, cfg, _ = run
    frame = _frame(rc, cfg)
    pipe = Pipeline(cfg)
    x0, y0, x1, y1 = frame["x"].min(), frame["y"].min(), frame["x"].max(), frame["y"].max()
    mid = (x0 + x1) / 2
    units = gpd.GeoDataFrame(geometry=[box(x0, y0, mid, y1), box(mid + 1, y0, x1 + 1, y1)], crs=pipe.crs)
    path = tmp_path / "units.gpkg"
    units.to_file(path)
    region = rc.unit_regions(frame["x"].to_numpy(), frame["y"].to_numpy(), pipe.crs, path)
    assert len(region) == len(frame)
    assert set(region.tolist()) <= {0, 1}


def test_the_command_prints_counts_and_no_path(rc, run, capsys):
    path, cfg, set_dir = run
    argv = ["--config", str(path), "--set", str(set_dir), "--grid-km", "1", "--clusters", "4", "--folds", "3"]
    assert rc.main(argv) == 0
    out = capsys.readouterr().out
    assert "grid 1 km:" in out and "k-means of group centres, k=4:" in out
    assert "/" not in out and str(cfg.root) not in out


def test_the_command_refuses_a_bad_size(rc, run):
    path, _, _ = run
    with pytest.raises(SystemExit) as stopped:
        rc.main(["--config", str(path), "--grid-km", "0"])
    assert stopped.value.code == 2


def test_the_regions_are_those_of_the_outer_split(rc):
    """The script counts the regions the nested search holds out: one implementation (owner, 2026-12-02)."""
    assert rc.grid_regions is outer_regions.grid_regions
    assert rc.group_regions is outer_regions.group_regions

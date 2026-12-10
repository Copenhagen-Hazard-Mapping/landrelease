# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A year for each hazard record (owner, 2026-12-09): the ``site_year`` of the dated site holding 90 % or more of
the record's area, the earliest when several qualify, empty when none does; the site's ``devices_found`` beside it.
Synthetic data only."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import yaml
from conftest import SCENE_CRS, _small_config_dict

from landrelease import cli
from landrelease import record_years as RY


def _records(*geoms: shapely.Geometry) -> gpd.GeoDataFrame:
    ids = [f"r{i}" for i in range(len(geoms))]
    return gpd.GeoDataFrame({"source_id": ids, "label_state": "positive"}, geometry=list(geoms), crs=SCENE_CRS)


def _sites(rows: list[tuple[shapely.Geometry, float | None, float | None]]) -> gpd.GeoDataFrame:
    geoms, years, devices = zip(*rows, strict=True)
    return gpd.GeoDataFrame(
        {
            "site_year": pd.array(years, dtype="Float64"),
            "site_end_year": pd.array([None] * len(rows), dtype="Float64"),
            "devices_found": pd.array(devices, dtype="Float64"),
            "site_kind": "clearedArea",
        },
        geometry=list(geoms),
        crs=SCENE_CRS,
    )


BOX = shapely.box(0, 0, 100, 100)


def test_a_site_holding_the_record_gives_its_year_and_devices():
    table = RY.record_years(_records(BOX), _sites([(shapely.box(-10, -10, 110, 110), 2012, 3)]))
    assert table["record_id"].tolist() == ["r0"]
    assert table["record_year"].tolist() == [2012] and table["record_devices"].tolist() == [3]
    assert table["record_site_share"].tolist() == pytest.approx([1.0])


def test_when_two_sites_qualify_the_earliest_year_is_taken_with_that_sites_devices():
    sites = _sites([(shapely.box(-5, -5, 105, 105), 2016, 0), (shapely.box(-1, -1, 101, 101), 2009, 7)])
    table = RY.record_years(_records(BOX), sites)
    assert table["record_year"].tolist() == [2009] and table["record_devices"].tolist() == [7]


def test_when_no_site_holds_enough_of_the_record_the_year_stays_empty():
    half = shapely.box(50, -10, 200, 110)  # half of the record
    table = RY.record_years(_records(BOX, shapely.box(1000, 0, 1100, 100)), _sites([(half, 2011, 2)]))
    assert table["record_year"].isna().all() and table["record_devices"].isna().all()
    assert table["record_site_share"].tolist()[0] == pytest.approx(0.5)


def test_the_share_needed_is_a_setting_and_ninety_per_cent_counts():
    sites = _sites([(shapely.box(10, 0, 110, 100), 2005, 1)])  # 90 % of the record
    assert RY.record_years(_records(BOX), sites)["record_year"].tolist() == [2005]
    assert RY.record_years(_records(BOX), sites, min_share=0.95)["record_year"].isna().all()
    assert RY.record_years(_records(BOX), sites, min_share=0.4)["record_year"].tolist() == [2005]
    with pytest.raises(ValueError, match="share"):
        RY.record_years(_records(BOX), sites, min_share=0.0)


def test_a_qualifying_site_without_a_year_gives_none_and_does_not_hide_a_dated_one():
    sites = _sites([(shapely.box(-1, -1, 101, 101), None, 4), (shapely.box(-2, -2, 102, 102), 2018, None)])
    table = RY.record_years(_records(BOX), sites)
    assert table["record_year"].tolist() == [2018] and table["record_devices"].isna().all()
    only_undated = RY.record_years(_records(BOX), sites.iloc[[0]])
    assert only_undated["record_year"].isna().all()


def test_a_layer_whose_record_ids_repeat_or_sites_lacking_a_column_are_refused():
    with pytest.raises(ValueError, match="once"):
        RY.record_years(_records(BOX, BOX).assign(source_id=["a", "a"]), _sites([(BOX, 2010, 1)]))
    with pytest.raises(ValueError, match="devices_found"):
        RY.record_years(_records(BOX), _sites([(BOX, 2010, 1)]).drop(columns="devices_found"))


def test_the_counts_name_bins_of_five_years_and_zero_devices_and_nothing_else():
    table = pd.DataFrame(
        {
            "record_id": ["rec_a", "rec_b", "rec_c", "rec_d", "rec_e"],
            "record_year": pd.array([2003, 2004, 2015, None, 2019], dtype="Int64"),
            "record_devices": pd.array([0, 2, 0, None, None], dtype="Int64"),
            "record_site_share": [1.0, 1.0, 0.95, 0.2, 0.91],
        }
    )
    lines = RY.count_lines(table)
    assert "records 5: with a year 4, without a year 1" in lines
    assert "per 5-year bin: 2000-2004 2, 2015-2019 2" in lines
    assert "records with a year and zero devices 2, one or more 1, devices not given 1" in lines
    assert not any("rec_" in line for line in lines)


def _workspace(tmp_path):
    d = _small_config_dict()
    path = tmp_path / "configs" / "run.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(d))
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    records = _records(shapely.box(400000, 3700000, 400100, 3700100), shapely.box(401000, 3700000, 401100, 3700100))
    records.to_file(raw / "hazards.gpkg", driver="GPKG")
    sites = _sites([(shapely.box(399990, 3699990, 400110, 3700110), 2013, 0)]).to_crs("EPSG:4326")
    sites.to_file(tmp_path / "sites.gpkg", driver="GPKG")
    return path


def test_the_command_writes_the_side_table_once_and_prints_counts_only(tmp_path, capsys):
    config = _workspace(tmp_path)
    out = tmp_path / "data" / "processed" / "record_years.parquet"
    argv = ["record-years", "--config", str(config), "--sites", str(tmp_path / "sites.gpkg"), "--out", str(out)]
    assert cli.main(argv) == 0
    table = pd.read_parquet(out)
    assert table["record_id"].tolist() == ["r0", "r1"]
    assert table["record_year"].tolist()[0] == 2013 and pd.isna(table["record_year"].tolist()[1])
    printed = capsys.readouterr().out
    assert "records 2: with a year 1, without a year 1" in printed and str(tmp_path) not in printed
    assert np.isclose(table["record_site_share"].iloc[0], 1.0)
    assert cli.main(argv) == 1  # never over an existing table

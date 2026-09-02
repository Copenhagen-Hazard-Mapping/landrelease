# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from landrelease import io


def _bowtie() -> Polygon:
    """A self-intersecting ring - the classic shape that makes GEOS refuse to union."""
    return Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])


def test_repair_fixes_self_intersecting_polygons():
    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[_bowtie()], crs="EPSG:32642")
    assert not gdf.geometry.is_valid.all()
    repaired = io.repair_geometries(gdf)
    assert repaired.geometry.is_valid.all()
    assert repaired.geometry.union_all().area > 0


def test_repair_drops_null_and_empty_geometries():
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[Point(0, 0), None, Polygon()],
        crs="EPSG:32642",
    )
    repaired = io.repair_geometries(gdf)
    assert len(repaired) == 1
    assert repaired["id"].tolist() == [1]


def test_repair_leaves_valid_layers_untouched():
    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(1, 2)], crs="EPSG:32642")
    repaired = io.repair_geometries(gdf)
    assert repaired.geometry.iloc[0].equals(gdf.geometry.iloc[0])


def test_read_vec_repairs_on_load_so_the_union_survives(tmp_path):
    path = tmp_path / "hazards.gpkg"
    gpd.GeoDataFrame({"id": [1, 2]}, geometry=[_bowtie(), Point(50, 50).buffer(5)], crs="EPSG:32642").to_file(path)
    loaded = io.read_vec(path)
    assert loaded.geometry.is_valid.all()
    assert loaded.geometry.union_all().area > 0


def test_read_vec_can_skip_repair(tmp_path):
    path = tmp_path / "raw.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[_bowtie()], crs="EPSG:32642").to_file(path)
    assert not io.read_vec(path, repair=False).geometry.is_valid.all()


def test_read_vec_reprojects(tmp_path):
    path = tmp_path / "pts.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(69.2, 34.5)], crs="EPSG:4326").to_file(path)
    loaded = io.read_vec(path, crs="EPSG:32642")
    assert str(loaded.crs) == "EPSG:32642"
    assert loaded.geometry.x.iloc[0] > 1000  # metres, not degrees


def test_raster_roundtrip_maps_nodata_to_nan(tmp_path):
    path = tmp_path / "r.tif"
    array = np.array([[1.0, -9999.0], [3.0, 4.0]], dtype="float32")
    transform = io.transform_from_bounds([0, 0, 20, 20], 2, 2)
    io.write_raster(path, array, transform, "EPSG:32642", nodata=-9999.0)

    read, read_transform, crs = io.read_raster(path)
    assert np.isnan(read[0, 1])
    assert read[0, 0] == pytest.approx(1.0)
    assert crs == "EPSG:32642"
    assert read_transform == transform

    sampled = io.sample_raster(path, [(5.0, 15.0), (15.0, 15.0), (1000.0, 1000.0)])
    assert sampled[0] == pytest.approx(1.0)
    assert np.isnan(sampled[1])  # nodata cell
    assert np.isnan(sampled[2])  # outside the raster


def test_sample_raster_on_empty_input(tmp_path):
    path = tmp_path / "r.tif"
    io.write_raster(path, np.ones((2, 2)), io.transform_from_bounds([0, 0, 2, 2], 2, 2), "EPSG:32642")
    assert io.sample_raster(path, []).shape == (0,)


def test_driver_is_chosen_from_the_suffix(tmp_path):
    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(0, 0)], crs="EPSG:32642")
    for name in ["out.gpkg", "out.geojson"]:
        written = io.write_vec(gdf, tmp_path / name)
        assert written.exists()
        assert len(io.read_vec(written)) == 1

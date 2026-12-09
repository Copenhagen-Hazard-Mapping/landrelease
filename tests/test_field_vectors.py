# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's vector layers are valid as written (owner, 2026-12-09). Synthetic grids only.

The class polygons are unions of grid cells. Rings that touch at a cell corner make the union invalid in the run's
projected CRS; cell corners that lie on a neighbour's edge only to the last bit (centroids on a step that floats
cannot hold exactly) stay valid there and cross after the reprojection to EPSG:4326. Each case must come out valid
in the projected layer and in the GeoJSON, with every class area kept: a repair within
:data:`~landrelease.field_vectors.AREA_TOLERANCE_M2_PER_KM2`, the 1e-6 degree snap within its own bound.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
import shapely

from landrelease import field_vectors as FV

CRS = "EPSG:32638"
ATTRS = {
    "run_id": "r1",
    "model": "random_forest",
    "rule": "area_share",
    "label_policy": "positive",
    "hazard_filter": "all",
}


def _layer(classes: np.ndarray, step: float, x0: float = 400000.0, y0: float = 3700000.0) -> gpd.GeoDataFrame:
    """The cells of ``classes`` (rows south to north, 0 = no class) dissolved per class, as ``class_polygons`` does."""
    j, i = np.nonzero(classes)
    x, y = x0 + step * i, y0 + step * j
    squares = shapely.box(x - step / 2, y - step / 2, x + step / 2, y + step / 2)
    values = classes[j, i]
    numbers = sorted(int(n) for n in np.unique(values))
    geoms = [shapely.coverage_union_all(squares[values == n]) for n in numbers]
    return gpd.GeoDataFrame({"class": numbers, "label": [f"class {n}" for n in numbers]}, geometry=geoms, crs=CRS)


def _corner():
    """Class 1 everywhere but two cells of class 2 that touch at one corner: two holes of class 1 meet there."""
    grid = np.ones((12, 12), dtype=int)
    grid[4, 4] = grid[5, 5] = 2
    return _layer(grid, 100.0)


def _hole():
    """Class 1 a block with a hole of class 2 that touches a notch of class 3 at one corner."""
    grid = np.ones((12, 12), dtype=int)
    grid[5, 5] = 2
    grid[0:5, 6] = 3
    return _layer(grid, 100.0)


def _edge():
    """Four classes at random on a step of 92.6 m from an origin off the metre: corners lie on a neighbour's edge
    only to the last bit, so the layer is valid in the projected CRS and crosses itself once reprojected."""
    grid = np.random.default_rng(1).integers(1, 5, size=(40, 40))
    return _layer(grid, 92.6, x0=300000.1, y0=4100000.3)


CASES = {"corner": _corner, "hole": _hole, "edge": _edge}


def _km2(frame: gpd.GeoDataFrame) -> np.ndarray:
    return frame.to_crs(CRS).area.to_numpy() / 1e6


def test_the_cases_are_the_defects_seen_on_run_k():
    assert not _corner().is_valid.all() and not _hole().is_valid.all()
    edge = _edge()
    assert edge.is_valid.all() and not edge.to_crs("EPSG:4326").is_valid.all()


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_projected_layer_is_valid_and_keeps_every_class_area(case):
    raw = CASES[case]()
    valid = FV.valid_layer(raw, "priority_classes")
    assert valid.is_valid.all() and list(valid["class"]) == list(raw["class"])
    assert np.allclose(valid.area.to_numpy(), raw.area.to_numpy(), rtol=1e-6, atol=0)  # 1 m2 per km2


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_geojson_is_valid_in_4326_and_keeps_every_class_area(case, tmp_path):
    valid = FV.valid_layer(CASES[case](), "priority_classes")
    path = FV.write_geojson(valid, tmp_path / "classes.geojson", ATTRS)
    back = gpd.read_file(path)
    assert back.crs.to_epsg() == 4326 and len(back) == len(valid) and back.is_valid.all()
    assert list(back["class"]) == list(valid["class"]) and (back["label_policy"] == "positive").all()
    before = valid.area.to_numpy() / 1e6
    allowed = before * FV.AREA_TOLERANCE_M2_PER_KM2 + FV.snap_allowance_m2(valid) / 1e6
    assert (np.abs(_km2(back) - before) <= allowed).all()


def test_the_geojson_coordinates_are_on_the_1e6_degree_grid_with_six_decimals(tmp_path):
    path = FV.write_geojson(FV.valid_layer(_edge(), "priority_classes"), tmp_path / "classes.geojson", ATTRS)
    text = path.read_text(encoding="utf-8")
    assert '"type": "FeatureCollection"' in text
    coords = shapely.get_coordinates(gpd.read_file(path).geometry.to_numpy())
    assert np.allclose(coords * 1e6, np.round(coords * 1e6), atol=1e-6)


def test_a_repair_that_would_change_a_class_area_is_refused_with_its_class_and_change():
    bowtie = shapely.Polygon([(0, 0), (1000, 1000), (1000, 0), (0, 1000)])  # its repair keeps two triangles only
    frame = gpd.GeoDataFrame({"class": [1], "label": ["class 1"]}, geometry=[bowtie], crs=CRS)
    with pytest.raises(FV.VectorCheckError, match=r"priority_classes: class 1 .* m2 per km2"):
        FV.valid_layer(frame, "priority_classes")


def test_a_failed_geojson_check_leaves_no_file(tmp_path, monkeypatch):
    path = tmp_path / "classes.geojson"
    valid = FV.valid_layer(_corner(), "priority_classes")
    monkeypatch.setattr(FV, "AREA_TOLERANCE_M2_PER_KM2", -1.0)  # any change, even none, is too much
    with pytest.raises(FV.VectorCheckError):
        FV.write_geojson(valid, path, ATTRS)
    assert not path.exists()

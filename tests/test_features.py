# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import LineString, Point

from landrelease import features as F
from landrelease import io, sampling
from landrelease.sampling import LABEL_COL

#: The paper's Table 1 feature sets: seven starred features, eighteen in total.
BASE_COLUMNS = ["dist_buildings", "dist_roads", "dist_waterways", "dist_border", "elevation", "population", "slope"]


def test_feature_sets_match_the_paper(scene):
    base = F.feature_spec(scene, "base")
    assert base.columns == BASE_COLUMNS
    assert len(base) == 7
    assert base.categorical == []

    expanded = F.feature_spec(scene, "expanded")
    assert len(expanded) == 18
    assert set(BASE_COLUMNS).issubset(expanded.columns)
    assert expanded.categorical == ["cat_education", "cat_airports", "cat_health", "cat_control_areas"]
    assert "conflict_deaths" in expanded.numeric


def test_build_features_shapes_and_values(featured):
    scene, feats = featured
    spec = F.feature_spec(scene, "expanded")
    assert set(spec.columns).issubset(feats.columns)
    # `META_COLUMNS` now includes the split columns, which only the sampling *stage* writes;
    # this fixture calls `build_samples` directly, so it carries the rest. The guarantee under
    # test is unchanged: whichever meta columns exist come first, in that order.
    meta_present = [column for column in F.META_COLUMNS if column in feats.columns]
    assert list(feats.columns[: len(meta_present)]) == meta_present
    assert {"sample_id", LABEL_COL, "x", "y"} <= set(meta_present)

    for column in spec.numeric:
        values = feats[column].to_numpy(dtype="float64")
        assert np.isfinite(values).all(), f"{column} has non-finite values"
    for column in [c for c in spec.numeric if c.startswith("dist_")]:
        assert (feats[column] >= 0).all()
    assert (feats["slope"] >= 0).all()
    for column in spec.categorical:
        assert feats[column].notna().all()


def test_distance_to_border_is_measured_to_the_outline(scene):
    """A polygon layer used as ``geometry: boundary`` must give a positive inside distance."""
    boundary = io.read_vec(scene.path("boundary"), crs=scene.synthetic.crs)
    minx, miny, maxx, maxy = boundary.total_bounds
    centre = gpd.GeoDataFrame(geometry=[Point((minx + maxx) / 2, (miny + maxy) / 2)], crs=scene.synthetic.crs)
    feats = F.build_features_for_points(scene, centre)
    expected = min(maxx - minx, maxy - miny) / 2
    assert feats["dist_border"].iloc[0] == pytest.approx(expected, rel=1e-6)


def test_nearest_attributes_returns_the_nearest_features_type_and_value():
    points = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(100, 0)], crs="EPSG:32642")
    layer = gpd.GeoDataFrame(
        {"amenity": ["clinic", "hospital"], "best": [3, 40]},
        geometry=[Point(10, 0), Point(90, 0)],
        crs="EPSG:32642",
    )
    out = F.nearest_attributes(points, layer, type_field="amenity", value_fields={"deaths": "best"})
    assert out["_dist"].tolist() == pytest.approx([10.0, 10.0])
    assert out["_type"].tolist() == ["clinic", "hospital"]
    assert out["deaths"].tolist() == [3.0, 40.0]


def test_nearest_attributes_handles_an_empty_layer():
    points = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:32642")
    empty = gpd.GeoDataFrame({"amenity": []}, geometry=[], crs="EPSG:32642")
    out = F.nearest_attributes(points, empty, type_field="amenity")
    assert np.isnan(out["_dist"].iloc[0])
    assert out["_type"].iloc[0] == F.UNKNOWN


def test_distance_to_a_line_is_perpendicular_not_vertex_based():
    """The paper approximates line distance via vertices; the exact distance is smaller."""
    points = gpd.GeoDataFrame(geometry=[Point(50, 30)], crs="EPSG:32642")
    line = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (100, 0)])], crs="EPSG:32642")
    assert F.distance_to_layer(points, line).iloc[0] == pytest.approx(30.0)


def test_slope_of_a_constant_plane_is_zero_and_of_a_ramp_is_its_gradient():
    transform = rasterio.transform.from_bounds(0, 0, 100, 100, 10, 10)  # 10 m cells
    flat = np.full((10, 10), 42.0)
    assert np.allclose(F.slope_from_elevation(flat, transform, "percent"), 0.0)

    # a 1 m rise per 10 m cell eastward is a 10% slope (5.71 degrees)
    ramp = np.tile(np.arange(10, dtype="float64"), (10, 1))
    percent = F.slope_from_elevation(ramp, transform, "percent")
    degrees = F.slope_from_elevation(ramp, transform, "degrees")
    assert percent[5, 5] == pytest.approx(10.0)
    assert degrees[5, 5] == pytest.approx(np.degrees(np.arctan(0.1)))


def test_sample_grid_returns_nan_outside_the_raster():
    transform = rasterio.transform.from_bounds(0, 0, 100, 100, 10, 10)
    grid = np.arange(100, dtype="float64").reshape(10, 10)
    values = F.sample_grid(grid, transform, np.array([5.0, -50.0]), np.array([95.0, 95.0]))
    assert values[0] == grid[0, 0]
    assert np.isnan(values[1])


def test_missing_optional_layer_yields_nan_columns_not_a_crash(scene):
    scene.path("health").unlink()
    samples = sampling.build_samples(scene)
    feats = F.build_features(scene, samples)
    assert feats["dist_health"].isna().all()
    assert (feats["cat_health"] == F.UNKNOWN).all()
    # the rest of the table is unaffected
    assert feats["dist_roads"].notna().all()


def test_missing_required_layer_raises(scene):
    scene.path("roads").unlink()
    samples = gpd.GeoDataFrame(geometry=[Point(*scene.synthetic.bounds[:2])], crs=scene.synthetic.crs)
    with pytest.raises(FileNotFoundError, match="roads"):
        F.build_features_for_points(scene, samples)


def test_builder_reuses_layers_across_chunks(scene):
    """The same points must give the same features whether built in one pass or in chunks."""
    samples = sampling.build_samples(scene)
    builder = F.FeatureBuilder(scene)
    whole = builder.transform(samples).reset_index(drop=True)
    chunks = [builder.transform(samples.iloc[i : i + 7]) for i in range(0, len(samples), 7)]
    stitched = pd.concat(chunks).reset_index(drop=True)
    numeric = F.feature_spec(scene, "expanded").numeric
    assert np.allclose(whole[numeric].to_numpy(), stitched[numeric].to_numpy(), equal_nan=True)


def test_features_are_reprojected_when_points_use_another_crs(scene):
    samples = sampling.build_samples(scene)
    reprojected = samples.to_crs("EPSG:4326")
    a = F.build_features_for_points(scene, samples)
    b = F.build_features_for_points(scene, reprojected)
    assert np.allclose(a["dist_roads"].to_numpy(), b["dist_roads"].to_numpy(), rtol=1e-6)


def test_save_load_features_roundtrip(featured):
    scene, feats = featured
    F.save_features(feats, scene)
    loaded = F.load_features(scene)
    assert list(loaded.columns) == list(feats.columns)
    assert len(loaded) == len(feats)


# --------------------------------------------------------------------------- raster CRS (L-15)


def _retag(path, crs: str) -> None:
    """Label a raster with another CRS, keeping its pixels and transform: the wrong-CRS input in miniature."""
    with rasterio.open(path, "r+") as dst:
        dst.crs = crs


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:32641"])
def test_a_feature_raster_in_another_crs_is_refused(scene, crs):
    _retag(scene.path("population"), crs)
    builder = F.FeatureBuilder(scene)
    assert builder.crs == "EPSG:32642"
    points = gpd.GeoDataFrame(geometry=[Point(410_000, 3_710_000)], crs=builder.crs)
    with pytest.raises(io.CRSMismatchError, match=rf"population\.tif is in {crs}, the working CRS is EPSG:32642"):
        builder.transform(points)


def test_the_slope_of_an_elevation_raster_in_another_crs_is_refused(scene):
    _retag(scene.path("elevation"), "EPSG:32641")
    with pytest.raises(io.CRSMismatchError, match=r"elevation\.tif is in EPSG:32641"):
        F.FeatureBuilder(scene)._slope_strips()
    with pytest.raises(io.CRSMismatchError):
        F.sample_slope(scene.path("elevation"), np.zeros(1), np.zeros(1), expected_crs="EPSG:32642")

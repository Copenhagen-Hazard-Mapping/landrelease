# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import box

from landrelease import crs as crs_mod


@pytest.mark.parametrize(
    "lon,lat,expected",
    [
        (69.2, 34.5, "EPSG:32642"),  # Kabul -> UTM 42N
        (104.9, 11.6, "EPSG:32648"),  # Phnom Penh -> UTM 48N
        (-58.4, -34.6, "EPSG:32721"),  # Buenos Aires -> UTM 21S
        (-179.9, 10.0, "EPSG:32601"),  # first zone
        (179.9, 10.0, "EPSG:32660"),  # last zone
        (180.0, 10.0, "EPSG:32601"),  # +180 wraps back to zone 1
    ],
)
def test_utm_zone_selection(lon, lat, expected):
    assert crs_mod.utm_epsg_for_lonlat(lon, lat) == expected


def test_utm_crs_for_layer_uses_centroid():
    layer = gpd.GeoDataFrame(geometry=[box(69.0, 34.0, 69.5, 34.5)], crs="EPSG:4326")
    assert crs_mod.utm_crs_for(layer) == "EPSG:32642"


def test_resolve_auto_returns_projected_metric_crs():
    layer = gpd.GeoDataFrame(geometry=[box(69.0, 34.0, 69.5, 34.5)], crs="EPSG:4326")
    resolved = crs_mod.resolve("auto", layer)
    metric, units = crs_mod.describe(resolved)
    assert metric and units == "metre"


def test_resolve_keeps_an_explicit_crs():
    layer = gpd.GeoDataFrame(geometry=[box(69.0, 34.0, 69.5, 34.5)], crs="EPSG:4326")
    assert crs_mod.resolve("EPSG:32642", layer) == "EPSG:32642"


def test_web_mercator_warns_about_scale_distortion():
    with pytest.warns(UserWarning, match="scale factor"):
        crs_mod.validate("EPSG:3857")


def test_a_geographic_crs_is_refused_whether_or_not_strict():
    """Tightened in Phase 3b (L-15): it used to warn when not strict, and the run went on in degrees."""
    for strict in (False, True):
        with pytest.raises(ValueError, match="not metres"):
            crs_mod.validate("EPSG:4326", strict=strict)
    with pytest.raises(ValueError, match="not metres"):
        crs_mod.resolve("EPSG:4326", None, strict=False)


def test_web_mercator_raises_when_strict():
    with pytest.raises(ValueError, match="scale factor"):
        crs_mod.validate("EPSG:3857", strict=True)


def test_auto_without_reference_raises():
    with pytest.raises(ValueError):
        crs_mod.resolve("auto", None)

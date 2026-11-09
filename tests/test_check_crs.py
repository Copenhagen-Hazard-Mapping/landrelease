# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pre-flight check's CRS rule (L-15): what it reports is what a run would refuse.

A layer or raster without a CRS stops the run unless ``paths.crs`` declares one, a raster in another CRS than the
working one stops it, and a layer on a datum other than WGS 84 is reported with the transformation it will take.
Kept apart from ``test_check.py``, which is near the test-module length limit.
"""

from __future__ import annotations

import dataclasses

import geopandas as gpd
import rasterio
from pyproj import CRS
from shapely.geometry import LineString

from landrelease import io
from landrelease.check import DATUM_ACCURACY_LIMIT_M, ERROR, INFO, WARN, check_config


def _messages(report, level, scope=None):
    return [f.message for f in report.of(level) if scope is None or f.scope == scope]


def _fixes(report, level, scope):
    return [f.fix for f in report.of(level) if f.scope == scope]


def _declaring(cfg, **crs):
    return dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, crs=crs))


def _drop_crs(path) -> None:
    layer = io.read_vec(path, repair=False)
    io.write_vec(gpd.GeoDataFrame(layer.drop(columns="geometry"), geometry=layer.geometry.to_numpy()), path)


def _retag(path, crs: str) -> None:
    with rasterio.open(path, "r+") as dst:
        dst.crs = crs


def _rewrite_without_crs(path) -> None:
    """The same pixels and transform with no CRS: rasterio cannot unset a CRS in place."""
    with rasterio.open(path) as src:
        profile, band = src.profile, src.read()
    profile.pop("crs", None)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(band)


def test_a_layer_without_a_crs_is_an_error_naming_paths_crs_and_a_declaration_clears_it(scene):
    _drop_crs(scene.path("roads"))
    report = check_config(scene)
    assert not report.ok
    assert any("has no CRS" in m for m in _messages(report, ERROR, "roads")), _messages(report, ERROR)
    assert any("paths.crs" in (fix or "") for fix in _fixes(report, ERROR, "roads"))

    declared = check_config(_declaring(scene, roads="EPSG:32642"))
    assert declared.ok, _messages(declared, ERROR)
    assert any("declared in paths.crs" in m for m in _messages(declared, INFO, "roads"))


def test_a_hazard_layer_without_a_crs_is_an_error_whatever_the_crs_metric(scene):
    _drop_crs(scene.path("hazards"))
    explicit = dataclasses.replace(scene, project=dataclasses.replace(scene.project, crs_metric="EPSG:32642"))
    report = check_config(explicit)
    assert any("has no CRS" in m for m in _messages(report, ERROR, "hazards")), _messages(report, ERROR)


def test_a_raster_in_another_crs_is_an_error(scene):
    for crs in ("EPSG:4326", "EPSG:32641"):
        _retag(scene.path("population"), crs)
        report = check_config(scene)
        errors = _messages(report, ERROR, "population")
        assert any(f"is in {crs}, the working CRS is EPSG:32642" in m for m in errors), (crs, _messages(report, ERROR))


def test_a_raster_without_a_crs_is_an_error_until_declared(scene):
    _rewrite_without_crs(scene.path("population"))
    report = check_config(scene)
    assert any("has no CRS" in m for m in _messages(report, ERROR, "population")), _messages(report, ERROR)
    assert check_config(_declaring(scene, population="EPSG:32642")).ok


def test_a_geographic_crs_metric_is_an_error_when_not_strict(scene):
    geographic = dataclasses.replace(scene, project=dataclasses.replace(scene.project, crs_metric="EPSG:4326"))
    assert not geographic.project.strict_crs
    report = check_config(geographic)
    assert any("cannot resolve a metric CRS" in m and "not metres" in m for m in _messages(report, ERROR, "config"))


def test_a_layer_on_a_legacy_datum_reports_its_transformation_and_warns_above_the_limit(scene):
    """EPSG:4293: its best known transformation to WGS 84 is coarser than the limit (D4, PROJ-dependent)."""
    west, south, east, north = CRS("EPSG:4293").area_of_use.bounds
    lon, lat = (west + east) / 2, (south + north) / 2
    roads = gpd.GeoDataFrame({"id": [1]}, geometry=[LineString([(lon, lat), (lon + 0.01, lat)])], crs="EPSG:4293")
    io.write_vec(roads, scene.path("roads"))

    report = check_config(scene)
    warnings = [m for m in _messages(report, WARN, "roads") if "WGS 84" in m]
    assert len(warnings) == 1, _messages(report, WARN, "roads")
    assert "EPSG:4293" in warnings[0] and f"{DATUM_ACCURACY_LIMIT_M:g} m" in warnings[0]


def test_a_layer_on_wgs_84_reports_no_datum_transformation(scene):
    report = check_config(scene)
    assert report.ok
    assert not [m for f in report.findings if "WGS 84" in (m := f.message)]

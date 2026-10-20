# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Slope in row strips: the same values as the full-raster slope, with memory bounded by the strip.

The reference throughout is the full-raster path that the strips replace - ``io.read_raster``,
then ``slope_from_elevation``, then ``sample_grid`` - and every comparison is exact: no tolerance,
NaN equal to NaN.
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from landrelease import features as F
from landrelease import io, sampling
from landrelease.pipeline import Pipeline

NODATA = -9999.0
#: 1,037 = 4 x 256 + 13: no tested strip size divides it except the height itself and more.
HEIGHT, WIDTH = 1037, 613
STRIPS = [1, 2, 100, 256, HEIGHT, HEIGHT + 5]
#: A strip size small enough that the 80-row synthetic scene spans many strips.
SCENE_STRIP = 7


def _write_tiled(path: Path, array: np.ndarray, transform: Affine) -> Path:
    """A float32 raster tiled 256 x 256 and LZW-compressed, as the real elevation raster is."""
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32642",
        "transform": transform,
        "nodata": NODATA,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "lzw",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype("float32"), 1)
    return path


def _terrain(height: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:height, 0:width]
    return 300.0 + 0.4 * rows + 0.25 * cols + 20.0 * np.sin(cols / 37.0) + rng.normal(0.0, 3.0, (height, width))


@pytest.fixture(scope="module")
def raster(tmp_path_factory) -> Path:
    """1 % scattered nodata, plus nodata on the first and last row and the first and last column."""
    elevation = _terrain(HEIGHT, WIDTH, seed=11)
    holes = np.random.default_rng(12).random((HEIGHT, WIDTH)) < 0.01
    holes[0, 5:9] = holes[-1, 300:304] = True
    holes[400:403, 0] = holes[700:702, -1] = True
    elevation[holes] = NODATA
    transform = rasterio.transform.from_origin(500000.0, 3800000.0, 27.9, 27.9)
    return _write_tiled(tmp_path_factory.mktemp("slope") / "elevation.tif", elevation, transform)


def _full_slope(path: Path, units: str) -> tuple[np.ndarray, Affine]:
    elevation, transform, _ = io.read_raster(path)
    return F.slope_from_elevation(elevation, transform, units), transform


def _probe_points(transform: Affine, strip_rows: int, nodata_cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres on every strip boundary row and its neighbours, the four edges, nodata cells,
    pixel corners, and points outside the raster on every side."""
    boundaries = np.arange(0, HEIGHT + 1, strip_rows)
    rows = np.unique(
        np.clip(np.concatenate([boundaries - 1, boundaries, boundaries + 1, [0, HEIGHT - 1]]), 0, HEIGHT - 1)
    )
    cols = np.array([0, 1, WIDTH // 2, WIDTH - 2, WIDTH - 1])
    grid_rows, grid_cols = (a.ravel() for a in np.meshgrid(rows, cols, indexing="ij"))
    edge_rows = np.arange(0, HEIGHT, 97)
    all_rows = np.concatenate([grid_rows, edge_rows, edge_rows, nodata_cells[0]])
    all_cols = np.concatenate(
        [grid_cols, np.zeros_like(edge_rows), np.full_like(edge_rows, WIDTH - 1), nodata_cells[1]]
    )
    xs, ys = rasterio.transform.xy(transform, all_rows, all_cols)
    corners_x, corners_y = transform * (np.array([0.0, WIDTH, 1.0, 17.0]), np.array([0.0, HEIGHT, 256.0, 1024.0]))
    left, top = transform * (0.0, 0.0)
    right, bottom = transform * (WIDTH, HEIGHT)
    outside_x = np.array([left - 1.0, right + 1.0, (left + right) / 2, (left + right) / 2])
    outside_y = np.array([(top + bottom) / 2, (top + bottom) / 2, top + 1.0, bottom - 1.0])
    return np.concatenate([xs, corners_x, outside_x]), np.concatenate([ys, corners_y, outside_y])


# --------------------------------------------------------------------------- 1, 2: the strips themselves


@pytest.mark.parametrize("units", ["percent", "degrees"])
@pytest.mark.parametrize("strip_rows", STRIPS)
def test_stripped_slope_equals_the_full_raster_slope_exactly(raster, strip_rows, units):
    expected, _ = _full_slope(raster, units)
    strips = list(F.slope_strips(raster, units, strip_rows))
    assert [first for first, _ in strips] == list(range(0, HEIGHT, strip_rows))
    np.testing.assert_array_equal(np.vstack([block for _, block in strips]), expected)
    assert np.isnan(expected[0]).any() and np.isnan(expected[-1]).any()
    assert np.isnan(expected[:, 0]).any() and np.isnan(expected[:, -1]).any()


@pytest.mark.parametrize("units", ["percent", "degrees"])
@pytest.mark.parametrize("strip_rows", STRIPS)
def test_sampled_slope_equals_todays_sampled_slope_exactly(raster, strip_rows, units):
    full, transform = _full_slope(raster, units)
    nodata_cells = np.nonzero(np.isnan(io.read_raster(raster)[0]))
    xs, ys = _probe_points(transform, strip_rows, nodata_cells)
    expected = F.sample_grid(full, transform, xs, ys)
    np.testing.assert_array_equal(F.sample_slope(raster, xs, ys, units, strip_rows), expected)
    assert np.isnan(expected).any() and not np.isnan(expected).all()


# --------------------------------------------------------------------------- 3, 4, 6: through the builder


@pytest.fixture
def holed_scene(scene, monkeypatch):
    """The synthetic scene with nodata on its elevation raster's edges, and a small strip size."""
    path = scene.path("elevation")
    elevation, transform, crs = io.read_raster(path)
    elevation[0, 3] = elevation[-1, 40] = elevation[30, 0] = elevation[50, -1] = elevation[22, 22] = np.nan
    io.write_raster(path, np.nan_to_num(elevation, nan=NODATA), transform, crs, nodata=NODATA)
    monkeypatch.setattr(F, "SLOPE_STRIP_ROWS", SCENE_STRIP)
    return scene


def _reference_slope(cfg, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    full, transform = _full_slope(cfg.path("elevation"), cfg.features.slope_units)
    return F.sample_grid(full, transform, xs, ys)


def test_the_slope_feature_is_unchanged_through_predicts_chunks(holed_scene):
    pipe = Pipeline(holed_scene)
    grid = pipe._prediction_grid()
    builder = F.FeatureBuilder(holed_scene, crs=pipe.crs)
    chunk = 5
    slope = np.concatenate(
        [builder.transform(grid.iloc[i : i + chunk])["slope"].to_numpy() for i in range(0, len(grid), chunk)]
    )
    expected = _reference_slope(holed_scene, grid.geometry.x.to_numpy(), grid.geometry.y.to_numpy())
    np.testing.assert_array_equal(slope, expected)
    assert len(grid) > 10 * chunk


def test_the_slope_feature_is_unchanged_through_build_features(holed_scene):
    samples = sampling.build_samples(holed_scene)
    feats = F.build_features(holed_scene, samples)
    points = samples.to_crs(F.FeatureBuilder(holed_scene).crs).geometry
    expected = _reference_slope(holed_scene, points.x.to_numpy(), points.y.to_numpy())
    np.testing.assert_array_equal(feats["slope"].to_numpy(), expected)


def _arrays_held(obj: object, depth: int = 0) -> Iterator[np.ndarray]:
    """Every numpy array reachable from ``obj`` through containers and this package's objects."""
    if isinstance(obj, np.ndarray):
        yield obj
        return
    if depth > 4:
        return
    if isinstance(obj, (tuple, list)):
        children = list(obj)
    elif isinstance(obj, dict):
        children = list(obj.values())
    elif type(obj).__module__ == F.__name__:
        children = list(vars(obj).values())
    else:
        children = []
    for child in children:
        yield from _arrays_held(child, depth + 1)


def test_the_builder_holds_at_most_one_strip(holed_scene):
    pipe = Pipeline(holed_scene)
    builder = F.FeatureBuilder(holed_scene, crs=pipe.crs)
    builder.transform(pipe._prediction_grid())
    held = list(_arrays_held(builder))
    assert held, "the builder should keep the last strip (one-strip cache)"
    assert max(array.shape[0] for array in held) <= SCENE_STRIP + 2


# --------------------------------------------------------------------------- 5: memory


def test_peak_memory_of_sampling_is_bounded_by_the_strip(tmp_path):
    """``tracemalloc`` sees numpy's and rasterio's arrays; GDAL's own block cache is not traced."""
    height, width, strip_rows = 2048, 1024, 64
    transform = rasterio.transform.from_origin(0.0, float(height), 1.0, 1.0)
    path = _write_tiled(tmp_path / "elevation.tif", _terrain(height, width, seed=5), transform)
    xs, ys = rasterio.transform.xy(transform, np.arange(height), np.arange(height) % width)
    xs, ys = np.asarray(xs), np.asarray(ys)
    one_copy = height * width * np.dtype("float64").itemsize

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        values = F.sample_slope(path, xs, ys, "percent", strip_rows)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert not np.isnan(values).all()
    assert peak < one_copy, f"traced peak {peak / one_copy:.2f} float64 copies of the raster"

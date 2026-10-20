# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Aggregation of fine rasters onto the prediction lattice: class shares and area-weighted means.

Expected values are computed independently of GDAL, from the exact overlap of every source pixel
with every lattice cell along each axis (:func:`_overlap`), so the tests pin GDAL's area weighting
rather than restate it. All rasters are synthetic and written to ``tmp_path``.
"""

from __future__ import annotations

import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform as warp_xy

from landrelease import grid_aggregate as G
from landrelease import io
from landrelease.heatmap import Lattice
from landrelease.pipeline import Pipeline

STEP = 250.0
PX = 10.0
UTM38 = "EPSG:32638"
UTM37 = "EPSG:32637"
KEPT = [1, 2, 5]
CLOUD = 10
MINX, MINY = 500_000.0, 3_600_000.0


def _lattice(minx: float, miny: float, ncols: int, nrows: int, crs: str = UTM38) -> Lattice:
    xs = minx + STEP / 2 + np.arange(ncols) * STEP
    ys = miny + STEP / 2 + np.arange(nrows) * STEP
    return Lattice(xs, ys, STEP, crs)


def _write(path: Path, array: np.ndarray, transform: Affine, crs: str, nodata: float) -> Path:
    bands = array if array.ndim == 3 else array[None]
    profile = {"driver": "GTiff", "height": bands.shape[1], "width": bands.shape[2], "count": bands.shape[0]}
    profile |= {"dtype": bands.dtype.name, "crs": crs, "transform": transform, "nodata": nodata, "tiled": True}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)
    return path


def _overlap(dst_lo: float, dst_n: int, dst_step: float, src_lo: float, src_n: int, src_step: float) -> np.ndarray:
    """``(dst_n, src_n)``: the fraction of each source pixel inside each lattice cell, along one axis."""
    dst = dst_lo + np.arange(dst_n + 1)[:, None] * dst_step
    src = src_lo + np.arange(src_n + 1)[None, :] * src_step
    low = np.maximum(dst[:-1], src[:, :-1])
    high = np.minimum(dst[1:], src[:, 1:])
    return np.clip(high - low, 0.0, None) / src_step


def _weights(lattice: Lattice, src_transform: Affine, src_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Row and column overlap matrices for a source and a lattice in the same CRS; rows run downwards."""
    top = lattice.transform.f
    wy = _overlap(-top, len(lattice.ys), STEP, -src_transform.f, src_shape[0], PX)
    wx = _overlap(lattice.transform.c, len(lattice.xs), STEP, src_transform.c, src_shape[1], PX)
    return wy, wx


def _only_block(lattice: Lattice) -> G.Block:
    (block,) = list(G.blocks(lattice, 64))
    return block


def _source(tmp_path: Path, lattice: Lattice, classes: np.ndarray) -> tuple[Path, Affine]:
    """A 10 m source starting 200 m west and north of the lattice, on the 10 m lattice of ``MINX``."""
    transform = from_origin(MINX - 200.0, lattice.transform.f + 200.0, PX, PX)
    return _write(tmp_path / "lulc.tif", classes, transform, UTM38, 0), transform


def _expected_counts(lattice: Lattice, transform: Affine, classes: np.ndarray) -> np.ndarray:
    wy, wx = _weights(lattice, transform, classes.shape)
    return np.stack([wy @ (classes == c).astype("float64") @ wx.T for c in KEPT])


# --------------------------------------------------------------------------- 1-4: class shares


@pytest.mark.parametrize("offset", [(0.0, 0.0), (3.0, 7.0)], ids=["aligned", "misaligned"])
def test_class_shares_equal_the_exact_overlap_shares(tmp_path, offset):
    lattice = _lattice(MINX + offset[0], MINY + offset[1], 4, 4)
    classes = np.random.default_rng(1).choice([0, 1, 2, 5, CLOUD], size=(140, 140)).astype("uint8")
    path, transform = _source(tmp_path, lattice, classes)
    with rasterio.open(path) as src:
        counts = G.block_class_counts([src], KEPT, _only_block(lattice))
    expected = _expected_counts(lattice, transform, classes)
    np.testing.assert_allclose(counts, expected, rtol=1e-6)
    share, observed = G.shares(counts)
    np.testing.assert_allclose(share, expected / expected.sum(axis=0), rtol=1e-6)
    np.testing.assert_allclose(observed, expected.sum(axis=0), rtol=1e-6)


def test_cloud_and_nodata_are_neither_counted_nor_in_the_denominator(tmp_path):
    lattice = _lattice(MINX, MINY, 2, 1)
    classes = np.full((65, 90), 1, dtype="uint8")
    cell0 = (slice(20, 45), slice(20, 45))
    cell1 = (slice(20, 45), slice(45, 70))
    classes[cell0] = CLOUD
    block1 = classes[cell1]
    block1[:, :10] = CLOUD
    block1[:5, 10:] = 0
    block1[5:, 10:15] = 2
    path, _ = _source(tmp_path, lattice, classes)
    with rasterio.open(path) as src:
        share, observed = G.shares(G.block_class_counts([src], KEPT, _only_block(lattice)))

    assert np.isnan(share[:, 0, 0]).all()
    assert observed[0, 0] == pytest.approx(0.0, abs=1e-9)
    n_observed = 625 - 250 - 75
    assert observed[0, 1] / 625 == pytest.approx(n_observed / 625, rel=1e-6)
    np.testing.assert_allclose(share[:, 0, 1], [(n_observed - 100) / n_observed, 100 / n_observed, 0.0], atol=1e-9)


def test_shares_sum_to_one_wherever_anything_was_observed(tmp_path):
    lattice = _lattice(MINX + 3.0, MINY + 7.0, 4, 4)
    rng = np.random.default_rng(2)
    classes = rng.choice([1, 2, 5], size=(140, 140)).astype("uint8")
    classes[rng.random((140, 140)) < 0.3] = CLOUD
    classes[15:60, 15:60] = 0  # cell (0, 0) and its margin: nothing observed
    path, _ = _source(tmp_path, lattice, classes)
    with rasterio.open(path) as src:
        share, observed = G.shares(G.block_class_counts([src], KEPT, _only_block(lattice)))
    seen = observed >= G.MIN_OBSERVED
    assert seen.any() and (~seen).any()
    np.testing.assert_allclose(share.sum(axis=0)[seen], 1.0, atol=1e-6)
    assert np.isnan(share[:, ~seen]).all()


# --------------------------------------------------------------------------- 5: another UTM zone


def _zone_tile(
    path: Path, crs: str, bounds38: tuple[float, float, float, float], east: bool, overlap_deg: float = 0.0
) -> Path:
    """Class 5 on its own side of the 42 degree meridian - and ``overlap_deg`` past it - nodata beyond."""
    minx, miny, maxx, maxy = bounds38
    xs, ys = warp_xy(UTM38, crs, [minx, maxx, minx, maxx], [miny, miny, maxy, maxy])
    left, top = np.floor(min(xs) / PX) * PX - 500.0, np.ceil(max(ys) / PX) * PX + 500.0
    width, height = int((max(xs) - left) / PX) + 100, int((top - min(ys)) / PX) + 100
    transform = from_origin(left, top, PX, PX)
    cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    cx, cy = transform * (cols.ravel(), rows.ravel())
    lon, _ = warp_xy(crs, "EPSG:4326", cx, cy)
    mine = (np.asarray(lon) >= 42.0 - overlap_deg) if east else (np.asarray(lon) < 42.0 + overlap_deg)
    return _write(path, np.where(mine, 5, 0).astype("uint8").reshape(height, width), transform, crs, 0)


def _crossed_by_the_meridian(lattice: Lattice) -> np.ndarray:
    rows, cols = np.meshgrid(np.arange(len(lattice.ys) + 1), np.arange(len(lattice.xs) + 1), indexing="ij")
    x, y = lattice.transform * (cols.ravel().astype(float), rows.ravel().astype(float))
    lon = np.asarray(warp_xy(lattice.crs, "EPSG:4326", x, y)[0]).reshape(rows.shape) - 42.0
    corners = np.stack([lon[:-1, :-1], lon[:-1, 1:], lon[1:, :-1], lon[1:, 1:]])
    return (corners.min(axis=0) < 0) & (corners.max(axis=0) > 0)


def test_tiles_in_two_utm_zones_are_counted_once(tmp_path):
    (x,), (y,) = warp_xy("EPSG:4326", UTM38, [42.0], [33.0])
    lattice = _lattice(np.floor(x / 1000) * 1000 - 1000 + 3.0, np.floor(y / 1000) * 1000 - 1000 + 7.0, 8, 8)
    bounds = (lattice.transform.c, lattice.transform.f - 8 * STEP, lattice.transform.c + 8 * STEP, lattice.transform.f)
    west = _zone_tile(tmp_path / "west37.tif", UTM37, bounds, east=False)
    east = _zone_tile(tmp_path / "east38.tif", UTM38, bounds, east=True)
    block = _only_block(lattice)
    with rasterio.open(west) as w, rasterio.open(east) as e:
        observed = G.block_class_counts([w, e], [5], block)[0]
        twice = G.block_class_counts([w, e, e], [5], block)[0]

    crossed = _crossed_by_the_meridian(lattice)
    assert crossed.any() and (~crossed).any()
    np.testing.assert_allclose(observed[~crossed], 625.0, rtol=2e-3)
    assert (np.abs(observed[crossed] / 625.0 - 1.0) <= G.COVER_TOLERANCE).all()
    G.check_single_cover(observed, 625.0)
    with pytest.raises(G.SingleCoverError):
        G.check_single_cover(twice, 625.0)


def test_tiles_overlapping_at_a_zone_edge_are_counted_once_within_their_nominal_boxes(tmp_path):
    """The real tiles carry data some 20 m past their zone edge; each counts only its own box."""
    (x,), (y,) = warp_xy("EPSG:4326", UTM38, [42.0], [33.0])
    lattice = _lattice(np.floor(x / 1000) * 1000 - 1000 + 3.0, np.floor(y / 1000) * 1000 - 1000 + 7.0, 8, 8)
    bounds = (lattice.transform.c, lattice.transform.f - 8 * STEP, lattice.transform.c + 8 * STEP, lattice.transform.f)
    west = _zone_tile(tmp_path / "west37.tif", UTM37, bounds, east=False, overlap_deg=0.0003)
    east = _zone_tile(tmp_path / "east38.tif", UTM38, bounds, east=True, overlap_deg=0.0003)
    boxes = [(36.0, 32.0, 42.0, 40.0), (42.0, 32.0, 48.0, 40.0)]
    block = _only_block(lattice)
    with rasterio.open(west) as w, rasterio.open(east) as e:
        doubled = G.block_class_counts([w, e], [5], block)[0]
        once = G.block_class_counts([w, e], [5], block, footprints=boxes)[0]

    crossed = _crossed_by_the_meridian(lattice)
    with pytest.raises(G.SingleCoverError):
        G.check_single_cover(doubled, 625.0)
    np.testing.assert_allclose(once[~crossed], 625.0, rtol=2e-3)
    assert (np.abs(once[crossed] / 625.0 - 1.0) <= G.COVER_TOLERANCE).all()
    G.check_single_cover(once, 625.0)


def test_capacity_is_the_cells_area_in_source_pixels():
    from pyproj import Geod

    utm = _lattice(MINX + 3.0, MINY + 7.0, 3, 2)
    np.testing.assert_allclose(G.block_capacity(UTM38, (PX, PX), _only_block(utm)), 625.0, rtol=1e-9)

    (x,), (y,) = warp_xy("EPSG:4326", UTM38, [44.5], [33.5])
    geo = _lattice(np.floor(x), np.floor(y), 3, 2)
    res = 1 / 12000
    capacity = G.block_capacity("EPSG:4326", (res, res), _only_block(geo))
    (lon,), (lat,) = warp_xy(UTM38, "EPSG:4326", [x], [y])
    lons, lats = [lon, lon + res, lon + res, lon], [lat, lat, lat + res, lat + res]
    pixel_m2 = abs(Geod(ellps="WGS84").polygon_area_perimeter(lons, lats)[0])
    # the lattice's own square is 62,500 m2 in the projection; UTM's scale near 44.5 E is within 0.1 % of 1
    np.testing.assert_allclose(capacity, 62_500.0 / pixel_m2, rtol=2e-3)


def test_valid_area_counts_pixels_valid_in_every_band(tmp_path):
    lattice = _lattice(MINX + 3.0, MINY + 7.0, 4, 3)
    rng = np.random.default_rng(5)
    dn = rng.integers(0, 251, size=(3, 120, 140)).astype("uint8")
    for band in range(3):
        dn[band][rng.random((120, 140)) < 0.15] = 255
    transform = from_origin(MINX - 200.0, lattice.transform.f + 200.0, PX, PX)
    path = _write(tmp_path / "three.tif", dn, transform, UTM38, 255)
    with rasterio.open(path) as src:
        result = G.block_area_means([src], [3, 2, 1], _only_block(lattice), scale=0.008, offset=-1.0)
        mean, weight = G.block_area_mean([src], [3, 2, 1], _only_block(lattice), scale=0.008, offset=-1.0)

    wy, wx = _weights(lattice, transform, dn.shape[1:])
    joint = (dn != 255).all(axis=0).astype("float64")
    np.testing.assert_allclose(result.valid_all, wy @ joint @ wx.T, rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(result.mean, mean)
    np.testing.assert_array_equal(result.weight, weight)
    assert (result.valid_all <= result.weight.min(axis=0) + 1e-9).all()


# --------------------------------------------------------------------------- 6: area-weighted mean


def test_area_mean_equals_the_exact_overlap_mean_nodata_excluded(tmp_path):
    lattice = _lattice(MINX + 3.0, MINY + 7.0, 4, 3)
    rng = np.random.default_rng(3)
    dn = rng.integers(0, 251, size=(3, 120, 140)).astype("uint8")
    dn[rng.random(dn.shape) < 0.2] = 255
    dn[:, 15:45, 15:46] = 255  # cell (0, 0) and its margin: nothing valid
    dn[2, 45:72, 45:72] = 125  # band 3 of cell (1, 1): NDVI exactly 0 - a value, not nodata
    transform = from_origin(MINX - 200.0, lattice.transform.f + 200.0, PX, PX)
    path = _write(tmp_path / "ndvi.tif", dn, transform, UTM38, 255)
    with rasterio.open(path) as src:
        mean, weight = G.block_area_mean([src], [1, 2, 3], _only_block(lattice), scale=0.008, offset=-1.0)

    wy, wx = _weights(lattice, transform, dn.shape[1:])
    valid = (dn != 255).astype("float64")
    value = np.where(dn != 255, 0.008 * dn.astype("float64") - 1.0, 0.0)
    expected_weight = np.stack([wy @ v @ wx.T for v in valid])
    with np.errstate(invalid="ignore"):
        expected = np.stack([wy @ v @ wx.T for v in value]) / expected_weight
    # atol: the warp's residue at an exact pixel edge (2.5e-11), far below G.MIN_OBSERVED
    np.testing.assert_allclose(weight, expected_weight, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(mean, expected, rtol=1e-6, atol=1e-6)
    assert np.isnan(mean[:, 0, 0]).all()
    assert mean[2, 1, 1] == pytest.approx(0.0, abs=1e-6)


def test_area_mean_from_geographic_tiles_onto_a_utm_lattice(tmp_path):
    (x,), (y,) = warp_xy("EPSG:4326", UTM38, [44.5], [33.5])
    lattice = _lattice(np.floor(x) + 3.0, np.floor(y) + 7.0, 6, 6)
    res = 1 / 12000
    (lon,), (lat,) = warp_xy(UTM38, "EPSG:4326", [lattice.transform.c - 300], [lattice.transform.f + 300])
    dn = np.full((1, 260, 300), 200, dtype="uint8")
    dn[0, ::7, ::5] = 255
    dn[0, 100:200, 120:220] = 255
    path = _write(tmp_path / "geo.tif", dn, from_origin(lon, lat, res, res), "EPSG:4326", 255)
    with rasterio.open(path) as src:
        mean, weight = G.block_area_mean([src], [1], _only_block(lattice), scale=0.008, offset=-1.0)
    has_data = weight[0] >= G.MIN_OBSERVED
    assert has_data.any()
    np.testing.assert_allclose(mean[0][has_data], 0.008 * 200 - 1.0, rtol=1e-6)
    assert np.isnan(mean[0][~has_data]).all()


# --------------------------------------------------------------------------- 7: memory


def test_peak_memory_of_aggregation_is_bounded_by_the_window(tmp_path):
    """``tracemalloc`` sees numpy's arrays; GDAL's own warp buffers and block cache are not traced."""
    n = 4000
    classes = np.random.default_rng(4).choice([0, 1, 2, 5, CLOUD], size=(n, n)).astype("uint8")
    transform = from_origin(MINX, MINY + n * PX, PX, PX)
    path = _write(tmp_path / "big.tif", classes, transform, UTM38, 0)
    one_copy = classes.nbytes
    del classes
    lattice = _lattice(MINX, MINY, 160, 160)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        out = np.zeros((len(KEPT), 160, 160))
        with rasterio.open(path) as src:
            for block in G.blocks(lattice, 32):
                rows = slice(block.row_off, block.row_off + block.height)
                cols = slice(block.col_off, block.col_off + block.width)
                out[:, rows, cols] = G.block_class_counts([src], KEPT, block)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert out.sum(axis=0).min() > 0, "every cell received pixels: the blocks tile the lattice"
    assert peak < one_copy, f"traced peak {peak / one_copy:.2f} uint8 copies of the source"


# --------------------------------------------------------------------------- 8: the prediction lattice


def test_the_lattice_is_the_prediction_grids_own(scene, tmp_path):
    pipe = Pipeline(scene)
    lattice = pipe.prediction_lattice()
    grid = pipe._prediction_grid()
    x, y = grid["x"].to_numpy(), grid["y"].to_numpy()
    rows, cols = lattice.pixels(x, y)
    np.testing.assert_allclose(lattice.xs[cols], x, atol=1e-6)
    np.testing.assert_allclose(lattice.ys[len(lattice.ys) - 1 - rows], y, atol=1e-6)

    values = np.arange(len(lattice.ys) * len(lattice.xs), dtype="float32").reshape(len(lattice.ys), -1)
    path = _write(tmp_path / "on_lattice.tif", values, lattice.transform, lattice.crs, -1.0)
    np.testing.assert_array_equal(io.sample_raster(path, list(zip(x, y))), values[rows, cols])

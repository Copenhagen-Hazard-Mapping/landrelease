# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Fine rasters aggregated onto the prediction lattice: class shares and area-weighted means.

Remote-sensing sources arrive at about 10 m; the model sees 250 m cells. Every quantity here is
built from one operation, GDAL's ``sum`` resampling, which adds each source pixel into a lattice cell
in proportion to the part of the pixel that lies inside the cell - also when the source is in
another UTM zone or in geographic coordinates. ``tests/test_grid_aggregate.py`` pins it against exact
overlaps computed without GDAL.

- **Class counts**: the area, in source pixels, of each requested class inside a cell. Shares
  divide by the observed total, so a class that is not requested - cloud, nodata - is in neither
  numerator nor denominator.
- **Area-weighted means**: the sum of value times validity over the sum of validity. Unlike GDAL's
  ``average``, the two sums add across tiles, so a cell straddling two source tiles gets one mean.

The lattice is processed in blocks of cells, and for each block only the source window that covers
it is read: memory is bounded by the window, never by the source.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import DatasetReader
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.warp import transform as transform_points
from rasterio.windows import Window, from_bounds

from landrelease.heatmap import Lattice

log = logging.getLogger(__name__)

#: How far a cell's observed area may exceed its own before two tiles are taken to cover the same
#: ground. Neighbouring tiles cut at a zone edge can overlap by up to one source pixel along a cell's
#: side - 4 % for 10 m pixels in a 250 m cell - while a duplicated tile doubles the area.
COVER_TOLERANCE = 0.05

#: Observed area, in source pixels, below which a cell counts as unobserved. GDAL's ``sum`` leaves a
#: floating-point residue in a cell whose edge falls exactly on a pixel edge - 2.6e-11 measured on a
#: 10 m source - so an all-cloud cell would otherwise take its shares from that residue.
MIN_OBSERVED = 1e-6

#: Source pixels read beyond a block's footprint on every side, so pixels cut by its edge are whole.
WINDOW_MARGIN = 2

#: Rows of a window whose pixel centres are located at once when a tile's footprint is applied.
FOOTPRINT_ROWS = 256

#: A footprint is ``(west, south, east, north)`` in EPSG:4326 degrees, west and south inclusive.
Footprint = tuple[float, float, float, float]


class SingleCoverError(ValueError):
    """A lattice cell received more source area than it holds: two tiles counted on the same ground."""


@dataclass(frozen=True)
class Block:
    """A rectangle of lattice cells; ``transform`` places its own top-left cell."""

    row_off: int
    col_off: int
    height: int
    width: int
    transform: Affine
    crs: str

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        west, south, east, north = rasterio.transform.array_bounds(self.height, self.width, self.transform)
        return float(west), float(south), float(east), float(north)


def blocks(lattice: Lattice, size: int) -> Iterator[Block]:
    """The lattice cut into blocks of at most ``size`` x ``size`` cells, row by row."""
    if size < 1:
        raise ValueError(f"block size must be at least 1, got {size}")
    height, width = len(lattice.ys), len(lattice.xs)
    for row in range(0, height, size):
        for col in range(0, width, size):
            transform = lattice.transform * Affine.translation(col, row)
            yield Block(row, col, min(size, height - row), min(size, width - col), transform, lattice.crs)


def read_window(
    src: DatasetReader, block: Block, bands: Sequence[int], margin: int = WINDOW_MARGIN
) -> tuple[np.ndarray, Affine] | None:
    """The source bands under ``block`` plus ``margin`` pixels, and their transform; None if none lie there."""
    west, south, east, north = transform_bounds(block.crs, src.crs, *block.bounds, densify_pts=21)
    footprint = from_bounds(west, south, east, north, src.transform)
    col0 = max(int(np.floor(footprint.col_off)) - margin, 0)
    row0 = max(int(np.floor(footprint.row_off)) - margin, 0)
    col1 = min(int(np.ceil(footprint.col_off + footprint.width)) + margin, src.width)
    row1 = min(int(np.ceil(footprint.row_off + footprint.height)) + margin, src.height)
    if col1 <= col0 or row1 <= row0:
        return None
    window = Window(col0, row0, col1 - col0, row1 - row0)
    return src.read(list(bands), window=window), src.window_transform(window)


def _warp_sum(values: np.ndarray, src_transform: Affine, src_crs: object, block: Block) -> np.ndarray:
    """``values`` added into the block's cells, each source pixel weighted by its overlap with the cell.

    ``values`` is one band or a stack of bands; a stack is warped in one call, which shares the
    coordinate transformation between bands - for eight land-cover classes, 1.8 s instead of 12.2 s on
    a 32 km block, the same sums within 2e-11 (measured).
    """
    out = np.zeros((*values.shape[:-2], block.height, block.width), dtype="float64")
    reproject(
        source=values,
        destination=out,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=block.transform,
        dst_crs=block.crs,
        resampling=Resampling.sum,
        src_nodata=None,
        dst_nodata=None,
    )
    return out


def _within(shape: tuple[int, int], transform: Affine, crs: object, footprint: Footprint) -> np.ndarray | None:
    """Pixels of a window whose centre lies in ``footprint``; None when the whole window does."""
    height, width = shape
    west, south, east, north = transform_bounds(
        crs, "EPSG:4326", *rasterio.transform.array_bounds(height, width, transform), densify_pts=21
    )
    if west >= footprint[0] and south >= footprint[1] and east < footprint[2] and north < footprint[3]:
        return None
    inside = np.zeros(shape, dtype=bool)
    cols = np.arange(width) + 0.5
    for start in range(0, height, FOOTPRINT_ROWS):
        rows = np.arange(start, min(start + FOOTPRINT_ROWS, height)) + 0.5
        x, y = transform * np.meshgrid(cols, rows)
        lon, lat = (np.asarray(a).reshape(x.shape) for a in transform_points(crs, "EPSG:4326", x.ravel(), y.ravel()))
        inside[start : start + len(rows)] = (
            (lon >= footprint[0]) & (lon < footprint[2]) & (lat >= footprint[1]) & (lat < footprint[3])
        )
    return inside


def block_class_counts(
    sources: Sequence[DatasetReader],
    classes: Sequence[int],
    block: Block,
    footprints: Sequence[Footprint] | None = None,
) -> np.ndarray:
    """``(len(classes), height, width)``: the area, in source pixels, of each class in each cell of ``block``.

    With ``footprints``, one per source, a source counts only the pixels whose centre lies in its own
    footprint. Tiles cut at a UTM zone or latitude-band edge carry data some way past it - on both
    sides - and without that rule the strip they share would be counted twice.
    """
    counts = np.zeros((len(classes), block.height, block.width), dtype="float64")
    for i, src in enumerate(sources):
        window = read_window(src, block, [1])
        if window is None:
            continue
        values, transform = window
        own = None if footprints is None else _within(values.shape[1:], transform, src.crs, footprints[i])
        indicators = np.stack([values[0] == value for value in classes])
        if own is not None:
            indicators &= own
        # 0/1 as uint8: GDAL sums in the float64 of the destination, at a quarter of float32's memory
        counts += _warp_sum(indicators.view("uint8"), transform, src.crs, block)
    return counts


def shares(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each class's share of the observed area, NaN where nothing was observed; and the observed area."""
    observed = counts.sum(axis=0)
    seen = observed >= MIN_OBSERVED
    share = np.full(counts.shape, np.nan, dtype="float64")
    share[:, seen] = counts[:, seen] / observed[seen]
    return share, observed


def check_single_cover(observed: np.ndarray, capacity: float, tolerance: float = COVER_TOLERANCE) -> None:
    """Raise when a cell's observed area exceeds ``capacity``, its own area in source pixels, by over ``tolerance``."""
    ratio = observed / capacity
    over = ratio > 1.0 + tolerance
    if not over.any():
        return
    row, col = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
    raise SingleCoverError(
        f"{int(over.sum())} cell(s) received more than {1.0 + tolerance:.2f} times their own area, worst "
        f"{float(ratio[row, col]):.3f} at block row {row}, column {col}: two source tiles cover the same ground"
    )


def _scaled(band: np.ndarray, nodata: float | None, scale: float, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """The band's physical values as float32, zero where it is nodata; and its validity."""
    valid = np.ones(band.shape, dtype=bool) if nodata is None else band != nodata
    value = np.where(valid, band.astype("float32") * np.float32(scale) + np.float32(offset), np.float32(0.0))
    return value.astype("float32"), valid


@dataclass(frozen=True)
class AreaMeans:
    """Per band, the area-weighted mean and the valid area behind it; and the area valid in every band."""

    mean: np.ndarray
    weight: np.ndarray
    valid_all: np.ndarray


def block_area_means(
    sources: Sequence[DatasetReader], bands: Sequence[int], block: Block, scale: float = 1.0, offset: float = 0.0
) -> AreaMeans:
    """Per band, the area-weighted mean of ``scale * value + offset`` over valid pixels, NaN where none is.

    ``mean`` and ``weight`` are ``(len(bands), height, width)``; ``weight`` is each band's valid area in
    source pixels, ``valid_all`` the area valid in all of them at once. Nodata is each band's own, as
    the source declares it.
    """
    total = np.zeros((len(bands), block.height, block.width), dtype="float64")
    weight = np.zeros_like(total)
    valid_all = np.zeros((block.height, block.width), dtype="float64")
    for src in sources:
        window = read_window(src, block, bands)
        if window is None:
            continue
        values, transform = window
        scaled = [_scaled(values[i], src.nodatavals[band - 1], scale, offset) for i, band in enumerate(bands)]
        total += _warp_sum(np.stack([pair[0] for pair in scaled]), transform, src.crs, block)
        valid = np.stack([pair[1] for pair in scaled])
        # validity as uint8, as the class indicators: GDAL sums in the destination's float64
        flags = _warp_sum(np.concatenate([valid, valid.all(axis=0)[None]]).view("uint8"), transform, src.crs, block)
        weight += flags[: len(bands)]
        valid_all += flags[len(bands)]
    mean = np.full(total.shape, np.nan, dtype="float64")
    seen = weight >= MIN_OBSERVED
    mean[seen] = total[seen] / weight[seen]
    return AreaMeans(mean=mean, weight=weight, valid_all=valid_all)


def block_area_mean(
    sources: Sequence[DatasetReader], bands: Sequence[int], block: Block, scale: float = 1.0, offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """``(mean, weight)`` of :func:`block_area_means`."""
    result = block_area_means(sources, bands, block, scale, offset)
    return result.mean, result.weight


def block_capacity(src_crs: object, src_res: tuple[float, float], block: Block) -> np.ndarray:
    """Each cell's own area in source pixels of ``src_res``: what a source with no gap would give it."""
    west, south, east, north = transform_bounds(block.crs, src_crs, *block.bounds, densify_pts=21)
    xres, yres = src_res
    pad = WINDOW_MARGIN
    width = int(np.ceil((east - west) / xres)) + 2 * pad
    height = int(np.ceil((north - south) / yres)) + 2 * pad
    transform = from_origin(west - pad * xres, north + pad * yres, xres, yres)
    return _warp_sum(np.ones((height, width), dtype="float32"), transform, src_crs, block)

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
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds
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
    """``values`` added into the block's cells, each source pixel weighted by its overlap with the cell."""
    out = np.zeros((block.height, block.width), dtype="float64")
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


def block_class_counts(sources: Sequence[DatasetReader], classes: Sequence[int], block: Block) -> np.ndarray:
    """``(len(classes), height, width)``: the area, in source pixels, of each class in each cell of ``block``."""
    counts = np.zeros((len(classes), block.height, block.width), dtype="float64")
    for src in sources:
        window = read_window(src, block, [1])
        if window is None:
            continue
        values, transform = window
        for i, value in enumerate(classes):
            counts[i] += _warp_sum((values[0] == value).astype("float32"), transform, src.crs, block)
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
    """The band's physical values with zero where it is nodata, and its validity, both float32."""
    valid = np.ones(band.shape, dtype=bool) if nodata is None else band != nodata
    value = np.where(valid, band.astype("float32") * np.float32(scale) + np.float32(offset), np.float32(0.0))
    return value.astype("float32"), valid.astype("float32")


def block_area_mean(
    sources: Sequence[DatasetReader], bands: Sequence[int], block: Block, scale: float = 1.0, offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Per band, the area-weighted mean of ``scale * value + offset`` over valid pixels, NaN where none is.

    Returns ``(mean, weight)``, each ``(len(bands), height, width)``; ``weight`` is the valid area in
    source pixels. Nodata is each band's own, as the source declares it.
    """
    total = np.zeros((len(bands), block.height, block.width), dtype="float64")
    weight = np.zeros_like(total)
    for src in sources:
        window = read_window(src, block, bands)
        if window is None:
            continue
        values, transform = window
        for i, band in enumerate(bands):
            value, valid = _scaled(values[i], src.nodatavals[band - 1], scale, offset)
            total[i] += _warp_sum(value, transform, src.crs, block)
            weight[i] += _warp_sum(valid, transform, src.crs, block)
    mean = np.full(total.shape, np.nan, dtype="float64")
    seen = weight >= MIN_OBSERVED
    mean[seen] = total[seen] / weight[seen]
    return mean, weight

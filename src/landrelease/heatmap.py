# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Heat-map rasters of the final and the out-of-fold surface, for QGIS.

For each surface and model, two GeoTIFFs on the prediction grid itself - one pixel per grid cell,
its centre on the cell's point - and beside each the package's style template, copied:

- ``<surface>_<model>_score.tif``: float32, the cell's score; nodata ``-1.0``;
- ``<surface>_<model>_class.tif``: uint8, the area-budget class of that surface's own ranking,
  1 = top 1 % of area, 2 = 1-2 %, 3 = 2-5 %, 4 = 5-10 %, 5 = the rest; nodata ``0``.

Nodata covers both ground outside the boundary and a cell with no score; the latter are counted in
the ``unscored_cells`` tag. The classes are cut at the cell counts of the budget rows of
:mod:`landrelease.oof_metrics`, so class ``<= c`` is exactly the flagged set at that budget.

The grid's axes come from :func:`grid_axes`, which ``Pipeline._prediction_grid`` calls too, so the
rasters and ``predictions.gpkg`` cannot drift apart. What it deliberately does not do: score any
model. It draws what ``final_surface.parquet`` and ``oof_surface.parquet`` hold.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine

from landrelease import oof_metrics

log = logging.getLogger(__name__)

SURFACES = ("final", "oof")
SCORE_NODATA = -1.0
CLASS_NODATA = 0
REST_CLASS = len(oof_metrics.BUDGETS) + 1
BAND_DESCRIPTION = "model score (relative, not a calibrated probability)"
FINAL_CAVEAT = "fitted on all samples; inside known hazards it reflects the training labels"
#: Tiles and the smallest overview kept, in pixels.
BLOCK = 256
MIN_OVERVIEW = 64


@dataclass(frozen=True)
class Lattice:
    """The prediction grid as a raster: its axes, cell size and CRS."""

    xs: np.ndarray
    ys: np.ndarray
    step: float
    crs: str

    @property
    def transform(self) -> Affine:
        """Pixel ``(row, col)`` has its centre on ``(xs[col], ys[len(ys) - 1 - row])``."""
        half = self.step / 2
        return Affine(self.step, 0.0, self.xs[0] - half, 0.0, -self.step, self.ys[0] - half + len(self.ys) * self.step)

    def pixels(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The ``(rows, cols)`` of cell points on the axes."""
        cols = np.rint((np.asarray(x, dtype="float64") - self.xs[0]) / self.step).astype(np.int64)
        rows = len(self.ys) - 1 - np.rint((np.asarray(y, dtype="float64") - self.ys[0]) / self.step).astype(np.int64)
        return rows, cols


def _axis_length(low: float, high: float, step: float) -> int:
    """``len(np.arange(low + step / 2, high, step))``, computed as NumPy does, without allocating."""
    return max(0, math.ceil((high - (low + step / 2)) / step))


def _require_grid(bounds: tuple[float, float, float, float], step: float) -> None:
    """Refuse non-finite bounds, an empty or reversed box, and a step that is not finite and > 0."""
    minx, miny, maxx, maxy = bounds
    finite = all(math.isfinite(v) for v in (*bounds, step))
    if not (finite and step > 0 and minx < maxx and miny < maxy):
        raise ValueError(
            f"the prediction grid needs finite bounds with minx < maxx and miny < maxy and a finite step > 0; "
            f"got bounds {tuple(bounds)!r} and step {step!r}"
        )


def grid_cell_count(bounds: tuple[float, float, float, float], step: float, *, max_cells: int) -> int:
    """The number of cells :func:`grid_axes` would lay over ``bounds``, computed without allocating its axes.

    Raises ``ValueError`` on bad bounds or step, and above ``max_cells`` (``predict.max_grid_cells``).
    """
    _require_grid(bounds, step)
    minx, miny, maxx, maxy = bounds
    cells = _axis_length(minx, maxx, step) * _axis_length(miny, maxy, step)
    if cells > max_cells:
        raise ValueError(
            f"the grid would have {cells:,} cells, above predict.max_grid_cells = {max_cells:,}; raise "
            f"predict.max_grid_cells to at least {cells:,}, or use a coarser predict.grid_resolution_m"
        )
    return cells


def grid_axes(
    bounds: tuple[float, float, float, float], step: float, *, max_cells: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres along x and y over ``bounds``: the first half a step in, then every ``step``.

    :func:`grid_cell_count` refuses bad bounds or step, and a grid above ``max_cells``, before anything is
    allocated.
    """
    grid_cell_count(bounds, step, max_cells=max_cells)
    minx, miny, maxx, maxy = bounds
    return np.arange(minx + step / 2, maxx, step), np.arange(miny + step / 2, maxy, step)


def surface_frame(run_id: str, cell_ids: np.ndarray, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per cell and model, ``run_id`` first: the file carries the run, since its name does not."""
    frames = [pd.DataFrame({"cell_id": cell_ids, "model": name, "score": score}) for name, score in scores.items()]
    frame = pd.concat(frames, ignore_index=True)
    frame.insert(0, "run_id", pd.Categorical([run_id] * len(frame)))
    return frame


def budget_classes(score: np.ndarray) -> np.ndarray:
    """Each cell's class, 1-4 by budget and 5 for the rest, by the budget rows' ranking; 0 where unscored."""
    order = oof_metrics.rank_order(score)
    cuts = [oof_metrics.budget_count(share, len(order)) for share in oof_metrics.BUDGETS]
    classes = np.full(len(score), CLASS_NODATA, dtype="uint8")
    classes[order] = np.searchsorted(cuts, np.arange(len(order)), side="right") + 1
    return classes


def write_surface(
    folder: Path, lattice: Lattice, xy: tuple[np.ndarray, np.ndarray], tags: dict[str, str], score: np.ndarray
) -> list[Path]:
    """The score and class files of one surface and model, each with its style beside it."""
    stem = f"{tags['surface']}_{tags['model']}"
    tags = {**tags, "unscored_cells": str(int(np.isnan(score).sum()))}
    if tags["surface"] == "final":
        tags["caveat"] = FINAL_CAVEAT
    pixels = lattice.pixels(*xy)
    values = np.where(np.isnan(score), SCORE_NODATA, score).astype("float32")
    classes = budget_classes(score)
    written = [
        _write_tif(folder / f"{stem}_score.tif", lattice, pixels, values, SCORE_NODATA, Resampling.average, tags),
        _write_tif(folder / f"{stem}_class.tif", lattice, pixels, classes, CLASS_NODATA, Resampling.nearest, tags),
    ]
    for path, kind in zip(written, ("score", "class"), strict=True):
        path.with_suffix(".qml").write_bytes(style_template(kind))
    log.info("heat map %s: %s", stem, ", ".join(path.name for path in written))
    return written


def write_classes(
    path: Path, lattice: Lattice, xy: tuple[np.ndarray, np.ndarray], classes: np.ndarray, tags: dict[str, str]
) -> Path:
    """A uint8 class raster on ``lattice``, nodata :data:`CLASS_NODATA`: the field map's priority classes."""
    pixels = lattice.pixels(*xy)
    return _write_tif(path, lattice, pixels, classes.astype("uint8"), CLASS_NODATA, Resampling.nearest, tags)


def style_template(kind: str) -> bytes:
    """The packaged QGIS style for ``kind`` (``score`` or ``class``), read through importlib.resources."""
    return resources.files("landrelease").joinpath("styles", f"{kind}.qml").read_bytes()


def overview_factors(width: int, height: int) -> list[int]:
    """Powers of two down to an overview of about :data:`MIN_OVERVIEW` pixels; at least one level."""
    size = max(width, height)
    factors = [2**i for i in range(1, 32) if size // 2**i >= MIN_OVERVIEW]
    return factors or [2]


def _write_tif(
    path: Path,
    lattice: Lattice,
    pixels: tuple[np.ndarray, np.ndarray],
    values: np.ndarray,
    nodata: float,
    resampling: Resampling,
    tags: dict[str, str],
) -> Path:
    """One tiled, DEFLATE-compressed band with internal overviews; ``values`` per cell, nodata elsewhere."""
    height, width = len(lattice.ys), len(lattice.xs)
    band = np.full((height, width), nodata, dtype=values.dtype)
    band[pixels] = values
    floating = np.issubdtype(values.dtype, np.floating)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": values.dtype.name,
        "crs": lattice.crs,
        "transform": lattice.transform,
        "nodata": nodata,
        "tiled": True,
        "blockxsize": BLOCK,
        "blockysize": BLOCK,
        "compress": "deflate",
        "predictor": 3 if floating else 1,
        "BIGTIFF": "IF_SAFER",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(band, 1)
        if floating:
            dst.set_band_description(1, BAND_DESCRIPTION)
        dst.update_tags(**tags)
        dst.build_overviews(overview_factors(width, height), resampling)
        dst.update_tags(ns="rio_overview", resampling=resampling.name)
    return path

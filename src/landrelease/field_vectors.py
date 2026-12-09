# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's vector layers, valid as written (owner, 2026-12-09).

The class polygons are unions of grid cells (``field_output.class_polygons``). Rings that touch at a cell corner make
the union invalid in the run's projected CRS, and cell corners that lie on a neighbour's edge only to the last bit
cross once the layer is reprojected. So:

* :func:`valid_layer` repairs a projected layer (``shapely.make_valid``, method ``structure``) and checks that every
  geometry is valid and no record's area moved by more than :data:`AREA_TOLERANCE_M2_PER_KM2`;
* :func:`write_geojson` writes the class polygons in EPSG:4326: reprojected, repaired, snapped to
  :data:`SNAP_DEG`, repaired again, written with :data:`DECIMALS` decimals, then read back and checked. Each repair
  is held to the same tolerance; the snap itself moves a vertex by at most :data:`SNAP_SHIFT_M`, so its area change
  is held to :func:`snap_allowance_m2` on top. A failed check raises :class:`VectorCheckError` and leaves no file.

Areas are always measured in the layer's projected CRS, the GeoJSON's after reprojecting it back.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import shapely

log = logging.getLogger(__name__)

#: A repair may move a class area by at most this many m² per km² of the class (owner, 2026-12-09).
AREA_TOLERANCE_M2_PER_KM2 = 1.0
#: The GeoJSON's coordinate grid in degrees, and its decimals (owner, 2026-12-09).
SNAP_DEG = 1e-6
DECIMALS = 6
#: The farthest a vertex moves when snapped to :data:`SNAP_DEG`: half the grid cell's diagonal where a degree of
#: longitude is longest (the equator, 111,320 m), 0.5e-6 x 111,320 x sqrt(2) = 0.0787 m, rounded up.
SNAP_SHIFT_M = 0.08
GEOJSON_CRS = "EPSG:4326"


class VectorCheckError(ValueError):
    """A field-map layer could not be made valid without changing a class area; nothing was written."""


def valid_layer(frame: gpd.GeoDataFrame, what: str) -> gpd.GeoDataFrame:
    """``frame`` with every invalid geometry repaired; refused if one stays invalid or a class area moves."""
    _need_projected(frame, what)
    geoms = frame.geometry.to_numpy()
    repaired = _repaired(geoms)
    _check_areas(shapely.area(geoms), shapely.area(repaired), frame, what, "repair")
    _check_valid(repaired, frame, what)
    return frame.set_geometry(gpd.GeoSeries(repaired, index=frame.index, crs=frame.crs))


def snap_allowance_m2(frame: gpd.GeoDataFrame) -> np.ndarray:
    """Per record, the most the snap to :data:`SNAP_DEG` can move its area (m²): each edge sweeps at most its length
    times :data:`SNAP_SHIFT_M`, and each vertex adds at most that shift squared."""
    geoms = frame.geometry.to_numpy()
    return shapely.length(geoms) * SNAP_SHIFT_M + shapely.get_num_coordinates(geoms) * SNAP_SHIFT_M**2


def write_geojson(frame: gpd.GeoDataFrame, path: Path, attrs: dict[str, str]) -> Path:
    """Write ``frame`` (valid, projected) as GeoJSON in EPSG:4326 with ``attrs`` on every feature; read it back and
    check it. On any failed check the file is removed and :class:`VectorCheckError` raised."""
    _need_projected(frame, str(path.name))
    what = f"{path.name}"
    target = shapely.area(frame.geometry.to_numpy())
    reprojected = frame.to_crs(GEOJSON_CRS).geometry.to_numpy()
    repaired = _repaired(reprojected)
    _check_areas(target, _area_in(repaired, frame), frame, what, "repair after reprojection")
    snapped = shapely.set_precision(repaired, SNAP_DEG, mode="pointwise")
    final = _repaired(snapped)
    _check_areas(_area_in(snapped, frame), _area_in(final, frame), frame, what, "repair after the snap")
    _check_areas(target, _area_in(final, frame), frame, what, "snap", snap_allowance_m2(frame))
    _check_valid(final, frame, what)
    out = gpd.GeoDataFrame(frame.drop(columns=frame.geometry.name).assign(**attrs), geometry=final, crs=GEOJSON_CRS)
    path.unlink(missing_ok=True)
    pyogrio.write_dataframe(
        out, path, driver="GeoJSON", layer_options={"COORDINATE_PRECISION": DECIMALS, "RFC7946": "YES"}
    )
    try:
        _check_read_back(path, frame, _area_in(final, frame))
    except VectorCheckError:
        path.unlink(missing_ok=True)
        raise
    log.info("%s: %d class polygon(s) in %s, valid on reading back", what, len(out), GEOJSON_CRS)
    return path


def _check_read_back(path: Path, frame: gpd.GeoDataFrame, written: np.ndarray) -> None:
    back = gpd.read_file(path)
    what = f"{path.name} read back"
    if len(back) != len(frame):
        raise VectorCheckError(f"{what}: {len(back)} record(s), {len(frame)} written")
    geoms = back.geometry.to_numpy()
    _check_valid(geoms, frame, what)
    _check_areas(written, _area_in(geoms, frame), frame, what, "writing")


def _need_projected(frame: gpd.GeoDataFrame, what: str) -> None:
    if frame.crs is None or not frame.crs.is_projected:
        raise VectorCheckError(f"{what}: the layer needs a projected CRS to measure its areas, got {frame.crs}")


def _repaired(geoms: np.ndarray) -> np.ndarray:
    """Every invalid geometry made valid, keeping its polygons (no collapsed lines or points)."""
    out = geoms.copy()
    bad = ~shapely.is_valid(geoms)
    if bad.any():
        out[bad] = shapely.make_valid(geoms[bad], method="structure", keep_collapsed=False)
    return out


def _area_in(geoms: np.ndarray, frame: gpd.GeoDataFrame) -> np.ndarray:
    """The areas (m²) of 4326 geometries, measured in ``frame``'s projected CRS."""
    return gpd.GeoSeries(geoms, crs=GEOJSON_CRS).to_crs(frame.crs).area.to_numpy()


def _check_areas(
    before: np.ndarray,
    after: np.ndarray,
    frame: gpd.GeoDataFrame,
    what: str,
    step: str,
    extra_m2: np.ndarray | None = None,
) -> None:
    change = np.abs(after - before)
    allowed = before / 1e6 * AREA_TOLERANCE_M2_PER_KM2 + (0.0 if extra_m2 is None else extra_m2)
    for k in np.flatnonzero(change > allowed):
        per_km2 = change[k] / (before[k] / 1e6) if before[k] > 0 else float("inf")
        raise VectorCheckError(
            f"{what}: class {frame['class'].iloc[k]} - the {step} would change its area by {change[k]:.1f} m2 "
            f"({per_km2:.2f} m2 per km2; allowed {AREA_TOLERANCE_M2_PER_KM2:g} m2 per km2"
            f"{' plus the snap bound' if extra_m2 is not None else ''}); nothing written"
        )


def _check_valid(geoms: np.ndarray, frame: gpd.GeoDataFrame, what: str) -> None:
    for k in np.flatnonzero(~shapely.is_valid(geoms)):
        reason = shapely.is_valid_reason(geoms[k])
        raise VectorCheckError(f"{what}: class {frame['class'].iloc[k]} is invalid ({reason}); nothing written")

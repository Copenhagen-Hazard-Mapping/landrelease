# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Metric CRS resolution and validation.

Every geometric quantity in the method is expressed in metres: the 50/500/5000 m hard-negative
buffers, the distance-to-layer features, the spatial-CV block size and the prediction grid
step. That is only meaningful if the working CRS is a *projected* CRS whose units are metres
**and** whose scale distortion over the study area is negligible.

``EPSG:3857`` (Web Mercator) satisfies the first condition and violates the second: its scale
factor is ``1 / cos(latitude)``, so one "metre" of Web Mercator is 0.83 real metres in
Afghanistan (~34 deg N) and 0.98 real metres in Cambodia (~12 deg N). Using it would silently
turn a 500 m buffer into a ~414 m buffer, and would do so by a different amount in the north
of a country than in the south. This module therefore

* resolves ``crs_metric: auto`` to the UTM zone covering the data, and
* refuses a CRS whose units are not metres, and warns about a known non-conformal global mercator
  (refusing it too when ``strict``).

Synthetic scenes are generated directly in the configured CRS as a flat plane, so they are
unaffected either way.
"""

from __future__ import annotations

import math
import warnings

import geopandas as gpd
from pyproj import CRS
from pyproj.exceptions import CRSError

AUTO = "auto"

#: Projected CRSs that are metre-denominated but strongly scale-distorted away from
#: their standard parallel. Using them for metric work triggers a warning.
_DISTORTED_GLOBAL = {"EPSG:3857", "EPSG:900913", "EPSG:3785"}


def utm_epsg_for_lonlat(lon: float, lat: float) -> str:
    """Return the EPSG code of the UTM zone containing ``(lon, lat)``.

    Northern-hemisphere zones are ``326xx``, southern ones ``327xx``. Longitudes are wrapped
    into ``[-180, 180)`` so that antimeridian-crossing inputs still resolve to a valid zone.
    """
    lon = ((float(lon) + 180.0) % 360.0) - 180.0
    lat = float(lat)
    zone = math.floor((lon + 180.0) / 6.0) + 1
    zone = min(max(zone, 1), 60)
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def utm_crs_for(gdf: gpd.GeoDataFrame) -> str:
    """Pick the UTM CRS covering the centroid of ``gdf``'s total bounds.

    Requires ``gdf`` to carry a CRS; the bounds are converted to geographic coordinates
    first so the function works whatever the input projection is.
    """
    if gdf.crs is None:
        raise ValueError("cannot derive a UTM zone from a layer without a CRS")
    geographic = gdf if CRS.from_user_input(gdf.crs).is_geographic else gdf.to_crs("EPSG:4326")
    minx, miny, maxx, maxy = geographic.total_bounds
    return utm_epsg_for_lonlat((minx + maxx) / 2.0, (miny + maxy) / 2.0)


def describe(crs: str) -> tuple[bool, str | None]:
    """Return ``(is_metric_projected, unit_name)`` for a CRS identifier."""
    parsed = CRS.from_user_input(crs)
    if parsed.is_geographic:
        return False, "degree"
    units = {ax.unit_name for ax in parsed.axis_info}
    metric = units <= {"metre", "meter", "m"}
    return metric, ", ".join(sorted(units))


def validate(crs: str, *, strict: bool = False) -> None:
    """Raise if ``crs`` is not metre-denominated; warn about a global Mercator, raising instead when ``strict``.

    A CRS in degrees is refused whatever ``strict`` says: every buffer, distance and grid step would be read as
    degrees, which no run can be right with.
    """
    metric, units = describe(crs)
    if not metric:
        raise ValueError(
            f"crs_metric={crs!r} has units {units!r}, not metres. Buffers, distances and the "
            "prediction grid step are all interpreted as metres and would be wrong."
        )
    if _normalise(crs) in _DISTORTED_GLOBAL:
        msg = (
            f"crs_metric={crs!r} is a global Mercator: its scale factor is 1/cos(latitude), so "
            "metre-denominated buffers and distances are inflated away from the equator. Use "
            "'auto' (UTM) or an appropriate national grid for real data."
        )
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)


def _normalise(crs: str) -> str:
    try:
        parsed = CRS.from_user_input(crs)
    except (CRSError, TypeError, ValueError):  # pragma: no cover - defensive
        return str(crs).upper()
    code = parsed.to_epsg()
    return f"EPSG:{code}" if code else str(crs).upper()


def resolve(configured: str, reference: gpd.GeoDataFrame | None = None, *, strict: bool = False) -> str:
    """Resolve the configured metric CRS, expanding ``auto`` against ``reference``.

    ``reference`` is normally the hazard or boundary layer as read from disk (in its native
    CRS). When ``configured`` is not ``auto`` the value is returned unchanged after
    validation, so an explicit national grid always wins over the automatic choice.
    """
    if str(configured).strip().lower() == AUTO:
        if reference is None:
            raise ValueError("crs_metric='auto' requires a reference layer to derive the UTM zone")
        resolved = utm_crs_for(reference)
        validate(resolved, strict=strict)
        return resolved
    validate(str(configured), strict=strict)
    return str(configured)

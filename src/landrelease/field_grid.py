# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Latitude and longitude ticks along the field map's frame (owner, 2026-12-07, item 2g).

The page is drawn in the run's projected CRS, so a meridian or a parallel is not a straight line along the frame's
axes. Each tick is therefore placed where its meridian crosses the top edge (longitude) or its parallel crosses the
left edge (latitude), read from the edge sampled densely and transformed to WGS 84 - so a reader can find the same
line on a GPS or a paper map. The step is the coarsest of :data:`STEPS_MIN` (arc minutes) that gives at least
:data:`MIN_TICKS` ticks on the edge. Labels in degrees and minutes: ``44°30′E``, ``36°N``. Pure, no drawing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from pyproj import Transformer

#: Candidate steps in arc minutes, coarse to fine.
STEPS_MIN = (600, 300, 120, 60, 30, 15, 10, 5, 2, 1)
MIN_TICKS = 3
#: Points sampled along an edge to find the crossings.
SAMPLES = 400
_LABEL = re.compile(r"^(\d+)°(?:(\d\d)′)?([NSEW])$")


@dataclass(frozen=True)
class Ticks:
    """Tick positions in the map's CRS with their labels: ``top`` (x, longitude), ``left`` (y, latitude)."""

    top: tuple[tuple[float, str], ...]
    left: tuple[tuple[float, str], ...]


def label(degrees: float, axis: str) -> str:
    """``degrees`` (on a whole arc minute) as ``44°30′E``; ``axis`` is ``lon`` or ``lat``."""
    minutes = round(abs(degrees) * 60)
    hemisphere = ("E" if degrees >= 0 else "W") if axis == "lon" else ("N" if degrees >= 0 else "S")
    whole, rest = divmod(minutes, 60)
    return f"{whole}°{rest:02d}′{hemisphere}" if rest else f"{whole}°{hemisphere}"


def parse(text: str) -> float:
    """A label back to signed degrees (the tests' check)."""
    match = _LABEL.match(text)
    if match is None:
        raise ValueError(f"not a tick label: {text!r}")
    value = int(match[1]) + int(match[2] or 0) / 60
    return -value if match[3] in "SW" else value


def _crossings(along: np.ndarray, values: np.ndarray, axis: str) -> tuple[tuple[float, str], ...]:
    """Where ``values`` (degrees, monotonic along the edge) cross whole steps, on the coarsest step with enough."""
    order = np.argsort(values)
    low, high = float(values.min()), float(values.max())
    for step_min in STEPS_MIN:
        step = step_min / 60
        first = math.ceil(low / step - 1e-9)
        found = [k * step for k in range(first, math.floor(high / step + 1e-9) + 1)]
        if len(found) >= MIN_TICKS:
            return tuple((float(np.interp(v, values[order], along[order])), label(v, axis)) for v in found)
    return ()


def ticks(crs: str, bounds: tuple[float, float, float, float]) -> Ticks:
    """The ticks along the top and left edges of ``bounds`` (left, bottom, right, top) in ``crs``."""
    left, bottom, right, top = bounds
    to_geo = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    xs = np.linspace(left, right, SAMPLES)
    lons, _ = to_geo.transform(xs, np.full(SAMPLES, top))
    ys = np.linspace(bottom, top, SAMPLES)
    _, lats = to_geo.transform(np.full(SAMPLES, left), ys)
    return Ticks(_crossings(xs, np.asarray(lons), "lon"), _crossings(ys, np.asarray(lats), "lat"))

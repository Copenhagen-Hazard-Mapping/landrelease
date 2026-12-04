# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The ``field:`` block of a run config: how the field map cuts its priority classes.

Its own module because ``config.py`` is already above the module-size limit (a baseline item); ``Config`` holds it
as ``field_map``. It is read and validated at config load, and it is outside the settings fingerprint: the field
map draws a finished run and cannot change what was trained or selected.

* ``rule``: ``area_share`` (variant A, the default, owner 2026-11-23) or ``hazard_share`` (variant B).
* ``limits``: A's upper edges of classes 1-3 as shares of the assessed area.
* ``hazard_targets``: B's share of the known hazard ground each edge must reach in testing.
* ``max_limits``: B's cap on each edge.
* ``min_sites``: below this many known hazard sites A says "too few" and B falls back to A.
* ``base_layers``: which of :data:`BASE_LAYERS` the map page draws under the classes, each named in the face's
  base-layer legend (owner, 2026-12-04). Roads and rivers by default; buildings are left out by default, because at
  the scale of a whole area they read as an unnamed grey scatter and the named places stand for settlements.
* ``place_labels``: layers whose largest named features are labelled on the map page (:class:`PlaceLayer`), the
  names read at run time from the layer's ``name_field``; none by default.

Limits and caps are ascending, above 0, below 1 and multiples of 0.005: the evaluation's coverage curve has a point
every 0.5 % of the assessed area, so each limit's number is read from it, never interpolated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from itertools import pairwise
from typing import Any

RULES = ("area_share", "hazard_share")
#: The base layers the map page can draw, by path key; each has a ``base.<key>`` row in the label table.
BASE_LAYERS = ("roads", "waterways", "buildings")
#: The most labels one layer may ask for: more would cover the classes they are meant to locate.
MAX_LABELS = 50
#: The coverage curve's step (``oof_metrics.CURVE_STEP``): every limit lies on it.
STEP = 0.005


@dataclass(frozen=True)
class PlaceLayer:
    """A layer whose largest named features the map page labels.

    ``path`` is relative to the workspace root, an extension-less stem or a file. ``size_field`` ranks the features,
    largest first; without it polygons rank by area and lines by length, and points are refused. ``count`` labels
    at most this many.
    """

    path: str
    name_field: str
    size_field: str | None = None
    count: int = 10

    def __post_init__(self) -> None:
        for key in ("path", "name_field"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"field.place_labels: {key} must be a non-empty string, got {value!r}")
        if self.size_field is not None and (not isinstance(self.size_field, str) or not self.size_field.strip()):
            raise ValueError(f"field.place_labels: size_field must be a field name or absent, got {self.size_field!r}")
        if not isinstance(self.count, int) or isinstance(self.count, bool) or not 0 <= self.count <= MAX_LABELS:
            raise ValueError(f"field.place_labels: count must be an integer 0-{MAX_LABELS}, got {self.count!r}")


@dataclass(frozen=True)
class FieldCfg:
    rule: str = "area_share"
    limits: list[float] = field(default_factory=lambda: [0.02, 0.05, 0.10])
    hazard_targets: list[float] = field(default_factory=lambda: [0.5, 0.75, 0.9])
    max_limits: list[float] = field(default_factory=lambda: [0.05, 0.15, 0.30])
    min_sites: int = 30
    base_layers: list[str] = field(default_factory=lambda: ["roads", "waterways"])
    place_labels: tuple[PlaceLayer, ...] = ()

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"field.rule must be one of {list(RULES)}, got {self.rule!r}")
        for key in ("limits", "max_limits"):
            _require_edges(f"field.{key}", getattr(self, key), on_step=True)
        _require_edges("field.hazard_targets", self.hazard_targets, on_step=False)
        if not isinstance(self.min_sites, int) or isinstance(self.min_sites, bool) or self.min_sites < 1:
            raise ValueError(f"field.min_sites must be an integer >= 1, got {self.min_sites!r}")
        known = isinstance(self.base_layers, list) and all(name in BASE_LAYERS for name in self.base_layers)
        if not known or len(set(self.base_layers)) != len(self.base_layers):
            raise ValueError(
                f"field.base_layers must list each of {list(BASE_LAYERS)} at most once, got {self.base_layers!r}"
            )
        object.__setattr__(self, "place_labels", _place_layers(self.place_labels))


def _place_layers(values: object) -> tuple[PlaceLayer, ...]:
    """The ``place_labels`` list as :class:`PlaceLayer` items; an unknown key is refused, naming it."""
    listed = isinstance(values, list | tuple)
    if not listed:
        raise ValueError(f"field.place_labels must be a list of layers, got {values!r}")
    allowed = {f.name for f in fields(PlaceLayer)}
    layers = []
    for value in values:
        if isinstance(value, PlaceLayer):
            layers.append(value)
            continue
        mapping = isinstance(value, dict)
        if not mapping:
            raise ValueError(f"field.place_labels: each layer must be a mapping, got {value!r}")
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"field.place_labels: unknown key(s) {unknown}; expected some of {sorted(allowed)}")
        layers.append(_place_layer(value))
    return tuple(layers)


def _place_layer(value: dict[str, Any]) -> PlaceLayer:
    if "name_field" not in value or "path" not in value:
        raise ValueError(f"field.place_labels: each layer needs path and name_field, got {value!r}")
    return PlaceLayer(**value)


def _require_edges(key: str, values: object, *, on_step: bool) -> None:
    """Three finite numbers, strictly ascending, above 0; limits below 1 and on the curve's step, targets <= 1."""
    numbers = isinstance(values, list | tuple) and all(
        isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in values
    )
    if not numbers or len(values) != 3:
        raise ValueError(f"{key} must be a list of three numbers, got {values!r}")
    if not all(a < b for a, b in pairwise(values)):
        raise ValueError(f"{key} must be strictly ascending, got {values!r}")
    if values[0] <= 0:
        raise ValueError(f"{key} must lie above 0, got {values!r}")
    if on_step and values[-1] >= 1:
        raise ValueError(f"{key} must lie below 1, got {values!r}")
    if not on_step and values[-1] > 1:
        raise ValueError(f"{key} must not exceed 1, got {values!r}")
    if on_step and any(abs(v / STEP - round(v / STEP)) > 1e-9 for v in values):
        raise ValueError(f"{key} must be multiples of {STEP} (the coverage curve's 0.5 % step), got {values!r}")

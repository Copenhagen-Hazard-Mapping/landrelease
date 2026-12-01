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

Limits and caps are ascending, above 0, below 1 and multiples of 0.005: the evaluation's coverage curve has a point
every 0.5 % of the assessed area, so each limit's number is read from it, never interpolated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import pairwise

RULES = ("area_share", "hazard_share")
#: The coverage curve's step (``oof_metrics.CURVE_STEP``): every limit lies on it.
STEP = 0.005


@dataclass(frozen=True)
class FieldCfg:
    rule: str = "area_share"
    limits: list[float] = field(default_factory=lambda: [0.02, 0.05, 0.10])
    hazard_targets: list[float] = field(default_factory=lambda: [0.5, 0.75, 0.9])
    max_limits: list[float] = field(default_factory=lambda: [0.05, 0.15, 0.30])
    min_sites: int = 30

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"field.rule must be one of {list(RULES)}, got {self.rule!r}")
        for key in ("limits", "max_limits"):
            _require_edges(f"field.{key}", getattr(self, key), on_step=True)
        _require_edges("field.hazard_targets", self.hazard_targets, on_step=False)
        if not isinstance(self.min_sites, int) or isinstance(self.min_sites, bool) or self.min_sites < 1:
            raise ValueError(f"field.min_sites must be an integer >= 1, got {self.min_sites!r}")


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

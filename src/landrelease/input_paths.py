# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""When two runs' recorded input paths of one key differ, which accepted case they are, if any (owner, 2026-11-25).

Used by ``scripts/compare_metrics.py``, whose docstring states the rule: ``resolved_inputs.<key>`` records a path
relative to the workspace in newer runs and an absolute one in older runs. Two differing paths of one top-level key are

* *another notation* (:data:`NOTATION`) when one is absolute, the other relative to the workspace, and the absolute
  one ends in ``/`` and the relative one;
* *the same name in another directory* (:data:`OTHER_DIRECTORY`) when they share the file name otherwise.

Another file name, or a value that is not text on either side, is no case. Which cases a comparison allows, and
when, is the script's decision: this module only names the case.
"""

from __future__ import annotations

import re

from landrelease.paths import OUTSIDE as _OUTSIDE

#: A top-level recorded input path: ``resolved_inputs.<key>``, the key without a dot.
KEY = re.compile(r"resolved_inputs\.[^.]+")
OUTSIDE = f"{_OUTSIDE}/"
NOTATION, OTHER_DIRECTORY = "notation", "other directory"


def form(path: str) -> str:
    """``outside``, ``absolute`` or ``workspace``: how a recorded path is written."""
    if path.startswith(OUTSIDE):
        return "outside"
    return "absolute" if path.startswith("/") else "workspace"


def case(a: str, b: str) -> str | None:
    """Which case two differing recorded paths of one key are, or ``None`` (another file name)."""
    if a.rsplit("/", 1)[-1] != b.rsplit("/", 1)[-1]:
        return None
    longer, shorter = (a, b) if len(a) > len(b) else (b, a)
    if form(longer) == "absolute" and form(shorter) == "workspace" and longer.endswith(f"/{shorter}"):
        return NOTATION
    return OTHER_DIRECTORY


def accepted(a: object, b: object, where: str, allowed: frozenset[str]) -> str | None:
    """The case of two differing values at key path ``where`` when it is one of ``allowed``; else ``None``."""
    if not (allowed and isinstance(a, str) and isinstance(b, str) and KEY.fullmatch(where)):
        return None
    found = case(a, b)
    return found if found in allowed else None

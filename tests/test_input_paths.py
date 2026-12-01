# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The comparison's rule for two differing recorded input paths (:mod:`landrelease.input_paths`), case by case.

The same rule end to end, through ``scripts/compare_metrics.py`` and the score check, is in ``test_score_check.py``.
"""

from __future__ import annotations

import pytest

from landrelease import input_paths as IP
from landrelease.paths import OUTSIDE

BOTH = frozenset({IP.NOTATION, IP.OTHER_DIRECTORY})
KEY = "resolved_inputs.hazards"


@pytest.mark.parametrize(
    ("path", "form"),
    [("/data/ws/inputs/h.gpkg", "absolute"), ("inputs/h.gpkg", "workspace"), (f"{OUTSIDE}/h.gpkg", "outside")],
)
def test_the_form_of_a_recorded_path(path, form):
    assert IP.form(path) == form


@pytest.mark.parametrize(
    ("a", "b", "case"),
    [
        ("/data/ws/inputs/h.gpkg", "inputs/h.gpkg", IP.NOTATION),
        ("inputs/h.gpkg", "/data/ws/inputs/h.gpkg", IP.NOTATION),  # either side
        ("/data/ws/inputs/h.gpkg", "other/h.gpkg", IP.OTHER_DIRECTORY),  # not the relative path's ending
        ("/data/ws/inputs/h.gpkg", "/other/inputs/h.gpkg", IP.OTHER_DIRECTORY),  # two absolute paths
        ("/data/ws/xinputs/h.gpkg", "inputs/h.gpkg", IP.OTHER_DIRECTORY),  # an ending only at a "/"
        ("/data/ws/inputs/h.gpkg", "inputs/r.gpkg", None),  # another file name
    ],
)
def test_the_case_of_two_paths(a, b, case):
    assert IP.case(a, b) == case


def test_a_case_is_accepted_only_where_allowed_at_a_top_level_input_key():
    a, b = "/data/ws/inputs/h.gpkg", "other/h.gpkg"
    assert IP.accepted(a, b, KEY, BOTH) == IP.OTHER_DIRECTORY
    assert IP.accepted(a, b, KEY, frozenset({IP.NOTATION})) is None
    assert IP.accepted(a, b, KEY, frozenset()) is None
    assert IP.accepted(a, b, "models.rf.resolved_inputs.hazards", BOTH) is None
    assert IP.accepted(a, b, "resolved_inputs.hazards.path", BOTH) is None
    assert IP.accepted(a, None, KEY, BOTH) is None
    assert IP.accepted("/data/ws/inputs/h.gpkg", "inputs/h.gpkg", "resolved_inputs.layers[0]", BOTH) == IP.NOTATION

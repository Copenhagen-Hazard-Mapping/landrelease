# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease.paths.shown``: a path as it may be recorded - relative to a base, never absolute, never ``..``."""

from __future__ import annotations

from landrelease.paths import OUTSIDE, shown


def test_a_path_inside_the_base_is_shown_relative_to_it(tmp_path):
    workspace = tmp_path / "ws"
    assert shown(workspace / "data" / "raw" / "hazards.gpkg", workspace) == "data/raw/hazards.gpkg"


def test_the_first_base_that_holds_the_path_wins(tmp_path):
    workspace = tmp_path / "ws"
    target = workspace / "data" / "roads.gpkg"
    assert shown(target, workspace, tmp_path) == "data/roads.gpkg"
    assert shown(target, tmp_path, workspace) == "ws/data/roads.gpkg"


def test_a_path_outside_every_base_is_shown_by_name_only(tmp_path):
    assert shown(tmp_path / "elsewhere" / "elevation.tif", tmp_path / "ws") == "<outside>/elevation.tif"
    assert OUTSIDE == "<outside>"


def test_dot_dot_is_resolved_before_the_base_is_tested(tmp_path):
    workspace = tmp_path / "ws"
    assert shown(workspace / "data" / ".." / ".." / "other" / "z.gpkg", workspace) == "<outside>/z.gpkg"
    assert shown(workspace / "data" / ".." / "b.gpkg", workspace) == "b.gpkg"

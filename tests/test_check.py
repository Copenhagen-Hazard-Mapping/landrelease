# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pre-flight check.

The bar for a pre-flight command is not that it prints something, but that its verdict
matches what a run would actually do: nothing it passes may then fail, and the faults worth
having a check for are the ones a run does *not* raise on.
"""

from __future__ import annotations

import json

import numpy as np
from shapely.geometry import Point

from landrelease import io
from landrelease.check import ERROR, INFO, WARN, check_config
from landrelease.provenance import PROVENANCE_FIELD


def _messages(report, level, scope=None):
    return [f.message for f in report.of(level) if scope is None or f.scope == scope]


def test_a_complete_scene_passes(scene):
    report = check_config(scene)
    assert report.ok, [str(f) for f in report.of(ERROR)]
    assert report.of(INFO), "a passing report should still state what it found"


def test_a_missing_required_layer_is_an_error_naming_it(scene):
    scene.path("roads").unlink()
    report = check_config(scene)
    assert not report.ok
    assert any("required layer missing" in m for m in _messages(report, ERROR, "roads"))


def test_a_missing_required_raster_is_an_error(scene):
    scene.path("elevation").unlink()
    report = check_config(scene)
    assert not report.ok
    assert any("required" in m and "raster" in m for m in _messages(report, ERROR, "elevation"))


def test_a_missing_optional_layer_is_only_a_warning(scene):
    scene.path("health").unlink()
    report = check_config(scene)
    assert report.ok, "an optional layer must not block a run"
    assert any("optional layer absent" in m for m in _messages(report, WARN, "health"))


def test_an_unreadable_layer_is_an_error(scene):
    scene.path("buildings").write_bytes(b"not a geopackage")
    report = check_config(scene)
    assert not report.ok
    assert any("unreadable" in m for m in _messages(report, ERROR, "buildings"))


def test_hazards_that_miss_the_boundary_are_an_error(scene):
    """The fault this command exists for: the run completes and the model is meaningless."""
    hazards = io.read_vec(scene.path("hazards"))
    moved = hazards.set_geometry(hazards.geometry.translate(xoff=500_000, yoff=500_000))
    io.write_vec(moved, scene.path("hazards"))

    report = check_config(scene)
    assert not report.ok
    assert any("no hazard polygon intersects the boundary" in m for m in _messages(report, ERROR, "boundary"))


def test_a_declared_type_field_that_is_absent_is_a_warning(scene):
    """`nearest_attributes` falls back to 'unknown' with only a log line."""
    health = io.read_vec(scene.path("health")).drop(columns=["amenity"])
    io.write_vec(health, scene.path("health"))
    report = check_config(scene)
    assert report.ok
    assert any("type_field 'amenity' is absent" in m for m in _messages(report, WARN, "health"))


def test_a_declared_value_field_that_is_absent_is_a_warning(scene):
    conflicts = io.read_vec(scene.path("conflicts")).drop(columns=["best"])
    io.write_vec(conflicts, scene.path("conflicts"))
    report = check_config(scene)
    assert report.ok
    assert any("value field 'best' is absent" in m for m in _messages(report, WARN, "conflicts"))


def test_an_undeclared_provenance_is_flagged(scene):
    """A layer with no provenance is warned about; the generator's own output is not.

    `synth` stamps `dataProvenance: synthetic` on every vector layer it writes, so the warning
    is exercised by stripping the column rather than by relying on the scene lacking it.
    """
    stripped = io.read_vec(scene.path("hazards")).drop(columns=[PROVENANCE_FIELD])
    io.write_vec(stripped, scene.path("hazards"))
    report = check_config(scene)
    assert any(PROVENANCE_FIELD in m for m in _messages(report, WARN, "hazards"))

    hazards = io.read_vec(scene.path("hazards"))
    hazards[PROVENANCE_FIELD] = "real"
    io.write_vec(hazards, scene.path("hazards"))
    report = check_config(scene)
    assert not any(PROVENANCE_FIELD in m for m in _messages(report, WARN, "hazards"))
    assert any("real" in m for m in _messages(report, INFO, "hazards"))


def test_an_all_nodata_raster_is_a_warning(scene):
    _, transform, crs = io.read_raster(scene.path("elevation"))
    io.write_raster(scene.path("elevation"), np.full((40, 40), -9999.0), transform, crs, nodata=-9999.0)
    report = check_config(scene)
    assert report.ok
    assert any("nodata" in m for m in _messages(report, WARN, "elevation"))


def test_hazards_with_no_area_are_an_error(scene):
    points = io.read_vec(scene.path("hazards"))
    io.write_vec(points.set_geometry([Point(p.centroid) for p in points.geometry]), scene.path("hazards"))
    report = check_config(scene)
    assert not report.ok
    assert any("positive area" in m for m in _messages(report, ERROR, "hazards"))


def test_the_report_states_the_scale_the_run_will_have(scene):
    report = check_config(scene)
    text = " ".join(_messages(report, INFO))
    expected = scene.synthetic.n_hazards * scene.sampling.positives_per_polygon
    assert f"~{expected} positive(s)" in text
    assert "block(s)" in text and "metric) CRS resolves to" in text
    assert str(scene.features.feature_set) in text


def test_the_verdict_matches_what_a_run_actually_does(scene):
    """No false negatives: nothing the check passes may then fail on the same config."""
    from landrelease.pipeline import Pipeline

    report = check_config(scene)
    assert report.ok
    Pipeline(scene).run_all()  # must not raise


def test_cli_exit_code_and_json_report(scene, tmp_path, capsys):
    from landrelease.cli import main

    config = tmp_path / "configs" / "run.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({"root": str(scene.root), **scene.raw}))

    out = tmp_path / "report.json"
    assert main(["check", "--config", str(config), "--json", str(out)]) == 0
    assert "ready to run" in capsys.readouterr().out
    payload = json.loads(out.read_text())
    assert payload["ok"] is True
    assert payload["counts"]["error"] == 0
    assert {"level", "scope", "message"} <= set(payload["findings"][0])

    scene.path("boundary").unlink()
    assert main(["check", "--config", str(config)]) == 1
    assert "NOT ready" in capsys.readouterr().out

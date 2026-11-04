# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the buffer(0) damage audit.

Validated against fixtures whose ground truth is known exactly: a symmetric bowtie, where
buffer(0) keeps precisely half the area and make_valid keeps all of it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from shapely.geometry import Polygon, mapping
from shapely.validation import make_valid

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "audit_buffer0_damage.py"

#: Two lobes of 2500 m^2 meeting at (50, 50).
BOWTIE = Polygon([(0, 0), (100, 100), (100, 0), (0, 100)])


@pytest.fixture(scope="module")
def audit():
    if not SCRIPT.exists():  # pragma: no cover
        pytest.skip(f"missing: {SCRIPT}")
    spec = importlib.util.spec_from_file_location("audit_buffer0_damage", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["audit_buffer0_damage"] = module
    spec.loader.exec_module(module)
    return module


def _write(path, geoms, props=None):
    features = [{"type": "Feature", "properties": dict(props or {}), "geometry": mapping(g)} for g in geoms]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def test_bowtie_ground_truth_is_what_we_think_it_is():
    """Anchor the fixture: buffer(0) keeps exactly half."""
    assert BOWTIE.buffer(0).area == pytest.approx(2500.0)
    assert make_valid(BOWTIE).area == pytest.approx(5000.0)


def test_area_shortfall_screen_catches_a_dropped_lobe(audit, tmp_path):
    path = _write(tmp_path / "old.geojson", [BOWTIE.buffer(0)], {"areaReported": 5000.0})
    result = audit.audit_file(path)
    ratios = [r["area_shortfall_ratio"] for r in result["rows"]]
    assert ratios == [pytest.approx(0.5)], "geometry is half the reported area"


def test_make_valid_output_shows_no_shortfall(audit, tmp_path):
    path = _write(tmp_path / "new.geojson", [make_valid(BOWTIE)], {"areaReported": 5000.0})
    result = audit.audit_file(path)
    assert result["rows"][0]["area_shortfall_ratio"] == pytest.approx(1.0)
    assert result["multipolygons"] == 1


def test_repair_stamps_require_a_non_null_value(audit, tmp_path):
    """The parser emits these keys as null on every record; presence alone means nothing."""
    null_stamped = _write(
        tmp_path / "null.geojson", [BOWTIE.buffer(0)], {"areaBeforeRepair": None, "areaAfterRepair": None}
    )
    assert audit.audit_file(null_stamped)["repair_stamped"] == 0

    real_stamped = _write(
        tmp_path / "real.geojson",
        [make_valid(BOWTIE)],
        {"areaBeforeRepair": 2500.0, "areaAfterRepair": 5000.0, "geometryRepair": "make_valid"},
    )
    assert audit.audit_file(real_stamped)["repair_stamped"] == 1


def test_degrees_are_detected_so_areas_are_not_misread(audit, tmp_path):
    tiny = Polygon([(43.0, 35.0), (43.001, 35.0), (43.001, 35.001), (43.0, 35.001)])
    path = _write(tmp_path / "deg.geojson", [tiny])
    assert audit.audit_file(path)["coordinates_look_like_degrees"] is True

    path_m = _write(tmp_path / "m.geojson", [BOWTIE.buffer(0)])
    assert audit.audit_file(path_m)["coordinates_look_like_degrees"] is False


def test_pinch_points_detect_a_ring_folded_onto_itself(audit):
    folded = Polygon([(0, 0), (10, 0), (10, 10), (5, 5), (0, 10), (5, 5)])
    assert audit.pinch_points(folded) > 0
    assert audit.pinch_points(Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])) == 0


def test_high_precision_vertices_flag_computed_intersections(audit):
    clean = Polygon([(0.1, 0.2), (1.0, 0.2), (1.0, 1.0), (0.1, 1.0)])
    assert audit.high_precision_vertices(clean) == 0
    computed = Polygon([(0.123456789012, 0.2), (1.0, 0.2), (1.0, 1.0)])
    assert audit.high_precision_vertices(computed) > 0


def test_missing_geometry_does_not_crash(audit, tmp_path):
    path = tmp_path / "null_geom.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "properties": {"hazardId": "X"}, "geometry": None}],
            }
        )
    )
    result = audit.audit_file(path)
    assert result["n_features"] == 1
    assert result["rows"][0]["area_geom"] is None


def test_cli_runs_and_reports(audit, tmp_path, capsys):
    path = _write(tmp_path / "f.geojson", [BOWTIE.buffer(0)], {"areaReported": 5000.0})
    assert audit.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "LIMIT" in out, "the report must always state what it cannot detect"
    assert "cannot be recovered" in out


def test_cli_reports_missing_file(audit, tmp_path, capsys):
    assert audit.main([str(tmp_path / "nope.geojson")]) == 1


def test_cli_prints_a_feature_id_with_control_characters_escaped(audit, tmp_path, capsys):
    """The id is a layer attribute; it must not start a forged line or drive the terminal (L-16)."""
    newline, esc = chr(0x0A), chr(0x1B)
    stamped = {"areaBeforeRepair": 2500.0, "areaAfterRepair": 5000.0, "geometryRepair": "make_valid"}
    path = _write(tmp_path / "f.geojson", [make_valid(BOWTIE)], {**stamped, "hazardId": "HZ" + newline + esc + "[2J"})
    assert audit.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert esc not in out and newline + esc not in out
    assert "HZ\\n\\x1b[2J" in out

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the parser's geometry validity and corridor detection.

The parser lives outside the package (`parser/`), so it is imported by path. Only the two
pure geometry helpers are exercised here — the readers need real documents.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from shapely.geometry import shape

REPO = Path(__file__).resolve().parents[1]
PARSER = REPO / "parser" / "parse_completion_reports.py"


@pytest.fixture(scope="module")
def parser():
    if not PARSER.exists():  # pragma: no cover
        pytest.skip(f"parser missing: {PARSER}")
    sys.path.insert(0, str(PARSER.parent))
    spec = importlib.util.spec_from_file_location("parse_completion_reports", PARSER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["parse_completion_reports"] = module
    spec.loader.exec_module(module)
    return module


def _rec(parser):
    return parser.Record(stem="test")


#: A bowtie: the classic self-intersecting ring.
BOWTIE_UTM = [(0.0, 0.0), (100.0, 100.0), (100.0, 0.0), (0.0, 100.0)]
SQUARE_UTM = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]


def _ll(ring):
    """A lon/lat stand-in with the same topology (scaled into degrees near 43° E, 35° N)."""
    return [[43.0 + x / 100000.0, 35.0 + y / 100000.0] for x, y in ring]


# --------------------------------------------------------------------------- validity


def test_valid_ring_is_untouched(parser):
    rec = _rec(parser)
    geom, before, after = parser._repair_ring(_ll(SQUARE_UTM), SQUARE_UTM, rec)
    assert rec.flags == []
    assert before is None and after is None
    assert geom["type"] == "Polygon"
    assert shape(geom).is_valid


def test_self_intersecting_ring_is_flagged_and_repaired(parser):
    rec = _rec(parser)
    geom, before, after = parser._repair_ring(_ll(BOWTIE_UTM), BOWTIE_UTM, rec)
    assert "self_intersecting" in rec.flags
    assert shape(geom).is_valid, "the emitted geometry must be valid after repair"
    assert before is not None and after is not None


def test_repair_uses_make_valid_not_buffer_zero(parser):
    """`buffer(0)` keeps one lobe of a bowtie; `make_valid` keeps both.

    This is the whole point of the choice: on the real corpus buffer(0) silently discarded
    a large part of some records' area.
    """
    from shapely.geometry import Polygon

    rec = _rec(parser)
    _, _before, after = parser._repair_ring(_ll(BOWTIE_UTM), BOWTIE_UTM, rec)
    buffer_zero_area = Polygon(BOWTIE_UTM).buffer(0).area
    assert after > buffer_zero_area, (
        f"repair kept {after:.0f} m2; buffer(0) would have kept only {buffer_zero_area:.0f} m2"
    )
    # Both lobes of the bowtie survive. They meet at (50, 50), so each is a triangle of
    # base 100 and height 50 -> 2500 m2 apiece, 5000 m2 together. buffer(0) keeps whichever
    # lobe the ring orientation puts "inside" and discards the other: exactly half.
    assert after == pytest.approx(5000.0, rel=1e-6)
    assert buffer_zero_area == pytest.approx(2500.0, rel=1e-6)


def test_areas_are_reported_in_metres_not_degrees(parser):
    rec = _rec(parser)
    _, before, after = parser._repair_ring(_ll(BOWTIE_UTM), BOWTIE_UTM, rec)
    # a 100 m bowtie: areas are of order 1e4 m2, not 1e-9 square degrees
    assert 1e3 < after < 1e5
    assert before >= 0


def test_self_intersecting_is_a_soft_flag_not_a_quarantine_gate(parser):
    """Recoverable geometry must not be dropped — that would discard usable hazard areas."""
    hard = (
        "degenerate_ring",
        "insufficient_vertices",
        "outside_region_bbox",
        "docx_coordinates_all_identical",
        "area_mismatch",
        "reader_error",
    )
    source = PARSER.read_text()
    hard_line = source[source.index("    HARD = (") : source.index("    is_hard =")]
    assert "self_intersecting" not in hard_line
    assert "likely_corridor" not in hard_line
    for name in hard:
        assert name in hard_line, f"{name} unexpectedly left the HARD list"


def test_degenerate_ring_is_skipped_by_the_repair(parser):
    """A two-point ring cannot be a polygon; the repair must not try, and must not crash."""
    rec = _rec(parser)
    ring_utm = [(0.0, 0.0), (10.0, 10.0)]
    _geom, before, after = parser._repair_ring(_ll(ring_utm), ring_utm, rec)
    assert before is None and after is None
    assert "self_intersecting" not in rec.flags


# --------------------------------------------------------------------------- corridor


def test_closing_leg_ratio_of_a_square_is_one(parser):
    assert parser._closing_leg_ratio(SQUARE_UTM) == pytest.approx(1.0)


def test_closing_leg_ratio_detects_an_open_traverse(parser):
    """A traverse that walks away and stops: the closing leg dwarfs the others."""
    ring = [(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (300.0, 0.0), (10000.0, 0.0)]
    ratio = parser._closing_leg_ratio(ring)
    assert ratio == pytest.approx(10000.0 / 100.0, rel=0.3)
    assert ratio >= parser.CORRIDOR_CLOSING_RATIO


def test_closing_leg_ratio_needs_enough_legs_to_have_a_median(parser):
    assert parser._closing_leg_ratio([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]) is None
    assert parser._closing_leg_ratio([(0.0, 0.0), (1.0, 0.0)]) is None


def test_closing_leg_ratio_handles_a_degenerate_median(parser):
    """All-coincident vertices give a zero median; the ratio is undefined, not a crash."""
    assert parser._closing_leg_ratio([(0.0, 0.0)] * 5) is None


def test_corridor_threshold_is_documented_and_in_the_stable_band(parser):
    """Any threshold across the empirical gap flags the same few records on this corpus."""
    assert 8.0 <= parser.CORRIDOR_CLOSING_RATIO <= 24.0


# --------------------------------------------------------------------------- label routing


@pytest.mark.parametrize("raw", ["BM", "SP", "SM", "TP1", "TP12", "T5", "tp 3"])
def test_recognised_vertices_route_to_the_ring(parser, raw):
    kind, canonical = parser.classify_label(raw)
    assert kind == "point"
    assert canonical in ("BM", "SP") or canonical.startswith("TP")


@pytest.mark.parametrize(
    "raw",
    ["TPA1", "TP1A", "TPB3", "TP7A", "SP1", "SP2", "EP2", "End P1", "End Point 1", "END P2"],
)
def test_point_shaped_but_unplaceable_labels_become_neither(parser, raw):
    """The third outcome: excluded from the ring AND from findings.

    Turning a boundary vertex into a contamination record is worse than losing it — a lost
    vertex makes the polygon obviously wrong, a fabricated finding is indistinguishable from
    a real one.
    """
    kind, carried = parser.classify_label(raw)
    assert kind == "unclassified"
    assert carried == raw.strip(), "the raw string must be carried through unchanged"


@pytest.mark.parametrize("raw", ["MPC", "PJ", "P.P", "UXO", "Mortar 120mm", "PRESURE PLATE", "عبوه ناسيفه"])
def test_genuine_finding_types_still_reach_findings(parser, raw):
    """The guard must not swallow real contamination records."""
    assert parser.classify_label(raw)[0] == "finding"


def test_widening_the_point_regex_is_not_how_this_is_solved(parser):
    """TPA1 must not silently become TP1 — that would place a foreign vertex in the ring."""
    assert parser.normalize_point_label("TPA1") != "TP1"
    assert parser.classify_label("TPA1")[0] != "point"


def test_unclassified_labels_are_flagged_and_carried(parser):
    """A dropped label that leaves no trace is how the defect stayed invisible."""
    rec = parser.Record(stem="t")
    assert rec.unclassified == []
    kind, carried = parser.classify_label("TPA1")
    assert kind == "unclassified"
    # the reader appends {label, mgrs, source}; the shape is what the report reads
    rec.unclassified.append({"label": carried, "mgrs": "38SLE1234567890", "source": "pdf"})
    rec.flags.append(f"unclassified_label:{carried}")
    assert rec.flags == ["unclassified_label:TPA1"]
    assert rec.unclassified[0]["label"] == "TPA1"


def test_empty_and_none_labels_do_not_crash(parser):
    for raw in (None, "", "   "):
        kind, _ = parser.classify_label(raw)
        assert kind in ("point", "finding", "unclassified")

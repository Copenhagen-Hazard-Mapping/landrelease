# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the merged hazards layer, written before the script exists.

Every expected value here is a literal, taken from the requirements of the hazards-preparation phase
(the owner's working notes of 2026-09-14, not shipped): the precedence rule and its contradictory
case from "Decisions — owner, 2026-09-14", the column names from "Output columns — the one place
they are named", the per-layer field names from "Label mapping per layer", and the report's contents
from "Group 1 — scope". Nothing is restated from memory, and no expected value is computed by the
code under test.

**Synthetic polygons only.** They are built as axis-aligned rectangles in EPSG:6933, the CRS the
report measures in, and handed to the script in EPSG:4326 as the real layers are. A rectangle whose
sides follow a meridian and a parallel stays a rectangle in both, so the areas below are exact:
a 2,000 m square is 4 km², whatever the round trip does to the last decimal.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "merge_hazards.py"

#: Where the synthetic rectangles are placed in EPSG:6933, well inside its valid range. The offset
#: keeps one layer's geometry away from another's unless a test means them to overlap.
ORIGIN_X = 3_000_000.0
ORIGIN_Y = 3_500_000.0
FAR = 100_000.0


@pytest.fixture(scope="module")
def mh():
    """The script as a module, loaded by path as `tests/test_fetch_rasters.py` loads its own.

    A missing script is a `ModuleNotFoundError`, not a skip: until `plan.md` 1.2 is written these
    tests are meant to fail, and a skipped test would hide that.
    """
    if not SCRIPT.exists():
        raise ModuleNotFoundError(f"No module named 'merge_hazards': {SCRIPT} does not exist yet")
    spec = importlib.util.spec_from_file_location("merge_hazards", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["merge_hazards"] = module
    spec.loader.exec_module(module)
    return module


def _rect(x_offset: float, y_offset: float, width: float, height: float) -> gpd.GeoSeries:
    """One axis-aligned rectangle, placed relative to the common origin, as an EPSG:6933 geometry."""
    x0 = ORIGIN_X + x_offset
    y0 = ORIGIN_Y + y_offset
    return gpd.GeoSeries([box(x0, y0, x0 + width, y0 + height)], crs="EPSG:6933")


def _layer(rows: list[dict], geometries: list[gpd.GeoSeries]) -> gpd.GeoDataFrame:
    """A synthetic input layer: the given attributes, in EPSG:4326 as the real layers are."""
    geometry = [g.iloc[0] for g in geometries]
    frame = gpd.GeoDataFrame(rows, geometry=geometry, crs="EPSG:6933")
    return frame.to_crs("EPSG:4326")


def _far(index: int, width: float = 1000.0, height: float = 1000.0) -> gpd.GeoSeries:
    """A rectangle far enough from every other layer's that nothing overlaps by accident."""
    return _rect(FAR * (index + 1), FAR * (index + 1), width, height)


# --------------------------------------------------------------------------- the ten input layers
#
# Field names per layer come from "Label mapping per layer" in `requirements.md`; NpaPoly's five
# area fields are `Area_Cancelled`, `Area_Cleared`, `Area_Reduced`, `Area_Remained_CHA` and
# `Area_Remained_SHA`.


def _npa_areas(cancelled=0.0, cleared=0.0, reduced=0.0, remained_cha=0.0, remained_sha=0.0) -> dict:
    return {
        "Area_Cancelled": cancelled,
        "Area_Cleared": cleared,
        "Area_Reduced": reduced,
        "Area_Remained_CHA": remained_cha,
        "Area_Remained_SHA": remained_sha,
    }


@pytest.fixture
def layers() -> dict[str, gpd.GeoDataFrame]:
    """All ten layers, keyed by file name, with one row per case the precedence rule distinguishes.

    The rows are numbered in the comments below; the per-layer expectations live in
    `EXPECTED_LABELS`, so a reader compares the two side by side.
    """
    npa_poly = _layer(
        [
            # 0: cancelled by status, no CHA evidence -> zero / cancellation
            {
                "globalid": "n0",
                "LandStatus": "Cancelled",
                "LandType": "SHA",
                "TypeOfContamination": "Mine",
                **_npa_areas(cancelled=5.0),
            },
            # 1: closed, only the cancelled area non-zero, no CHA evidence -> zero / cancellation
            {
                "globalid": "n1",
                "LandStatus": "Closed",
                "LandType": "Sector",
                "TypeOfContamination": "UXO",
                **_npa_areas(cancelled=7.0),
            },
            # 2: cancelled by status, CHA class -> unknown / contradictory
            {
                "globalid": "n2",
                "LandStatus": "Cancelled",
                "LandType": "CHA",
                "TypeOfContamination": "Mine",
                **_npa_areas(cancelled=5.0),
            },
            # 3: cancelled by status, remaining CHA area -> unknown / contradictory
            {
                "globalid": "n3",
                "LandStatus": "Cancelled",
                "LandType": "SHA",
                "TypeOfContamination": None,
                **_npa_areas(cancelled=5.0, remained_cha=2.0),
            },
            # 4: not cancelled, CHA class, a status that says the work finished -> positive / cha_class
            {
                "globalid": "n4",
                "LandStatus": "Rejected",
                "LandType": "CHA",
                "TypeOfContamination": "Mine",
                **_npa_areas(),
            },
            # 5: not cancelled, no CHA class, remaining CHA area -> positive / remaining_cha
            {
                "globalid": "n5",
                "LandStatus": "Open",
                "LandType": "SHA",
                "TypeOfContamination": "UXO",
                **_npa_areas(remained_cha=4.0),
            },
            # 6: both CHA class and remaining CHA area -> positive / cha_class, the earlier evidence
            {
                "globalid": "n6",
                "LandStatus": "Closed",
                "LandType": "CHA",
                "TypeOfContamination": "Mine",
                **_npa_areas(cleared=3.0, remained_cha=1.0),
            },
            # 7: closed with a cleared area and no CHA evidence -> unknown / none
            {
                "globalid": "n7",
                "LandStatus": "Closed",
                "LandType": "SHA",
                "TypeOfContamination": None,
                **_npa_areas(cleared=9.0),
            },
        ],
        # rows 0-5 and 7 sit far away; 6 and the overlap pair below share ground deliberately
        [
            _far(0),
            _far(1),
            _far(2),
            _far(3),
            _far(4),
            _far(5),
            _rect(0.0, 0.0, 2000.0, 2000.0),
            _rect(1000.0, 0.0, 2000.0, 2000.0),
        ],
    )
    unmas_2018 = _layer(
        [
            # 0: a device count above zero, whatever the status -> positive / finds
            {"GlobalID": "u0", "StatusChan": "Land Cleared", "TypeOfHaza": "Mine", "TotalDevic": 3.0},
            # 1: the layer's cleared status with a count of 0 -> zero / cleared_no_finds
            {"GlobalID": "u1", "StatusChan": "Land Cleared", "TypeOfHaza": "Mine", "TotalDevic": 0.0},
            # 2: a count of 0 under a status that is not a completed clearance -> unknown / none
            {"GlobalID": "u2", "StatusChan": "New Land Information", "TypeOfHaza": "Mine", "TotalDevic": 0.0},
        ],
        [_rect(1500.0, 0.0, 2000.0, 2000.0), _far(6), _far(23)],
    )
    unmas_2019to2022 = _layer(
        [
            # 0: a device count above zero, class SHA -> positive / finds
            {"hazard_gui": "v0", "hazard_sta": "Open", "hazard_dan": "Mine", "Type": "SHA", "total_devi": 5},
            # 1: no devices, CHA class -> positive / cha_class
            {"hazard_gui": "v1", "hazard_sta": "Closed", "hazard_dan": "UXO", "Type": "CHA", "total_devi": 0},
            # 2: no devices, SHA class -> unknown / none
            {"hazard_gui": "v2", "hazard_sta": "Closed", "hazard_dan": "UXO", "Type": "SHA", "total_devi": 0},
        ],
        [_far(7), _far(8), _far(9)],
    )
    return {
        "DATASET.geojson": _layer(
            [
                # 0: CHA class -> positive / cha_class
                {"kmzId": "k0", "suspectedHazard": "Mine", "polygonType": "CHA"},
                # 1: every mapped field null -> unknown / none
                {"kmzId": "k1", "suspectedHazard": None, "polygonType": None},
            ],
            [_far(10), _far(11)],
        ),
        "DATASET_clean.geojson": _layer(
            [
                # 0: CHA class under a cleared status -> positive / cha_class
                {"polyId": "p0", "status": "Cleared", "suspectedHazard": "UXO", "polygonType": "CHA"},
                # 1: SHA class -> unknown / none
                {"polyId": "p1", "status": "Open", "suspectedHazard": None, "polygonType": "SHA"},
            ],
            [_far(12), _far(13)],
        ),
        "DATASET.geojson": _layer(
            [
                # 0 and 1: CHA class; the two share a geoKey, as two real rows do
                {"geoKey": "K-1", "formName": "Completion Report", "hazardAreaType": "CHA"},
                {"geoKey": "K-1", "formName": "Completion Report", "hazardAreaType": "CHA"},
                {"geoKey": "K-2", "formName": "Completion Report", "hazardAreaType": "CHA"},
            ],
            [_far(14), _far(15), _far(16)],
        ),
        "DATASET.geojson": _layer(
            # its one polygon laps 500 m over NpaPoly's western square: two layers of one
            # organisation counting the same 0.5 km2 of ground, which the organisation table
            # cannot show. It reaches no other organisation's polygon, so that table is unmoved.
            [{"globalid": "d0", "PolyStatus": "open", "Polyhaza_1": "Mine", "Polyhazard": "CHA"}],
            [_rect(-500.0, 0.0, 1000.0, 1000.0)],
        ),
        "DATASET.geojson": npa_poly,
        "DATASET.geojson": _layer(
            # no status, class, count or area field at all -> unknown / none
            [{"globalid": "c0"}],
            [_far(18)],
        ),
        "DATASET.geojson": _layer(
            [
                {"globalid": "s0", "PolyStatus": "closedbyNPA", "Polyhaza_1": "Mine", "Polyhazard": "CHA"},
                {"globalid": "s1", "PolyStatus": "closedbyNPA", "Polyhaza_1": None, "Polyhazard": "SHA"},
            ],
            [_far(19), _far(20)],
        ),
        "DATASET.geojson": unmas_2018,
        "DATASET.geojson": _layer(
            # the layer has a status field and nothing else -> unknown / none
            [{"OBJECTID": 1, "WorkStatus": "Cleared"}, {"OBJECTID": 2, "WorkStatus": "Worked On"}],
            [_far(21), _far(22)],
        ),
        "DATASET.geojson": unmas_2019to2022,
    }


#: `(label_state, label_evidence)` per layer, row by row, as the precedence rule in
#: `requirements.md` ("Decisions — owner, 2026-09-14") gives them for the rows above.
EXPECTED_LABELS = {
    "DATASET.geojson": [("positive", "cha_class"), ("unknown", "none")],
    "DATASET_clean.geojson": [("positive", "cha_class"), ("unknown", "none")],
    "DATASET.geojson": [("positive", "cha_class")] * 3,
    "DATASET.geojson": [("positive", "cha_class")],
    "DATASET.geojson": [
        ("zero", "cancellation"),
        ("zero", "cancellation"),
        ("unknown", "contradictory"),
        ("unknown", "contradictory"),
        ("positive", "cha_class"),
        ("positive", "remaining_cha"),
        ("positive", "cha_class"),
        ("unknown", "none"),
    ],
    "DATASET.geojson": [("unknown", "none")],
    "DATASET.geojson": [("positive", "cha_class"), ("unknown", "none")],
    "DATASET.geojson": [("positive", "finds"), ("zero", "cleared_no_finds"), ("unknown", "none")],
    "DATASET.geojson": [("unknown", "none"), ("unknown", "none")],
    "DATASET.geojson": [
        ("positive", "finds"),
        ("positive", "cha_class"),
        ("unknown", "none"),
    ],
}

#: 27 input polygons: the row counts of the ten layers above, 2+2+3+1+8+1+2+3+2+3.
TOTAL_ROWS = 27


def _is_null(value) -> bool:
    """True for a null however the frame holds it: `None` in an object column, `NaN` in a float one."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # a dict or list is a value, not a null
        return False


def _labels(merged, layer: str) -> list[tuple[str, str]]:
    rows = merged[merged["source_layer"] == layer].sort_values("source_id")
    return list(zip(rows["label_state"], rows["label_evidence"]))


# --------------------------------------------------------------------------- the precedence rule


def test_a_device_count_above_zero_is_positive_by_finds(mh, layers):
    """Step 1 of the rule: "a device count > 0 is `positive` (`finds`)", whatever the status says."""
    merged = mh.merge_layers(layers)

    assert _labels(merged, "DATASET.geojson")[0] == ("positive", "finds")
    assert _labels(merged, "DATASET.geojson")[0] == ("positive", "finds")


def test_a_zero_device_count_is_not_evidence_on_its_own(mh, layers):
    """ "A count of 0 is therefore never evidence on its own" - neither layer can express a null.

    Only the layer's cleared status turns a 0 into evidence; under any other status it stays none.
    """
    merged = mh.merge_layers(layers)

    assert _labels(merged, "DATASET.geojson")[2] == ("unknown", "none")
    assert _labels(merged, "DATASET.geojson")[2] == ("unknown", "none")


def test_a_cancelled_record_without_cha_evidence_is_zero_by_cancellation(mh, layers):
    """Step 2: a `Cancelled` status, or a closed record whose only non-zero area is `Area_Cancelled`."""
    npa = _labels(merged := mh.merge_layers(layers), "DATASET.geojson")

    assert npa[0] == ("zero", "cancellation")
    assert npa[1] == ("zero", "cancellation")
    zero_evidence = sorted(merged.loc[merged["label_state"] == "zero", "label_evidence"])
    assert zero_evidence == ["cancellation", "cancellation", "cleared_no_finds"]


def test_a_cancelled_record_carrying_cha_evidence_is_unknown_by_contradictory(mh, layers):
    """Step 2, the conflict case: cancellation and CHA evidence cannot both hold, so neither wins.

    `requirements.md`: "**A contradictory record receives `label_state` = `unknown`, with
    `label_evidence` = `contradictory`.**" Row 2 carries the CHA class, row 3 the remaining CHA area.
    """
    npa = _labels(mh.merge_layers(layers), "DATASET.geojson")

    assert npa[2] == ("unknown", "contradictory")
    assert npa[3] == ("unknown", "contradictory")


def test_a_cha_class_is_positive_whatever_the_status(mh, layers):
    """Step 3: "a CHA class ... is `positive` whatever the status", `Rejected` and `Closed` included."""
    merged = mh.merge_layers(layers)

    assert _labels(merged, "DATASET.geojson")[4] == ("positive", "cha_class")
    assert _labels(merged, "DATASET_clean.geojson")[0] == ("positive", "cha_class")
    assert _labels(merged, "DATASET.geojson")[1] == ("positive", "cha_class")


def test_a_remaining_cha_area_is_positive_by_remaining_cha(mh, layers):
    """Step 3, the other half: `Area_Remained_CHA` > 0 without a CHA class."""
    assert _labels(mh.merge_layers(layers), "DATASET.geojson")[5] == ("positive", "remaining_cha")


def test_a_cha_class_beats_a_remaining_cha_area_in_the_evidence(mh, layers):
    """ "Where a record carries both a CHA class and remaining CHA, `label_evidence` is `cha_class`"."""
    assert _labels(mh.merge_layers(layers), "DATASET.geojson")[6] == ("positive", "cha_class")


def test_everything_else_is_unknown_with_no_evidence(mh, layers):
    """Step 4: "else `unknown` (`none`)" - including a layer with no status, class, count or area."""
    merged = mh.merge_layers(layers)

    assert _labels(merged, "DATASET.geojson")[7] == ("unknown", "none")
    assert _labels(merged, "DATASET.geojson")[0] == ("unknown", "none")
    assert _labels(merged, "DATASET.geojson") == [("unknown", "none"), ("unknown", "none")]


def test_every_row_of_every_layer_gets_the_expected_label(mh, layers):
    """The whole table at once, so a change to one step cannot pass by shifting another."""
    merged = mh.merge_layers(layers)

    assert {layer: _labels(merged, layer) for layer in layers} == EXPECTED_LABELS


# --------------------------------------------------------------------------- cleared without finds
#
# `requirements.md` section 1, part 1 of the CHM decision of 2026-09-22: a completed clearance with
# the findings recorded as none is `zero`. The cleared status is a per-layer vocabulary, and only a
# stored 0 counts - a blank is not a zero.

LAND_CLEARED = ("Land Cleared",)


def test_a_cleared_status_with_a_count_of_zero_is_zero_by_cleared_no_finds(mh):
    assert mh.label_for("Land Cleared", None, 0.0, None, cleared_statuses=LAND_CLEARED) == (
        "zero",
        "cleared_no_finds",
    )


def test_a_cleared_status_with_finds_stays_positive_by_finds(mh):
    assert mh.label_for("Land Cleared", None, 4.0, None, cleared_statuses=LAND_CLEARED) == ("positive", "finds")


def test_a_cleared_status_without_a_count_is_unknown_because_a_blank_is_not_a_zero(mh):
    assert mh.label_for("Land Cleared", None, None, None, cleared_statuses=LAND_CLEARED) == ("unknown", "none")


def test_a_count_of_zero_under_a_status_that_is_not_cleared_is_unknown(mh):
    for status in ("New Land Information", "Ongoing clearance"):
        assert mh.label_for(status, None, 0.0, None, cleared_statuses=LAND_CLEARED) == ("unknown", "none")


def test_a_cleared_status_outside_the_layers_vocabulary_is_unknown(mh):
    """`DATASET` and `UnmasPoly2019` spell it `Cleared`; neither layer declares it."""
    assert mh.label_for("Cleared", None, 0.0, None) == ("unknown", "none")
    assert mh.label_for("Cleared", None, 0.0, None, cleared_statuses=LAND_CLEARED) == ("unknown", "none")


def test_a_cleared_record_carrying_cha_evidence_is_unknown_by_contradictory(mh):
    """D1c, 2026-09-23: absence and confirmed presence cannot both hold, as for a cancelled record."""
    areas = {"Area_Cancelled": 0.0, "Area_Remained_CHA": 2.0}

    assert mh.label_for("Land Cleared", "CHA", 0.0, None, cleared_statuses=LAND_CLEARED) == (
        "unknown",
        "contradictory",
    )
    assert mh.label_for("Land Cleared", None, 0.0, areas, cleared_statuses=LAND_CLEARED) == (
        "unknown",
        "contradictory",
    )


def test_exactly_one_layer_declares_a_cleared_status(mh):
    """A guard: a future layer cannot acquire the rule without this test changing."""
    declared = {name: spec.cleared_statuses for name, spec in mh.LAYERS.items() if spec.cleared_statuses}

    assert len(mh.LAYERS) == 10
    assert declared == {"DATASET.geojson": ("Land Cleared",)}


# --------------------------------------------------------------------------- the output columns


def test_the_output_columns_are_the_constant_in_the_script(mh, layers):
    """ "The script holds them in one constant" - the merged frame carries exactly those, in order."""
    assert list(mh.OUTPUT_COLUMNS) == [
        "source_org",
        "source_layer",
        "source_id",
        "geoKey",
        "source_status",
        "source_status_field",
        "source_type",
        "source_type_field",
        "source_class",
        "source_class_field",
        "source_count",
        "source_count_field",
        "source_areas",
        "label_state",
        "label_evidence",
        "dataProvenance",
        "geometry",
    ]
    assert list(mh.merge_layers(layers).columns) == list(mh.OUTPUT_COLUMNS)


def test_the_source_fields_are_carried_verbatim_with_their_field_names(mh, layers):
    """One row per organisation: the deciding values and the names of the fields they came from."""
    merged = mh.merge_layers(layers)
    npa = merged[merged["source_layer"] == "DATASET.geojson"].sort_values("source_id").iloc[4]
    unmas = merged[merged["source_layer"] == "DATASET.geojson"].sort_values("source_id").iloc[0]

    assert (npa["source_org"], npa["source_status"], npa["source_status_field"]) == ("NPA", "Rejected", "LandStatus")
    assert (npa["source_class"], npa["source_class_field"]) == ("CHA", "LandType")
    assert (npa["source_type"], npa["source_type_field"]) == ("Mine", "TypeOfContamination")
    assert npa["source_areas"] == {
        "Area_Cancelled": 0.0,
        "Area_Cleared": 0.0,
        "Area_Reduced": 0.0,
        "Area_Remained_CHA": 0.0,
        "Area_Remained_SHA": 0.0,
    }
    assert (unmas["source_org"], unmas["source_count"], unmas["source_count_field"]) == ("UNMAS", 3.0, "TotalDevic")


def test_a_field_the_layer_does_not_have_is_null_not_a_borrowed_name(mh, layers):
    """ "null where the layer has no such field; no NPA field name appears as a column for another layer"."""
    merged = mh.merge_layers(layers)
    ikmaa = merged[merged["source_layer"] == "DATASET.geojson"].sort_values("source_id").iloc[0]
    completed = merged[merged["source_layer"] == "DATASET.geojson"].iloc[0]

    assert _is_null(ikmaa["source_type"]) and _is_null(ikmaa["source_type_field"])
    assert _is_null(ikmaa["source_count"]) and _is_null(ikmaa["source_count_field"])
    assert _is_null(ikmaa["source_areas"])
    assert ikmaa["geoKey"] == "K-1"
    for column in (
        "source_status",
        "source_status_field",
        "source_type",
        "source_type_field",
        "source_class",
        "source_class_field",
        "source_count",
        "source_count_field",
        "source_areas",
        "geoKey",
    ):
        assert _is_null(completed[column]), f"{column} should be null for a layer without that field"


def test_a_null_value_in_a_field_the_layer_has_stays_null(mh, layers):
    """A field that exists but is empty on this row keeps its field name and a null value."""
    merged = mh.merge_layers(layers)
    kmz = merged[merged["source_layer"] == "DATASET.geojson"].sort_values("source_id").iloc[1]

    assert _is_null(kmz["source_class"])
    assert kmz["source_class_field"] == "polygonType"
    assert _is_null(kmz["source_type"])
    assert kmz["source_type_field"] == "suspectedHazard"
    assert (kmz["label_state"], kmz["label_evidence"]) == ("unknown", "none")


def test_every_record_declares_real_provenance(mh, layers):
    """`dataProvenance` is `"real"` on every row, which is what `landrelease check` reads."""
    merged = mh.merge_layers(layers)

    assert set(merged["dataProvenance"]) == {"real"}


# --------------------------------------------------------------------------- what the merge keeps


def test_no_input_polygon_is_dropped(mh, layers):
    """ "The merge does not de-duplicate, across layers or within one ... Every input polygon is one
    output record" - including IkmaaPoly's two rows that share a geoKey."""
    merged = mh.merge_layers(layers)

    assert len(merged) == TOTAL_ROWS
    assert merged["source_layer"].value_counts().to_dict() == {name: len(frame) for name, frame in layers.items()}


def test_source_id_is_unique_and_reproducible_across_two_runs(mh, layers):
    """ "`source_id` is `source_layer` plus the row index in that layer", so a second run repeats it."""
    first = mh.merge_layers(layers)
    second = mh.merge_layers(layers)

    assert list(first["source_id"]) == list(second["source_id"])
    assert len(set(first["source_id"])) == TOTAL_ROWS
    for layer, frame in layers.items():
        ids = list(first[first["source_layer"] == layer]["source_id"])
        for index in range(len(frame)):
            assert any(identifier.startswith(layer) and identifier.endswith(str(index)) for identifier in ids)


# --------------------------------------------------------------------------- the overlap report


def test_self_overlap_is_the_area_sum_minus_the_union(mh, layers):
    """ "self-overlap per layer: area sum − area of union, and the polygon count", in EPSG:6933.

    NpaPoly's last two rows are 2,000 m squares sharing a 1,000 m by 2,000 m strip: 8 km² of
    polygon over 6 km² of ground, so 2 km² of self-overlap. The other six rows are 1 km² squares
    that touch nothing, adding 6 km² to both sums.
    """
    report = mh.overlap_report(mh.merge_layers(layers))
    npa = report["self_overlap"]["DATASET.geojson"]

    assert npa["polygons"] == 8
    assert npa["area_sum_km2"] == pytest.approx(14.0, rel=1e-6)
    assert npa["union_km2"] == pytest.approx(12.0, rel=1e-6)
    assert npa["overlap_km2"] == pytest.approx(2.0, rel=1e-6)

    ikmaa = report["self_overlap"]["DATASET.geojson"]
    assert ikmaa["polygons"] == 3
    assert ikmaa["overlap_km2"] == pytest.approx(0.0, abs=1e-9)


def test_pairwise_overlap_between_two_organisations_and_between_two_layers(mh, layers):
    """ "pairwise overlap between organisations (6 pairs)" and, since 2026-09-16, between layers.

    UNMAS's first 2018 square covers 1,500 m to 3,500 m; NPA's union covers 0 m to 3,000 m. They
    share 1,500 m by 2,000 m, which is 3 km², and the strip touches both NPA squares.

    The layer table catches what the organisation table cannot: `NpaDhiQuarPoly`'s polygon laps
    500 m by 1,000 m over `NpaPoly`'s western square - 0.5 km² of the same ground, both NPA. Only
    pairs that overlap are listed, so two layers placed apart are absent.
    """
    report = mh.overlap_report(mh.merge_layers(layers))
    pair = report["pairwise"][("NPA", "UNMAS")]

    assert pair["intersection_km2"] == pytest.approx(3.0, rel=1e-6)
    assert pair["polygons_a"] == 2
    assert pair["polygons_b"] == 1
    assert len(report["pairwise"]) == 6

    same_org = report["layer_pairs"][("DATASET.geojson", "DATASET.geojson")]
    assert same_org["intersection_km2"] == pytest.approx(0.5, rel=1e-6)
    assert same_org["polygons_a"] == 1
    assert same_org["polygons_b"] == 1

    across_orgs = report["layer_pairs"][("DATASET.geojson", "DATASET.geojson")]
    assert across_orgs["intersection_km2"] == pytest.approx(3.0, rel=1e-6)
    assert all(figures["intersection_km2"] > 0 for figures in report["layer_pairs"].values())
    assert ("DATASET.geojson", "DATASET_clean.geojson") not in report["layer_pairs"]


def test_the_report_counts_label_state_and_evidence_per_layer(mh, layers):
    """ "`label_state` and `label_evidence` counts per layer, contradictory records included"."""
    report = mh.overlap_report(mh.merge_layers(layers))

    assert report["label_state"]["DATASET.geojson"] == {"positive": 3, "zero": 2, "unknown": 3}
    assert report["label_evidence"]["DATASET.geojson"] == {
        "cancellation": 2,
        "contradictory": 2,
        "cha_class": 2,
        "remaining_cha": 1,
        "none": 1,
    }
    assert report["label_evidence"]["DATASET.geojson"] == {"finds": 1, "cleared_no_finds": 1, "none": 1}


def test_the_report_counts_the_repeated_geokeys(mh, layers):
    """ "the repeated `geoKey` rows in `IkmaaPoly`, as a count" - one row here repeats an earlier one."""
    report = mh.overlap_report(mh.merge_layers(layers))

    assert report["repeated_geokeys"] == 1


def test_the_report_carries_no_coordinate_or_identifier(mh, layers):
    """ "The report carries counts and areas only — no coordinate, no record id, no place name"."""
    report = mh.overlap_report(mh.merge_layers(layers))
    text = repr(report)

    for identifier in ("n0", "u0", "K-1", "globalid", "POLYGON"):
        assert identifier not in text

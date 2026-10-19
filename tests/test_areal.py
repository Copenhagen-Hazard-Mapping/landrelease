# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Areal metrics: the figures that need the grid and the polygons rather than the samples.

Every scene here is built by hand at a 100 m step, so each expected number can be worked out
on paper before the code is asked for it.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
import shapely

from landrelease.areal import M2_PER_KM2, areal_metrics, cell_squares, is_hit, require_metric_crs

METRIC = "EPSG:32642"
STEP = 100.0


def _grid(coords, crs=METRIC) -> gpd.GeoDataFrame:
    """A prediction grid shaped like `Pipeline._prediction_grid`: centroids with x/y columns."""
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    frame = gpd.GeoDataFrame(
        {"cell_id": range(len(coords)), "x": xs, "y": ys},
        geometry=gpd.points_from_xy(xs, ys),
        crs=crs,
    )
    return frame


def _hazards(polygons, crs=METRIC, label_states=None) -> gpd.GeoDataFrame:
    """Hazard polygons, optionally carrying the `label_state` column the merged layer writes."""
    data = {} if label_states is None else {"label_state": list(label_states)}
    return gpd.GeoDataFrame(data, geometry=list(polygons), crs=crs)


def _row_of_cells(n, y=0.0):
    """`n` cells in a row, centres at 50, 150, 250 ... so squares tile [0, n*100]."""
    return [(50.0 + i * STEP, y) for i in range(n)]


# --------------------------------------------------------------------------- the CRS guard


def test_a_geographic_crs_raises_rather_than_reporting_square_degrees():
    grid = _grid([(69.1, 34.5)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="degree"):
        areal_metrics(grid, [0.9], _hazards([], crs="EPSG:4326"), step_m=STEP, threshold=0.4)


def test_a_grid_without_a_crs_raises():
    grid = _grid(_row_of_cells(1))
    grid = grid.set_crs(None, allow_override=True)
    with pytest.raises(ValueError, match="no CRS"):
        areal_metrics(grid, [0.9], _hazards([]), step_m=STEP, threshold=0.4)


def test_require_metric_crs_accepts_a_projected_metre_crs():
    require_metric_crs(METRIC)  # does not raise


def test_hazards_in_a_different_crs_are_refused_rather_than_silently_mixed():
    grid = _grid(_row_of_cells(1))
    hazards = _hazards([shapely.box(0, 0, 100, 100)], crs="EPSG:32643")
    with pytest.raises(ValueError, match="reproject"):
        areal_metrics(grid, [0.9], hazards, step_m=STEP, threshold=0.4)


# --------------------------------------------------------------------------- geometry


def test_cell_squares_tile_without_overlap():
    squares = cell_squares(_grid(_row_of_cells(4)), STEP)
    assert shapely.area(shapely.union_all(squares)) == pytest.approx(4 * STEP**2)
    assert all(shapely.area(s) == pytest.approx(STEP**2) for s in squares)


def test_assessed_area_is_the_cell_count_times_the_cell_area():
    grid = _grid(_row_of_cells(5))
    risk = [0.9, 0.1, np.nan, 0.5, np.nan]  # two cells never got a prediction
    out = areal_metrics(grid, risk, _hazards([]), step_m=STEP, threshold=0.4)
    assert out["n_assessed"] == 3
    assert out["assessed_area_km2"] == pytest.approx(3 * STEP**2 / M2_PER_KM2)
    assert out["n_flagged"] == 2


# --------------------------------------------------------------------------- the hit rule


def test_any_positive_intersection_is_a_hit():
    assert is_hit(1e-6).all()
    assert not is_hit(0.0).any()


def test_a_cell_touching_a_polygon_boundary_is_a_false_alarm_not_a_hit():
    """Sharing an edge contaminates nothing, and `intersects` alone would call it a hit."""
    grid = _grid([(50.0, 50.0)])  # square [0, 100] x [0, 100]
    hazards = _hazards([shapely.box(100, 0, 200, 100)])  # shares the edge x = 100 exactly
    out = areal_metrics(grid, [0.9], hazards, step_m=STEP, threshold=0.4)
    assert out["n_flagged"] == 1
    assert out["n_flagged_hit"] == 0
    assert out["far_per_km2"] == pytest.approx(1 / (STEP**2 / M2_PER_KM2))


def test_a_partly_covered_cell_counts_as_a_hit_and_is_reported_as_partial():
    grid = _grid([(50.0, 50.0)])
    hazards = _hazards([shapely.box(0, 0, 25, 100)])  # a quarter of the cell
    out = areal_metrics(grid, [0.9], hazards, step_m=STEP, threshold=0.4)
    assert out["n_flagged_hit"] == 1
    assert out["n_flagged_partial_overlap"] == 1
    assert out["far_per_km2"] == 0.0


def test_a_wholly_covered_cell_is_a_hit_but_not_partial():
    grid = _grid([(50.0, 50.0)])
    hazards = _hazards([shapely.box(-10, -10, 110, 110)])
    out = areal_metrics(grid, [0.9], hazards, step_m=STEP, threshold=0.4)
    assert out["n_flagged_hit"] == 1
    assert out["n_flagged_partial_overlap"] == 0


# --------------------------------------------------------------------------- FAR per km²


def test_far_per_km2_divides_by_the_assessed_area_not_the_flagged_area():
    """The CWA 14747 denominator is the area searched. The two differ here on purpose.

    Ten assessed cells, two of them flagged and neither on a hazard. Over the assessed area
    that is 2 false alarms in 0.1 km²; over the flagged area it would be 2 in 0.02 km², a
    five-fold difference and the wrong number.
    """
    grid = _grid(_row_of_cells(10))
    risk = [0.9, 0.9] + [0.1] * 8
    out = areal_metrics(grid, risk, _hazards([]), step_m=STEP, threshold=0.4)
    assessed_km2 = 10 * STEP**2 / M2_PER_KM2
    flagged_km2 = 2 * STEP**2 / M2_PER_KM2
    assert out["far_per_km2"] == pytest.approx(2 / assessed_km2)
    assert out["far_per_km2"] != pytest.approx(2 / flagged_km2)


def test_unassessed_cells_are_outside_the_denominator():
    grid = _grid(_row_of_cells(10))
    risk = [0.9] + [np.nan] * 5 + [0.1] * 4
    out = areal_metrics(grid, risk, _hazards([]), step_m=STEP, threshold=0.4)
    assert out["n_assessed"] == 5
    assert out["far_per_km2"] == pytest.approx(1 / (5 * STEP**2 / M2_PER_KM2))


# --------------------------------------------------------------------------- IoU


def test_iou_is_computed_against_the_hazard_union_clipped_to_the_assessed_area():
    """A hazard outside the grid cannot be flagged; counting it would deflate the IoU.

    Two cells, the first entirely hazardous and flagged. A second hazard polygon sits far
    outside the grid: it belongs in `hazard_area_km2` and must not touch the IoU.
    """
    grid = _grid(_row_of_cells(2))
    hazards = _hazards([shapely.box(0, -50, 100, 50), shapely.box(10_000, 10_000, 10_500, 10_500)])
    out = areal_metrics(grid, [0.9, 0.1], hazards, step_m=STEP, threshold=0.4)

    # The first polygon covers the whole of cell 0 (which spans y in [-50, 50]).
    assert out["hazard_area_clipped_km2"] == pytest.approx(STEP**2 / M2_PER_KM2)
    assert out["hazard_area_km2"] > out["hazard_area_clipped_km2"]
    assert out["polygon_overlap_iou"] == pytest.approx(1.0)


def test_iou_of_a_half_covered_flagged_cell():
    grid = _grid([(50.0, 0.0)])  # square [0, 100] x [-50, 50]
    hazards = _hazards([shapely.box(0, -50, 50, 50)])  # exactly half of it
    out = areal_metrics(grid, [0.9], hazards, step_m=STEP, threshold=0.4)
    # intersection 5000 m², union = 10000 + 5000 - 5000 = 10000 m²
    assert out["polygon_overlap_iou"] == pytest.approx(0.5)


def test_overlapping_hazard_records_are_dissolved_before_they_are_counted():
    """Two records of the same ground are one hazard, not two, or the IoU exceeds sense."""
    box = shapely.box(0, -50, 100, 50)
    out = areal_metrics(_grid([(50.0, 0.0)]), [0.9], _hazards([box, box]), step_m=STEP, threshold=0.4)
    assert out["n_hazard_polygons"] == 2
    # Two records, one piece of ground: the dissolved area is one cell, not two.
    assert out["hazard_area_km2"] == pytest.approx(STEP**2 / M2_PER_KM2)
    assert out["polygon_overlap_iou"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- unflagged share


def test_unflagged_area_share_and_its_not_prioritised_wording():
    grid = _grid(_row_of_cells(4))
    out = areal_metrics(grid, [0.9, 0.1, 0.1, 0.1], _hazards([]), step_m=STEP, threshold=0.4)
    assert out["unflagged_area_share"] == pytest.approx(0.75)
    note = out["unflagged_area_note"].lower()
    assert "share of area not prioritised" in note and "reduced land" in note
    assert "07.11" in out["unflagged_area_note"]


def test_no_key_claims_the_land_was_reduced():
    """IMAS 07.11: reduction is the output of a technical survey, which this is not."""
    grid = _grid(_row_of_cells(2))
    out = areal_metrics(grid, [0.9, 0.1], _hazards([]), step_m=STEP, threshold=0.4)
    assert not [k for k in out if "reduc" in k.lower()]


# --------------------------------------------------------------------------- geometry repair


def _bowtie():
    """Self-intersecting: two triangles meeting at (50, 0), 2500 m² each.

    Its shoelace area is exactly 0.0 - the lobes cancel - so a dissolve over it without repair
    returns a hazard that covers nothing at all rather than half the cell.
    """
    return shapely.Polygon([(0, -50), (100, 50), (100, -50), (0, 50)])


def _bowtie_repaired():
    """The same ground as two valid triangles, built independently of `make_valid`."""
    return shapely.MultiPolygon(
        [
            shapely.Polygon([(0, -50), (0, 50), (50, 0)]),
            shapely.Polygon([(100, -50), (100, 50), (50, 0)]),
        ]
    )


def test_a_bowtie_scores_the_same_as_the_equivalent_valid_multipolygon():
    """Repair must change the validity, not the answer."""
    grid = _grid([(50.0, 0.0), (150.0, 0.0)])
    risk = [0.9, 0.9]

    broken = areal_metrics(grid, risk, _hazards([_bowtie()]), step_m=STEP, threshold=0.4)
    valid = areal_metrics(grid, risk, _hazards([_bowtie_repaired()]), step_m=STEP, threshold=0.4)

    for key in (
        "far_per_km2",
        "polygon_overlap_iou",
        "unflagged_area_share",
        "hazard_area_km2",
        "hazard_area_clipped_km2",
        "n_flagged_hit",
        "n_flagged_partial_overlap",
    ):
        assert broken[key] == pytest.approx(valid[key]), key
    assert broken["n_hazard_made_valid"] == 1
    assert valid["n_hazard_made_valid"] == 0
    # The point of the repair: unrepaired, the shoelace area of a bow-tie is zero.
    assert _bowtie().area == 0.0
    assert broken["hazard_area_km2"] == pytest.approx(5000 / M2_PER_KM2)


def test_empty_and_null_geometries_are_dropped_and_counted():
    grid = _grid([(50.0, 0.0)])
    hazards = _hazards([shapely.box(0, -50, 100, 50), shapely.Polygon(), None])
    out = areal_metrics(grid, [0.9], hazards, step_m=STEP, threshold=0.4)
    assert out["n_hazard_input"] == 3
    assert out["n_hazard_empty_dropped"] == 2
    assert out["n_hazard_polygons"] == 1
    assert out["polygon_overlap_iou"] == pytest.approx(1.0)


def test_a_degenerate_polygon_repairs_to_something_with_no_area():
    """Observed in this corpus's quarantine file: a ring of three coordinates.

    `make_valid` turns it into a line, which is valid and contributes no area - so it neither
    crashes the dissolve nor invents hazard ground.
    """
    grid = _grid([(50.0, 0.0)])
    degenerate = shapely.from_wkt("POLYGON ((0 0, 1 1, 0 0))")
    out = areal_metrics(grid, [0.9], _hazards([degenerate]), step_m=STEP, threshold=0.4)
    assert out["n_hazard_made_valid"] == 1
    assert out["hazard_area_km2"] == 0.0
    assert out["polygon_overlap_iou"] is None  # nothing with area to overlap
    assert out["n_flagged_hit"] == 0


def test_repair_counts_are_zero_for_a_clean_layer():
    out = areal_metrics(
        _grid([(50.0, 0.0)]), [0.9], _hazards([shapely.box(0, -50, 100, 50)]), step_m=STEP, threshold=0.4
    )
    assert out["n_hazard_input"] == 1
    assert out["n_hazard_empty_dropped"] == 0
    assert out["n_hazard_made_valid"] == 0


# --------------------------------------------------------------------------- worked example


def test_a_scene_small_enough_to_check_by_hand():
    """Sixteen 100 m cells, four of them hazardous, five flagged. Every number below is
    written out as a literal, computed on paper:

        cell area          100 m x 100 m           = 0.01 km2
        assessed           16 cells                = 0.16 km2
        flagged             5 cells                = 0.05 km2
        hazard             the 4 south-west cells  = 0.04 km2
        hits                4 (all hazard cells flagged)
        false alarms        5 - 4                  = 1
        far_per_km2        1 / 0.16                = 6.25
        IoU                0.04 / (0.05 + 0.04 - 0.04) = 0.8
        unflagged share    1 - 5/16                = 0.6875
    """
    centres = [(50.0 + 100 * i, 50.0 + 100 * j) for j in range(4) for i in range(4)]
    grid = _grid(centres)
    hazard_cells = {(50.0, 50.0), (150.0, 50.0), (50.0, 150.0), (150.0, 150.0)}
    flagged_cells = hazard_cells | {(250.0, 250.0)}
    risk = [0.9 if c in flagged_cells else 0.1 for c in centres]

    out = areal_metrics(grid, risk, _hazards([shapely.box(0, 0, 200, 200)]), step_m=STEP, threshold=0.4)

    assert out["n_cells"] == 16
    assert out["n_assessed"] == 16
    assert out["n_flagged"] == 5
    assert out["n_flagged_hit"] == 4
    assert out["n_flagged_partial_overlap"] == 0
    assert out["assessed_area_km2"] == pytest.approx(0.16)
    assert out["flagged_area_km2"] == pytest.approx(0.05)
    assert out["hazard_area_km2"] == pytest.approx(0.04)
    assert out["hazard_area_clipped_km2"] == pytest.approx(0.04)
    assert out["far_per_km2"] == pytest.approx(6.25)
    assert out["polygon_overlap_iou"] == pytest.approx(0.8)
    assert out["unflagged_area_share"] == pytest.approx(0.6875)


def test_the_clip_is_a_no_op_when_every_hazard_lies_inside_the_grid():
    """Clipped and unclipped hazard area must agree, not merely look close.

    The two are computed by different routes - the clipped figure is summed cell by cell, the
    total is one polygon operation - so floating-point order alone separates them by around
    1e-13. Pinning the agreement here means a real divergence (a clip that drops ground it
    should keep) cannot hide behind "that is just floating point".
    """
    centres = [(50.0 + 100 * i, 50.0 + 100 * j) for j in range(4) for i in range(4)]
    grid = _grid(centres)
    hazards = _hazards([shapely.box(10, 10, 190, 190), shapely.box(210, 210, 290, 290)])
    out = areal_metrics(grid, [0.9] * 16, hazards, step_m=STEP, threshold=0.4)
    assert out["hazard_area_clipped_km2"] == pytest.approx(out["hazard_area_km2"], abs=1e-9)


# --------------------------------------------------------------------------- degenerate cases


def test_zero_assessed_area_returns_none_with_a_reason():
    grid = _grid(_row_of_cells(3))
    out = areal_metrics(grid, [np.nan] * 3, _hazards([shapely.box(0, 0, 100, 100)]), step_m=STEP, threshold=0.4)
    assert out["n_assessed"] == 0
    assert out["far_per_km2"] is None
    assert out["polygon_overlap_iou"] is None
    assert out["unflagged_area_share"] is None
    assert "assessed area" in out["reason"]


def test_no_flagged_cells_is_a_clean_sheet_not_an_undefined_one():
    grid = _grid(_row_of_cells(3))
    hazards = _hazards([shapely.box(0, -50, 100, 50)])
    out = areal_metrics(grid, [0.1, 0.1, 0.1], hazards, step_m=STEP, threshold=0.4)
    assert out["far_per_km2"] == 0.0
    assert out["polygon_overlap_iou"] == 0.0
    assert out["unflagged_area_share"] == pytest.approx(1.0)


def test_no_hazard_polygons_leaves_the_iou_undefined_rather_than_zero():
    """Zero would read as "flagged the wrong ground"; the truth is there was nothing to hit."""
    grid = _grid(_row_of_cells(2))
    out = areal_metrics(grid, [0.9, 0.1], _hazards([]), step_m=STEP, threshold=0.4)
    assert out["polygon_overlap_iou"] is None
    assert "no hazard polygon" in out["reason"]
    # The false-alarm figure is still defined: everything flagged was a false alarm.
    assert out["far_per_km2"] == pytest.approx(1 / (2 * STEP**2 / M2_PER_KM2))


def test_hazards_entirely_outside_the_grid_leave_the_iou_undefined():
    grid = _grid(_row_of_cells(2))
    hazards = _hazards([shapely.box(50_000, 50_000, 50_500, 50_500)])
    out = areal_metrics(grid, [0.9, 0.1], hazards, step_m=STEP, threshold=0.4)
    assert out["polygon_overlap_iou"] is None
    assert out["hazard_area_km2"] > 0 and out["hazard_area_clipped_km2"] == 0.0
    assert "inside the assessed area" in out["reason"]


def test_the_risk_vector_must_match_the_grid():
    with pytest.raises(ValueError, match="grid cells"):
        areal_metrics(_grid(_row_of_cells(3)), [0.9], _hazards([]), step_m=STEP, threshold=0.4)


def test_a_nonpositive_step_is_refused():
    with pytest.raises(ValueError, match="step_m"):
        cell_squares(_grid(_row_of_cells(1)), 0.0)


# ------------------------------------------------- polygon-level PoD and the hazard-area share


def _four_by_four():
    """Sixteen 100 m cells, centres at 50, 150, 250, 350 in both axes, covering [0, 400]^2."""
    return [(50.0 + 100 * i, 50.0 + 100 * j) for j in range(4) for i in range(4)]


def test_a_polygon_touched_by_a_single_flagged_cell_counts_as_detected():
    """CWA 14747 counts the target, not the cell: one flagged cell over a polygon detects it.

    Two polygons, each 50 m x 50 m and wholly inside one cell. Only the cell over the first is
    flagged, so one of the two is detected: polygon_pod = 1/2.
    """
    centres = _four_by_four()
    risk = [0.9 if c == (50.0, 50.0) else 0.1 for c in centres]
    hazards = _hazards([shapely.box(0, 0, 50, 50), shapely.box(300, 300, 350, 350)])

    out = areal_metrics(_grid(centres), risk, hazards, step_m=STEP, threshold=0.4)

    assert out["polygon_pod"]["n_polygons"] == 2
    assert out["polygon_pod"]["n_detected"] == 1
    assert out["polygon_pod"]["value"] == pytest.approx(0.5)
    assert out["polygon_pod"]["n_polygons_outside_assessed"] == 0


def test_a_polygon_no_flagged_cell_touches_is_not_detected():
    """The same scene from the other side: nothing is flagged, so nothing is detected.

    The figure is 0.0 and not `None`: the polygons were scored and none was reached, which is a
    finding. `n_flagged_hit` agrees at 0.
    """
    centres = _four_by_four()
    hazards = _hazards([shapely.box(0, 0, 50, 50), shapely.box(300, 300, 350, 350)])

    out = areal_metrics(_grid(centres), [0.1] * 16, hazards, step_m=STEP, threshold=0.4)

    assert out["n_flagged"] == 0
    assert out["n_flagged_hit"] == 0
    assert out["polygon_pod"]["n_detected"] == 0
    assert out["polygon_pod"]["value"] == pytest.approx(0.0)


def test_hazard_area_flagged_share_is_the_hazard_area_under_flagged_cells():
    """One 200 m x 200 m hazard over four cells, one of them flagged.

        hazard clipped     200 m x 200 m        = 0.04 km2
        under flagged      one 100 m cell       = 0.01 km2
        share              0.01 / 0.04          = 0.25

    The polygon is detected by that one cell, so polygon_pod is 1.0 in the same scene: the two
    fields answer different questions about the same ground.
    """
    centres = _four_by_four()
    risk = [0.9 if c == (50.0, 50.0) else 0.1 for c in centres]

    out = areal_metrics(_grid(centres), risk, _hazards([shapely.box(0, 0, 200, 200)]), step_m=STEP, threshold=0.4)

    assert out["hazard_area_clipped_km2"] == pytest.approx(0.04)
    assert out["hazard_area_flagged_share"] == pytest.approx(0.25)
    assert out["polygon_pod"]["value"] == pytest.approx(1.0)


def test_polygon_pod_is_split_by_label_state():
    """Three polygons, each in its own cell: two `positive`, one `unknown`; two cells flagged.

    overall     2 of 3   = 0.666667
    positive    1 of 2   = 0.5
    unknown     1 of 1   = 1.0
    """
    centres = _four_by_four()
    flagged = {(50.0, 50.0), (50.0, 250.0)}
    risk = [0.9 if c in flagged else 0.1 for c in centres]
    hazards = _hazards(
        [shapely.box(0, 0, 100, 100), shapely.box(200, 0, 300, 100), shapely.box(0, 200, 100, 300)],
        label_states=["positive", "positive", "unknown"],
    )

    out = areal_metrics(_grid(centres), risk, hazards, step_m=STEP, threshold=0.4)
    by_state = out["polygon_pod"]["by_label_state"]

    assert out["polygon_pod"]["value"] == pytest.approx(2 / 3)
    assert by_state["positive"] == {"n_polygons": 2, "n_detected": 1, "value": pytest.approx(0.5)}
    assert by_state["unknown"] == {"n_polygons": 1, "n_detected": 1, "value": pytest.approx(1.0)}


def test_polygon_pod_has_no_split_when_the_layer_declares_no_label_state():
    """A deployment bringing plain polygons gets the overall figure and an explicit `None`."""
    centres = _four_by_four()
    risk = [0.9 if c == (50.0, 50.0) else 0.1 for c in centres]

    out = areal_metrics(_grid(centres), risk, _hazards([shapely.box(0, 0, 50, 50)]), step_m=STEP, threshold=0.4)

    assert out["polygon_pod"]["by_label_state"] is None
    assert "hazard_filter" in out["polygon_pod"]["note"]


# --------------------------------------------------------------------------- zero is not a target
#
# `zero` is released land - "no evidence of contamination" - so it is not a target of any areal
# figure. Its polygons are reported apart in `zero_polygons_flagged`, and a flagged cell whose only
# hazard ground is `zero` is a false alarm, like any other non-hazard ground.

CELL_KM2 = STEP * STEP / M2_PER_KM2
ASSESSED_KM2 = 16 * CELL_KM2


def _flag(centres, flagged):
    return [0.9 if c in flagged else 0.1 for c in centres]


def test_a_flagged_zero_polygon_is_not_a_polygon_pod_target():
    """One `positive` and one `zero` polygon, each under its own flagged cell: polygon_pod is 1 of 1."""
    centres = _four_by_four()
    hazards = _hazards([shapely.box(0, 0, 100, 100), shapely.box(200, 0, 300, 100)], label_states=["positive", "zero"])

    out = areal_metrics(
        _grid(centres), _flag(centres, {(50.0, 50.0), (250.0, 50.0)}), hazards, step_m=STEP, threshold=0.4
    )

    assert out["polygon_pod"]["n_polygons"] == 1
    assert out["polygon_pod"]["n_detected"] == 1
    assert set(out["polygon_pod"]["by_label_state"]) == {"positive"}


def test_zero_polygons_flagged_is_reported_apart():
    """Three `zero` polygons: one flagged, one assessed but not flagged, one outside the grid.

    n_polygons 2 (inside the assessed area), n_flagged 1, value 0.5, 1 outside.
    """
    centres = _four_by_four()
    hazards = _hazards(
        [
            shapely.box(0, 0, 100, 100),
            shapely.box(0, 300, 100, 400),
            shapely.box(1000, 1000, 1100, 1100),
            shapely.box(200, 200, 300, 300),
        ],
        label_states=["zero", "zero", "zero", "positive"],
    )

    out = areal_metrics(_grid(centres), _flag(centres, {(50.0, 50.0)}), hazards, step_m=STEP, threshold=0.4)
    zero = out["zero_polygons_flagged"]

    assert {k: zero[k] for k in ("n_polygons", "n_flagged", "n_polygons_outside_assessed")} == {
        "n_polygons": 2,
        "n_flagged": 1,
        "n_polygons_outside_assessed": 1,
    }
    assert zero["value"] == pytest.approx(0.5)
    assert "not a detection" in zero["note"]


def test_zero_area_flagged_share_weighs_released_land_by_area_not_by_polygon():
    """A large unflagged `zero` polygon and a small flagged one: half the polygons, 1/19 of the area.

    Large box(0, 0, 200, 200), 40,000 m2, no cell flagged. Small box(300, 300, 350, 350), 2,500 m2,
    recorded twice, under the flagged cell at (350, 350). A third, box(350, 0, 450, 100), half
    outside the grid: 5,000 m2 clipped, unflagged. A flagged `positive` elsewhere counts for nothing.
    Area: 2,500 / (40,000 + 2,500 + 5,000) = 1/19 - the duplicate dissolved, the overhang clipped.
    Polygons: 2 of 4 reached, 0.5.
    """
    centres = _four_by_four()
    hazards = _hazards(
        [
            shapely.box(0, 0, 200, 200),
            shapely.box(300, 300, 350, 350),
            shapely.box(300, 300, 350, 350),
            shapely.box(350, 0, 450, 100),
            shapely.box(200, 200, 300, 300),
        ],
        label_states=["zero", "zero", "zero", "zero", "positive"],
    )

    out = areal_metrics(
        _grid(centres), _flag(centres, {(350.0, 350.0), (250.0, 250.0)}), hazards, step_m=STEP, threshold=0.4
    )

    assert out["zero_polygons_flagged"]["value"] == pytest.approx(0.5)
    assert out["zero_area_flagged_share"] == pytest.approx(1 / 19)


def test_a_flagged_cell_over_zero_ground_only_is_a_false_alarm():
    """One flagged cell over a `zero` polygon and nothing else: 0 hits, FAR 1 / 0.16 km2 = 6.25."""
    centres = _four_by_four()
    hazards = _hazards([shapely.box(0, 0, 100, 100)], label_states=["zero"])

    out = areal_metrics(_grid(centres), _flag(centres, {(50.0, 50.0)}), hazards, step_m=STEP, threshold=0.4)

    assert out["n_flagged"] == 1
    assert out["n_flagged_hit"] == 0
    assert out["far_per_km2"] == pytest.approx(1 / ASSESSED_KM2)


def test_zero_ground_is_outside_every_hazard_area_figure():
    """A `positive` and a `zero` cell, both flagged.

    hazard area    positive only        = 0.01 km2 (clipped the same)
    IoU            0.01 / (0.02 + 0.01 - 0.01) = 0.5
    flagged share  0.01 / 0.01          = 1.0
    FAR            1 false alarm / 0.16 = 6.25
    """
    centres = _four_by_four()
    hazards = _hazards([shapely.box(0, 0, 100, 100), shapely.box(200, 0, 300, 100)], label_states=["positive", "zero"])

    out = areal_metrics(
        _grid(centres), _flag(centres, {(50.0, 50.0), (250.0, 50.0)}), hazards, step_m=STEP, threshold=0.4
    )

    assert out["hazard_area_km2"] == pytest.approx(CELL_KM2)
    assert out["hazard_area_clipped_km2"] == pytest.approx(CELL_KM2)
    assert out["polygon_overlap_iou"] == pytest.approx(0.5)
    assert out["hazard_area_flagged_share"] == pytest.approx(1.0)
    assert out["far_per_km2"] == pytest.approx(1 / ASSESSED_KM2)


def test_a_cell_over_zero_and_positive_ground_stays_a_hit():
    """The non-zero union still intersects the cell, so it is a hit and FAR is 0."""
    centres = _four_by_four()
    hazards = _hazards([shapely.box(0, 0, 100, 100), shapely.box(50, 0, 100, 100)], label_states=["zero", "positive"])

    out = areal_metrics(_grid(centres), _flag(centres, {(50.0, 50.0)}), hazards, step_m=STEP, threshold=0.4)

    assert out["n_flagged_hit"] == 1
    assert out["far_per_km2"] == pytest.approx(0.0)


def test_a_layer_without_label_state_keeps_every_polygon_as_a_target():
    """Plain polygons: both are targets, and there is no zero figure to report."""
    centres = _four_by_four()
    hazards = _hazards([shapely.box(0, 0, 100, 100), shapely.box(200, 0, 300, 100)])

    out = areal_metrics(
        _grid(centres), _flag(centres, {(50.0, 50.0), (250.0, 50.0)}), hazards, step_m=STEP, threshold=0.4
    )

    assert out["polygon_pod"]["n_polygons"] == 2
    assert out["hazard_area_km2"] == pytest.approx(2 * CELL_KM2)
    assert out["zero_polygons_flagged"] is None
    assert out["zero_area_flagged_share"] is None


def test_the_hazard_filter_is_one_constant_naming_label_state_and_no_roadmap_item():
    import re

    from landrelease import areal
    from landrelease.pipeline import Pipeline

    assert "label_state" in areal.HAZARD_FILTER
    assert not re.search(r"\b[A-D][1-9]\b", areal.HAZARD_FILTER), areal.HAZARD_FILTER
    assert Pipeline.HAZARD_FILTER is areal.HAZARD_FILTER

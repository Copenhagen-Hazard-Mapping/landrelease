# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Areal evaluation metrics: the ones that need the map rather than the sample table.

:mod:`landrelease.evaluation` scores a table of sampled points. The figures a mine-action
reader expects are areal - "how many false alarms per square kilometre searched", "how much
of the hazard did the flagged ground actually cover" - and those cannot be computed from
samples at all. They need the prediction grid and the hazard polygons, which is why they
live here and why this module, unlike ``evaluation``, depends on geopandas and shapely.

Three definitions carry the whole module, and each is a decision rather than a detail:

**Assessed area.** The union of the squares of grid cells that got a probability. A cell whose
features could not be built has a NaN risk: it was not assessed, it can never be flagged, and
it is not in the denominator. The squares are not clipped to the boundary polygon, so cells on
the edge stick out slightly - this is the area the model actually looked at, which is the
honest denominator for "per km² searched".

**Flagged area.** The union of the squares of assessed cells whose probability is at or above
the operating threshold. Squares tile without overlap, so both areas are exactly a cell count
times the cell area.

**Hit versus false alarm.** A flagged cell that intersects the hazard union at all is a hit;
one that merely touches a boundary, sharing an edge with zero intersection area, is a false
alarm. See :func:`is_hit` - the rule is one function precisely so that it can be replaced.

**Released land is not a target.** A polygon whose ``label_state`` is ``zero`` records no evidence
of contamination, so it is left out of the hazard union, of every area figure and of
``polygon_pod``; a flagged cell over ``zero`` ground alone is a false alarm, like any other
non-hazard ground. Those polygons are counted apart in ``zero_polygons_flagged``, because the model
marking released land as risk is a figure a reader should see, and their area in
``zero_area_flagged_share``, because a count lets many small polygons outweigh a few large ones.
See :data:`HAZARD_FILTER`.

**Hazard geometry is repaired before it is dissolved.** Field-digitised polygons - walked
perimeters, GPS fixes - can be topologically invalid, and a dissolve over invalid input either
raises or quietly returns a wrong area: a bow-tie's two lobes cancel each other under the
shoelace formula. See :func:`prepare_hazards`.

Both false-alarm figures - the rate in ``evaluation`` and the per-area one here - are an
**upper bound**. Negatives are weak: ground outside a recorded hazard polygon may be
uncharted contamination rather than clear land, so a counted false alarm may be a true
detection nobody has surveyed yet.

References: CWA 14747:2003 §8.5 (adopted by IMAS as T&E Protocol 07.05) for PoD and per-area
FAR; IMAS 07.11 for why the unflagged share is only the share of area not prioritised: a
cancellation decision rests on survey evidence, which a score is not, and "reduced land" is the
output of a technical survey.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import shapely

from landrelease import crs as crs_mod
from landrelease.sampling import LABEL_STATE_COL

log = logging.getLogger(__name__)

#: Square metres in a square kilometre.
M2_PER_KM2 = 1_000_000.0

#: The ``label_state`` of released land, which is not a target of any areal figure.
ZERO_STATE = "zero"

#: What ``unflagged_area_share`` is, written beside it in every artefact that carries it.
UNFLAGGED_NOTE = (
    "share of area not prioritised: assessed ground the model did not flag at this cut-off. Low "
    "risk is not cleared. A cancellation decision rests on survey evidence (IMAS 07.11), which a "
    "model score is not. Not 'reduced land': reduction is the output of a technical survey, which "
    "a desk assessment is not."
)

#: Which hazard records the areal figures are scored against, as written into both artefacts.
HAZARD_FILTER = (
    "zero excluded: label_state zero is released land, not a target; its polygons are reported "
    "apart in zero_polygons_flagged"
)


def require_metric_crs(crs, *, what: str = "prediction grid") -> None:
    """Refuse to compute an area unless the CRS is projected and denominated in metres.

    Not a warning. Everything below multiplies coordinates into square metres and divides by
    a million; run on a geographic CRS it would return square degrees labelled km², and no
    reader of the artefact could tell. The rest of the pipeline warns about a questionable
    CRS and carries on (``landrelease.crs.validate``); an area that silently means nothing is
    not something to carry on from.
    """
    if crs is None:
        raise ValueError(f"the {what} has no CRS; areal metrics need a projected, metre-denominated one")
    metric, units = crs_mod.describe(crs)
    if not metric:
        raise ValueError(
            f"the {what} is in {crs!s}, whose units are {units!r}, not metres. Areal metrics "
            f"would report square degrees as km². Reproject to a projected metric CRS first."
        )


def cell_squares(grid: gpd.GeoDataFrame, step_m: float) -> np.ndarray:
    """The grid's cell centroids expanded back into the squares they stand for.

    ``Pipeline._prediction_grid`` keeps cells as points at ``step_m`` spacing, so the square a
    cell represents is the box half a step around it. Spacing equals the step, so the squares
    tile the assessed region without overlap and areas can be counted rather than unioned.
    """
    if step_m <= 0:
        raise ValueError(f"step_m must be positive, got {step_m}")
    x = grid["x"].to_numpy(dtype="float64") if "x" in grid.columns else grid.geometry.x.to_numpy()
    y = grid["y"].to_numpy(dtype="float64") if "y" in grid.columns else grid.geometry.y.to_numpy()
    half = step_m / 2.0
    return shapely.box(x - half, y - half, x + half, y + half)


def is_hit(intersection_area_m2, cell_area_m2=None) -> np.ndarray:
    """Does a flagged cell count as a hit? **Any intersection of positive area does.**

    The rule of the phase spec, in one place so that changing it is one edit. It is the
    conservative reading: it never turns a partially contaminated cell into a false alarm,
    and it matches how positives are sampled - anywhere inside a hazard polygon, not at its
    centre. A cell sharing only an edge or a corner with a polygon has zero intersection area
    and is *not* a hit: nothing of it is contaminated.

    Two alternatives were considered and rejected. Centroid-in-polygon is cheaper but calls a
    cell 49 % covered by a hazard clean, which is the wrong direction to be wrong in for mine
    action. A minimum overlap fraction is defensible but needs a cut-off nobody yet has
    evidence for. ``cell_area_m2`` is accepted, and ignored, so that such a rule can be
    written here later without changing a single call site.
    """
    return np.asarray(intersection_area_m2, dtype="float64") > 0.0


def prepare_hazards(hazards: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict[str, int]]:
    """Drop null and empty geometries, repair the rest, and refuse anything still broken.

    Invalid input is a **plausible risk rather than a measured property** of the data here:
    hazard polygons are digitised in the field, and self-intersections and bow-ties are a
    known hazard of that process. How common they are in IMSMA exports has not been verified
    for this corpus. What is certain is the consequence if one arrives: ``union_all`` over an
    invalid polygon either raises, or returns an area that is silently wrong, because the
    shoelace formula lets a bow-tie's two lobes cancel. An area metric that is wrong without
    saying so is worse than one that refuses to run.

    Returns the usable frame and the counts of what happened, which the caller reports so a
    reader can see how much repair stood between the input and the number.
    """
    counts = {"n_hazard_input": len(hazards), "n_hazard_empty_dropped": 0, "n_hazard_made_valid": 0}
    if len(hazards) == 0:
        return hazards, counts

    # shapely's own predicates rather than the GeoSeries ones: they take None in their stride
    # and carry no history about what `notna` used to mean for an empty geometry.
    geoms = hazards.geometry.to_numpy()
    usable = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
    present = hazards[usable]
    counts["n_hazard_empty_dropped"] = len(hazards) - len(present)

    invalid = ~present.geometry.is_valid
    counts["n_hazard_made_valid"] = int(invalid.sum())
    if counts["n_hazard_made_valid"]:
        log.warning(
            "%d of %d hazard geometries are invalid and are being repaired with make_valid; "
            "the repaired area is what every areal metric is computed against",
            counts["n_hazard_made_valid"],
            len(present),
        )
        repaired = present.copy()
        repaired.geometry = shapely.make_valid(repaired.geometry.to_numpy())
        present = repaired

    still_broken = int((~present.geometry.is_valid).sum())
    if still_broken:
        raise ValueError(
            f"{still_broken} hazard geometries are still invalid after make_valid; refusing to "
            f"dissolve them, because the resulting area would be wrong without saying so"
        )
    return present, counts


def _hazard_intersection_areas(squares: np.ndarray, hazards: gpd.GeoDataFrame) -> tuple[np.ndarray, float]:
    """Per-cell intersection area with the hazard union, and the union's own area.

    The hazards are dissolved first, so overlapping records cannot have their overlap counted
    twice, and the dissolved parts are disjoint - which is what makes summing the per-part
    intersections per cell exact. An STRtree keeps it to the cells that can touch a hazard at
    all rather than every cell in the country.
    """
    per_cell = np.zeros(len(squares), dtype="float64")
    if len(hazards) == 0 or len(squares) == 0:
        return per_cell, 0.0

    union = hazards.geometry.union_all()
    if union.is_empty:
        return per_cell, 0.0
    parts = np.asarray(list(union.geoms) if hasattr(union, "geoms") else [union])

    tree = shapely.STRtree(parts)
    cell_idx, part_idx = tree.query(squares, predicate="intersects")
    if len(cell_idx):
        overlaps = shapely.area(shapely.intersection(squares[cell_idx], parts[part_idx]))
        per_cell = np.bincount(cell_idx, weights=overlaps, minlength=len(squares))
    return per_cell, float(shapely.area(union))


def hazard_overlap(squares: np.ndarray, hazards: gpd.GeoDataFrame) -> np.ndarray:
    """Per-cell intersection area with the dissolved union of ``hazards`` - overlaps counted once."""
    return _hazard_intersection_areas(squares, hazards)[0]


def hazard_incidence(squares: np.ndarray, hazards: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(cell index, hazard row position, intersection area)`` for every pair that touches.

    Touching is the :func:`is_hit` rule: an intersection of positive area. A cell sharing only an
    edge or a corner with a polygon holds none of its ground and is no pair. Unlike
    :func:`hazard_overlap`, nothing is dissolved: overlapping records each get their own pair,
    because the question here is *which* records lie under a cell, not how much hazard ground.
    """
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype="float64"))
    if len(squares) == 0 or len(hazards) == 0:
        return empty
    polygons = np.asarray(hazards["geometry"].to_numpy())
    cell_idx, polygon_idx = shapely.STRtree(polygons).query(squares, predicate="intersects")
    if len(cell_idx) == 0:
        return empty
    area = shapely.area(shapely.intersection(squares[cell_idx], polygons[polygon_idx]))
    touch = is_hit(area)
    return cell_idx[touch].astype(np.int64), polygon_idx[touch].astype(np.int64), area[touch]


def split_released_land(hazards: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame | None]:
    """``(targets, zero)``: the polygons the areal figures score, and the released land apart.

    A layer that declares no ``label_state`` has no released land to set apart: every polygon is
    a target and the second value is ``None``.
    """
    if LABEL_STATE_COL not in hazards.columns:
        return hazards, None
    released = hazards[LABEL_STATE_COL].astype(str).eq(ZERO_STATE).to_numpy()
    return hazards[~released], hazards[released]


def _detected_polygons(polygons: np.ndarray, squares: np.ndarray) -> np.ndarray:
    """Which polygons intersect at least one of ``squares`` with positive area.

    The same any-positive-intersection rule the hit test uses: a polygon sharing only an edge with
    a cell has none of its ground inside it. Candidate pairs come from an STRtree, so a polygon is
    tested against the cells that can touch it rather than against every cell in the grid.
    """
    found = np.zeros(len(polygons), dtype=bool)
    if not len(polygons) or not len(squares):
        return found
    tree = shapely.STRtree(squares)
    poly_idx, square_idx = tree.query(polygons, predicate="intersects")
    for polygon, square in zip(poly_idx, square_idx, strict=True):
        if not found[polygon] and shapely.area(shapely.intersection(polygons[polygon], squares[square])) > 0.0:
            found[polygon] = True
    return found


def _reached(
    hazards: gpd.GeoDataFrame, assessed_squares: np.ndarray, flagged_squares: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per polygon: whether it intersects the assessed area, and whether a flagged cell reaches it."""
    polygons = hazards.geometry.to_numpy()
    inside = _detected_polygons(polygons, assessed_squares)
    return inside, _detected_polygons(polygons, flagged_squares) & inside


def polygon_detection(
    hazards: gpd.GeoDataFrame, assessed_squares: np.ndarray, flagged_squares: np.ndarray
) -> dict[str, object]:
    """Target-level probability of detection: the share of hazard polygons a flagged cell reaches.

    CWA 14747 scores the target, not the cell and not the sample point, so **one flagged cell
    suffices**: this is a coverage figure, and how much of the polygon was flagged is
    :data:`hazard_area_flagged_share`'s question instead.

    Polygons outside the assessed area are excluded and counted separately. One could never have
    been flagged, so counting it would lower the score for a reason unrelated to the model - the
    clip ``polygon_overlap_iou`` already applies.
    """
    inside, detected = _reached(hazards, assessed_squares, flagged_squares)
    states = hazards[LABEL_STATE_COL].astype(str).to_numpy() if LABEL_STATE_COL in hazards.columns else None
    return {
        "value": _share(int(detected.sum()), int(inside.sum())),
        "n_detected": int(detected.sum()),
        "n_polygons": int(inside.sum()),
        "n_polygons_outside_assessed": int((~inside).sum()),
        "by_label_state": _by_label_state(states, inside, detected),
        "note": (
            "target-level probability of detection (CWA 14747): a polygon counts as detected when "
            "at least one flagged cell intersects it, whatever the share of it flagged. Computed "
            "over the polygons that intersect the assessed area, under the hazard_filter recorded "
            "in this file."
        ),
    }


def zero_polygons_flagged(
    released: gpd.GeoDataFrame | None, assessed_squares: np.ndarray, flagged_squares: np.ndarray
) -> dict[str, object] | None:
    """How many ``zero`` polygons a flagged cell reaches - released land marked as risk.

    The same one-cell rule as :func:`polygon_detection`, over the polygons it leaves out. ``None``
    when the layer declares no ``label_state``.
    """
    if released is None:
        return None
    inside, flagged = _reached(released, assessed_squares, flagged_squares)
    return {
        "value": _share(int(flagged.sum()), int(inside.sum())),
        "n_flagged": int(flagged.sum()),
        "n_polygons": int(inside.sum()),
        "n_polygons_outside_assessed": int((~inside).sum()),
        "note": (
            "zero polygons - released land - reached by at least one flagged cell, over those that "
            "intersect the assessed area. The model marking released land as risk: not a detection, "
            "and not in polygon_pod."
        ),
    }


def zero_area_flagged_share(
    released: gpd.GeoDataFrame | None, assessed_squares: np.ndarray, flagged_in_assessed: np.ndarray
) -> float | None:
    """Of the ``zero`` ground inside the assessed cells, the share under a flagged cell.

    The area view of :func:`zero_polygons_flagged`, measured the way ``hazard_area_flagged_share``
    is: the released polygons dissolved, clipped to the assessed cells. A polygon count lets many
    small polygons outweigh a few large ones; this cannot. ``None`` when the layer declares no
    ``label_state`` or no ``zero`` ground lies inside the assessed area.
    """
    if released is None:
        return None
    overlap, _ = _hazard_intersection_areas(assessed_squares, released)
    clipped = float(overlap.sum())
    return float(overlap[flagged_in_assessed].sum()) / clipped if clipped > 0.0 else None


def _share(numerator: int, denominator: int) -> float | None:
    """The ratio, or ``None`` when nothing was scored - undefined is not zero."""
    return numerator / denominator if denominator else None


def _by_label_state(
    states: np.ndarray | None, inside: np.ndarray, detected: np.ndarray
) -> dict[str, dict[str, object]] | None:
    """The same counts per ``label_state``, or ``None`` when the layer declares none."""
    if states is None:
        return None
    out: dict[str, dict[str, object]] = {}
    for state in sorted(set(states[inside])):
        selected = inside & (states == state)
        n_selected = int(selected.sum())
        hit = int((detected & selected).sum())
        out[str(state)] = {"n_polygons": n_selected, "n_detected": hit, "value": _share(hit, n_selected)}
    return out


def areal_metrics(
    grid: gpd.GeoDataFrame,
    risk: Sequence[float],
    hazards: gpd.GeoDataFrame,
    *,
    step_m: float,
    threshold: float,
) -> dict[str, object]:
    """Every areal figure for one prediction grid, with the counts behind each of them.

    ``risk`` is the per-cell probability, NaN where no prediction could be made. An undefined
    metric comes back as ``None`` with a ``reason``, never as ``0.0``: nothing to divide by is
    not the same finding as a perfect score, and these values are read by people.
    """
    require_metric_crs(grid.crs)
    if len(hazards) and hazards.crs is not None and str(hazards.crs) != str(grid.crs):
        raise ValueError(
            f"hazards are in {hazards.crs!s} but the grid is in {grid.crs!s}; reproject before "
            f"scoring rather than letting an areal metric mix two coordinate systems"
        )

    risk = np.asarray(risk, dtype="float64")
    if len(risk) != len(grid):
        raise ValueError(f"risk has {len(risk)} values for {len(grid)} grid cells")

    hazards, repair = prepare_hazards(hazards)
    hazards, released = split_released_land(hazards)

    assessed = np.isfinite(risk)
    flagged = assessed & (risk >= threshold)
    n_assessed, n_flagged = int(assessed.sum()), int(flagged.sum())
    cell_area = float(step_m) ** 2
    assessed_area = n_assessed * cell_area
    flagged_area = n_flagged * cell_area

    squares = cell_squares(grid, step_m)
    overlap = np.zeros(len(grid), dtype="float64")
    hazard_area = 0.0
    if assessed.any():
        overlap[assessed], hazard_area = _hazard_intersection_areas(squares[assessed], hazards)

    hit = is_hit(overlap, cell_area) & flagged
    partial = flagged & (overlap > 0.0) & (overlap < cell_area)
    # Hazard ground the grid could actually have flagged: anything outside the assessed cells
    # was never scored, and counting it would penalise the model for not being asked.
    hazard_clipped = float(overlap[assessed].sum())
    intersection = float(overlap[flagged].sum())

    out: dict[str, object] = {
        "threshold": float(threshold),
        "cell_size_m": float(step_m),
        "n_cells": len(grid),
        "n_assessed": n_assessed,
        "n_flagged": n_flagged,
        "n_flagged_hit": int(hit.sum()),
        "n_flagged_partial_overlap": int(partial.sum()),
        "assessed_area_km2": assessed_area / M2_PER_KM2,
        "flagged_area_km2": flagged_area / M2_PER_KM2,
        "hazard_area_km2": hazard_area / M2_PER_KM2,
        "hazard_area_clipped_km2": hazard_clipped / M2_PER_KM2,
        "n_hazard_polygons": len(hazards),
        **repair,
        "hazard_filter": HAZARD_FILTER,
        "far_per_km2": None,
        "polygon_overlap_iou": None,
        "hazard_area_flagged_share": None,
        "polygon_pod": polygon_detection(hazards, squares[assessed], squares[flagged]),
        "zero_polygons_flagged": zero_polygons_flagged(released, squares[assessed], squares[flagged]),
        "zero_area_flagged_share": zero_area_flagged_share(released, squares[assessed], flagged[assessed]),
        "unflagged_area_share": None,
        "unflagged_area_note": UNFLAGGED_NOTE,
    }

    if assessed_area <= 0.0:
        out["reason"] = "no cell in the grid carries a prediction, so there is no assessed area to divide by"
        return out

    # CWA 14747 §8.5: false alarms over the size of the area *searched*, never over the area
    # flagged. An upper bound, because ground outside a recorded polygon is not known clear.
    out["far_per_km2"] = (int(out["n_flagged"]) - int(out["n_flagged_hit"])) / (assessed_area / M2_PER_KM2)
    out["unflagged_area_share"] = 1.0 - flagged_area / assessed_area

    if hazard_clipped <= 0.0:
        out["reason"] = (
            "no hazard polygon falls inside the assessed area, so there is nothing for the "
            "flagged cells to overlap and the IoU is undefined rather than zero"
        )
        return out
    union_area = flagged_area + hazard_clipped - intersection
    out["polygon_overlap_iou"] = intersection / union_area if union_area > 0 else None
    # The hazard side of that ratio on its own: of the hazard ground the grid could have flagged,
    # how much sits under a flagged cell. The IoU divides by the union, so flagging widely lowers
    # it even where every polygon is covered; this one cannot be moved by clean ground.
    out["hazard_area_flagged_share"] = intersection / hazard_clipped
    return out

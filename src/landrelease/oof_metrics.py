# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Out-of-fold metrics: the coverage curve, the area-budget table and the threshold-free figures.

Everything here reads the out-of-fold surface - every cell scored by the one fold model whose
training held out that cell's ground - and the per-sample out-of-fold probabilities. Cells are
ranked by score, ties by position, and an **area budget** flags exactly the first
:func:`budget_count` cells, so ties cannot move the area; the **threshold row** flags every cell
at or above the operating threshold. A budget row's areal columns are
:func:`landrelease.areal.areal_metrics` evaluated on exactly that flagged set.

Pure, like :mod:`landrelease.areal`: no I/O and no ``Config``. What it deliberately does not do:
score anything or read the artefacts (:mod:`landrelease.oof_io`), or write ``oof_metrics.json``
(the pipeline, through its artefact writer).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

from landrelease import areal, oof
from landrelease import evaluation as E
from landrelease.sampling import LABEL_STATE_COL

SCHEMA = "landrelease/oof_metrics/1"

#: Shares of the assessed area a deployment might survey; one table row each (owner, 2026-10-19).
BUDGETS = (0.01, 0.02, 0.05, 0.10)
#: Spacing of the coverage curve, as a share of the assessed area.
CURVE_STEP = 0.005

#: Union label for the scored targets: every hazard record but released land.
TARGETS = "targets"

#: The header every metrics artefact shares, written by the pipeline (``Pipeline._artefact_header``).
HEADER_KEYS = (
    "run_id",
    "created_utc",
    "landrelease_version",
    "threshold",
    "risk_thresholds",
    "flagged_band_min",
    "positive_label_states",
    "hazard_filter",
    "resolved_inputs",
    "input_digests",
    "caveats",
)

#: A table row's columns taken from :func:`landrelease.areal.areal_metrics`, unchanged.
AREAL_KEYS = (
    "n_flagged",
    "flagged_area_km2",
    "far_per_km2",
    "polygon_overlap_iou",
    "hazard_area_flagged_share",
    "polygon_pod",
    "zero_polygons_flagged",
    "unflagged_area_share",
)

BASIS = (
    "out-of-fold: every cell is scored by the one fold model whose training held out that cell's "
    "ground - its hazard record's fold, else its block's, else the nearest sampled block's - and "
    "every sample by the fold model that held it out"
)
LIFT_NOTE = (
    "provisional efficiency measure: the share of positive hazard area under flagged cells divided "
    "by the share of the assessed area flagged. 1.0 is what flagging at random would capture. The "
    "definition awaits the partner."
)


@dataclass(frozen=True)
class HazardCells:
    """Which hazard records lie under which cells, and how much hazard ground each cell holds.

    ``touches`` has one row per (``cell`` position, ``record_id``, ``label_state``, ``area_m2``)
    with positive area. ``overlaps`` maps a union label - :data:`TARGETS` and each ``label_state`` -
    to the per-cell intersection with that union, overlapping records counted once. ``records``
    lists every record scored, ``record_id`` and ``label_state``, those touching no cell included:
    a polygon outside the grid still counts in ``n_polygons_outside_assessed``.
    """

    touches: pd.DataFrame
    overlaps: dict[str, np.ndarray]
    records: pd.DataFrame


@dataclass(frozen=True)
class OofSurface:
    """Everything the metrics read, as ``predict`` built it."""

    grid: gpd.GeoDataFrame
    hazards: gpd.GeoDataFrame
    hazard_cells: HazardCells
    #: ``rule`` and ``fold`` per cell, from :func:`landrelease.oof.assign_cells`.
    cells: pd.DataFrame
    #: Out-of-fold score per cell, per tabular model; NaN where unassessed or unscored.
    scores: dict[str, np.ndarray]
    #: ``oof_predictions.parquet``: one row per (model, held-out sample).
    samples: pd.DataFrame
    #: Enabled models with no out-of-fold surface, by decision (graph models).
    not_computed: list[str]


def hazard_cells(squares: np.ndarray, hazards: gpd.GeoDataFrame, record_ids: np.ndarray) -> HazardCells:
    """The incidence and the union overlaps of ``hazards`` over the cell ``squares``."""
    cell_idx, hazard_idx, area = areal.hazard_incidence(squares, hazards)
    states = hazards[LABEL_STATE_COL].astype(str).to_numpy(dtype=object) if LABEL_STATE_COL in hazards else None
    touches = pd.DataFrame(
        {
            "cell": cell_idx,
            "record_id": np.asarray(record_ids, dtype=object)[hazard_idx],
            "label_state": None if states is None else states[hazard_idx],
            "area_m2": area,
        }
    )
    targets, _ = areal.split_released_land(hazards)
    unions = {TARGETS: targets} | ({} if states is None else {s: hazards[states == s] for s in sorted(set(states))})
    records = pd.DataFrame({"record_id": np.asarray(record_ids, dtype=object), "label_state": states})
    overlaps = {label: areal.hazard_overlap(squares, subset) for label, subset in unions.items()}
    return HazardCells(touches, overlaps, records)


#: The group of hazard ground no sampled record covers: records never sampled hold it, and no fold held it out.
UNSAMPLED_GROUP = -1


def hazard_ground_by_group(
    squares: np.ndarray, hazards: gpd.GeoDataFrame, record_ids: np.ndarray, record_groups: dict[str, int]
) -> pd.DataFrame:
    """Hazard ground per (cell, cross-validation group): ``cell``, ``group``, ``area_m2``, positive areas only.

    Per group, the union of its records; then :data:`UNSAMPLED_GROUP`, the union of the records no group lists, less
    the ground of every group. Overlapping sampled records share a group (``records.record_groups`` links them), so
    the groups' unions are disjoint and the rows of a cell sum to :func:`areal.hazard_overlap` of ``hazards`` there -
    overlaps counted once. Dropping a group's rows drops exactly the ground its records cover.
    """
    ids = np.asarray(record_ids, dtype=object).astype(str)
    group_of = np.array([record_groups.get(r, UNSAMPLED_GROUP) for r in ids], dtype=np.int64)
    parts, labels = [], []
    sampled_union = None
    for group in sorted(set(group_of.tolist()) - {UNSAMPLED_GROUP}):
        union = shapely.union_all(np.asarray(hazards.geometry.to_numpy())[group_of == group])
        sampled_union = union if sampled_union is None else shapely.union(sampled_union, union)
        parts.append(union)
        labels.append(group)
    unsampled = group_of == UNSAMPLED_GROUP
    if unsampled.any():
        rest = shapely.union_all(np.asarray(hazards.geometry.to_numpy())[unsampled])
        parts.append(rest if sampled_union is None else shapely.difference(rest, sampled_union))
        labels.append(UNSAMPLED_GROUP)
    return _ground_rows(squares, np.asarray(parts, dtype=object), np.asarray(labels, dtype=np.int64))


def _ground_rows(squares: np.ndarray, parts: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    empty = pd.DataFrame({"cell": np.zeros(0, np.int64), "group": np.zeros(0, np.int64), "area_m2": np.zeros(0)})
    keep = ~shapely.is_empty(parts) if len(parts) else np.zeros(0, dtype=bool)
    if not keep.any() or len(squares) == 0:
        return empty
    parts, labels = parts[keep], labels[keep]
    cell_idx, part_idx = shapely.STRtree(parts).query(squares, predicate="intersects")
    area = shapely.area(shapely.intersection(squares[cell_idx], parts[part_idx]))
    rows = pd.DataFrame({"cell": cell_idx.astype(np.int64), "group": labels[part_idx], "area_m2": area})
    rows = rows[rows["area_m2"] > 0].groupby(["cell", "group"], as_index=False)["area_m2"].sum()
    return rows.astype({"cell": np.int64, "group": np.int64}).reset_index(drop=True)


# --------------------------------------------------------------------------- ranking


def budget_count(share: float, n_assessed: int) -> int:
    """Cells an area budget flags: ``share * n_assessed``, rounded half up."""
    return int(np.floor(share * n_assessed + 0.5))


def rank_order(score: np.ndarray) -> np.ndarray:
    """Positions of the assessed cells, highest score first, ties by position; unscored cells left out."""
    score = np.asarray(score, dtype="float64")
    assessed = np.flatnonzero(np.isfinite(score))
    return assessed[np.lexsort((assessed, -score[assessed]))]


def cell_of_points(cell_x: np.ndarray, cell_y: np.ndarray, px: np.ndarray, py: np.ndarray, step_m: float) -> np.ndarray:
    """Position of the cell each point lies in, or -1 for a point in no cell of the grid."""
    if len(px) == 0 or len(cell_x) == 0:
        return np.full(len(px), -1, dtype=np.int64)
    _, idx = cKDTree(np.column_stack([cell_x, cell_y])).query(np.column_stack([px, py]))
    inside = (np.abs(px - cell_x[idx]) <= step_m / 2) & (np.abs(py - cell_y[idx]) <= step_m / 2)
    return np.where(inside, idx, -1).astype(np.int64)


# --------------------------------------------------------------------------- the table


def budget_table(
    grid: gpd.GeoDataFrame,
    score: np.ndarray,
    hazards: gpd.GeoDataFrame,
    cells: HazardCells,
    samples: pd.DataFrame,
    sample_cells: np.ndarray,
    *,
    step_m: float,
    threshold: float,
    mixed: np.ndarray,
) -> list[dict[str, Any]]:
    """One row per area budget, then one at the operating threshold.

    ``samples`` holds ``label`` and ``probability`` per held-out sample; ``sample_cells`` the cell
    each lies in. ``mixed`` marks the cells the ``mixed`` rule scored: each row repeats ``pod``,
    ``polygon_pod`` and the hazard-area columns with those cells - and the samples in them - left out.
    """
    score = np.asarray(score, dtype="float64")
    out = []
    for kind, budget, cut, flagged in flagged_rows(score, threshold):
        row = {"row": kind, "area_budget": budget, "threshold": threshold if kind == "threshold" else None}
        row |= _row(grid, score, hazards, cells, flagged, cut, step_m=step_m)
        row |= _sample_rates(samples, cut, np.ones(len(samples), dtype=bool))
        row["mixed_excluded"] = _mixed_excluded(
            grid, score, hazards, cells, samples, sample_cells, flagged, cut, mixed, step_m
        )
        out.append(row)
    return out


def flagged_rows(score: np.ndarray, threshold: float) -> list[tuple[str, float | None, float | None, np.ndarray]]:
    """Each table row's kind, area budget, cut-off and flagged cells: the budgets, then the threshold row."""
    score = np.asarray(score, dtype="float64")
    order = rank_order(score)
    rows = [("budget", b, budget_count(b, len(order))) for b in BUDGETS]
    rows.append(("threshold", None, int((score >= threshold).sum())))
    out = []
    for kind, budget, k in rows:
        flagged = np.zeros(len(score), dtype=bool)
        flagged[order[:k]] = True
        cut = threshold if kind == "threshold" else (float(score[order[k - 1]]) if k else None)
        out.append((kind, budget, cut, flagged))
    return out


def _row(grid, score, hazards, cells, flagged, cut, *, step_m) -> dict[str, Any]:
    assessed = np.isfinite(score)
    area_share = float(flagged.sum() / assessed.sum()) if assessed.any() else None
    covered = _covered(cells.overlaps.get("positive"), assessed, flagged)
    return {
        "cut_off": cut,
        "area_share": area_share,
        **_areal_at(grid, assessed, flagged, hazards, step_m),
        "positive_area_covered_share": covered,
        "lift": covered / area_share if covered is not None and area_share else None,
    }


def _mixed_excluded(grid, score, hazards, cells, samples, sample_cells, flagged, cut, mixed, step_m) -> dict[str, Any]:
    keep = ~mixed
    assessed = np.isfinite(score) & keep
    full = _areal_at(grid, assessed, flagged & keep, hazards, step_m)
    in_kept_cell = (sample_cells < 0) | keep[np.clip(sample_cells, 0, None)]
    rates = _sample_rates(samples, cut, in_kept_cell)
    return {
        "n_cells_excluded": int(mixed.sum()),
        "pod": rates["pod"],
        "pod_ci95": rates["pod_ci95"],
        "polygon_pod": full["polygon_pod"],
        "hazard_area_flagged_share": full["hazard_area_flagged_share"],
        "positive_area_covered_share": _covered(cells.overlaps.get("positive"), assessed, flagged & keep),
    }


def _areal_at(grid, assessed, flagged, hazards, step_m) -> dict[str, Any]:
    """``areal_metrics`` on exactly ``flagged``: flagged cells score 1, other assessed cells 0."""
    risk = np.where(assessed, 0.0, np.nan)
    risk[flagged & assessed] = 1.0
    out = areal.areal_metrics(grid, risk, hazards, step_m=step_m, threshold=1.0)
    return {key: out[key] for key in AREAL_KEYS}


def _covered(overlap: np.ndarray | None, assessed: np.ndarray, flagged: np.ndarray) -> float | None:
    """Share of a union's ground inside the assessed cells that lies under flagged cells."""
    if overlap is None:
        return None
    total = float(overlap[assessed].sum())
    return float(overlap[flagged & assessed].sum()) / total if total > 0 else None


def _sample_rates(samples: pd.DataFrame, cut: float | None, keep: np.ndarray) -> dict[str, Any]:
    """Sample-level ``pod``, its Wilson interval and ``far_rate`` at ``cut``, over the kept samples."""
    labels = samples["label"].to_numpy()[keep]
    flagged = np.zeros(len(labels), dtype=bool) if cut is None else samples["probability"].to_numpy()[keep] >= cut
    positives, negatives = int((labels == 1).sum()), int((labels == 0).sum())
    detected = int((flagged & (labels == 1)).sum())
    return {
        "pod": detected / positives if positives else None,
        "pod_ci95": E.wilson_interval(detected, positives),
        "far_rate": int((flagged & (labels == 0)).sum()) / negatives if negatives else None,
    }


# --------------------------------------------------------------------------- the curve


def coverage_curve(
    score: np.ndarray, cells: HazardCells, point_cells: np.ndarray, *, threshold: float
) -> dict[str, Any]:
    """Captured shares at every :data:`CURVE_STEP` of the assessed area, at the budgets and at the threshold.

    ``point_cells`` are the cells of the positive sample points: a point is captured when its cell
    is flagged. Polygons are counted per ``label_state`` over those touching an assessed cell, the
    one-cell rule of ``polygon_pod``; hazard area per union label over the ground inside assessed cells.
    """
    score = np.asarray(score, dtype="float64")
    order = rank_order(score)
    n = len(order)
    rank = np.full(len(score), np.iinfo(np.int64).max, dtype=np.int64)
    rank[order] = np.arange(n)
    shares = [CURVE_STEP * i for i in range(1, round(1 / CURVE_STEP) + 1)] + list(BUDGETS)
    ks = sorted({budget_count(s, n) for s in shares} | {int((score >= threshold).sum())} - {0})
    return {
        "area_share": [k / n for k in ks],
        "n_flagged": ks,
        "cut_off": [float(score[order[k - 1]]) for k in ks],
        "points_captured": _captured(rank, np.asarray(point_cells, dtype=np.int64), ks),
        "polygons_touched": _polygons_touched(rank, cells.touches, ks),
        "hazard_area_covered": {
            label: [float(v) for v in np.cumsum(overlap[order])[np.array(ks) - 1] / overlap[order].sum()]
            for label, overlap in cells.overlaps.items()
            if n and overlap[order].sum() > 0
        },
    }


def _captured(rank: np.ndarray, point_cells: np.ndarray, ks: list[int]) -> list[float] | None:
    if not len(point_cells):
        return None
    point_rank = np.where(point_cells >= 0, rank[np.clip(point_cells, 0, None)], np.iinfo(np.int64).max)
    return [float((point_rank < k).sum() / len(point_cells)) for k in ks]


def _polygons_touched(rank: np.ndarray, touches: pd.DataFrame, ks: list[int]) -> dict[str, list[float]]:
    """Per ``label_state``: the share of its records with a flagged cell, at each count in ``ks``."""
    assessed = touches[rank[touches["cell"].to_numpy(dtype=np.int64)] < np.iinfo(np.int64).max]
    if assessed.empty:
        return {}
    first = assessed.assign(rank=rank[assessed["cell"].to_numpy(dtype=np.int64)])
    first = first.groupby("record_id").agg(rank=("rank", "min"), state=("label_state", "first"))
    out = {}
    for state, ranks in first.groupby(first["state"].fillna(TARGETS))["rank"]:
        ordered = np.sort(ranks.to_numpy())
        out[str(state)] = [float(np.searchsorted(ordered, k) / len(ordered)) for k in ks]
    return out


# --------------------------------------------------------------------------- threshold-free and the report


def threshold_free(samples: pd.DataFrame) -> dict[str, Any]:
    """Pooled ROC AUC and PR AUC (as average precision) over every held-out sample of one model."""
    labels = samples["label"].to_numpy()
    probability = samples["probability"].to_numpy()
    both = len(np.unique(labels)) == 2
    return {
        "roc_auc": float(roc_auc_score(labels, probability)) if both else None,
        "pr_auc": float(average_precision_score(labels, probability)) if both else None,
        "positive_share": float(labels.mean()) if len(labels) else None,
        "n_samples": len(labels),
    }


def report(surface: OofSurface, *, step_m: float, threshold: float) -> dict[str, Any]:
    """The body of ``oof_metrics.json``, below the shared header."""
    grid = surface.grid
    mixed = surface.cells["rule"].to_numpy() == oof.MIXED
    models = {}
    for name, score in surface.scores.items():
        samples = surface.samples[surface.samples["model"] == name]
        located = cell_of_points(
            grid["x"].to_numpy(), grid["y"].to_numpy(), samples["x"].to_numpy(), samples["y"].to_numpy(), step_m
        )
        models[name] = {
            "threshold_free": threshold_free(samples),
            "table": budget_table(
                grid,
                score,
                surface.hazards,
                surface.hazard_cells,
                samples,
                located,
                step_m=step_m,
                threshold=threshold,
                mixed=mixed,
            ),
            "curve": coverage_curve(
                score, surface.hazard_cells, located[samples["label"].to_numpy() == 1], threshold=threshold
            ),
        }
    return {
        "basis": BASIS,
        "budgets": list(BUDGETS),
        "n_cells": len(grid),
        "rule_counts": oof.rule_counts(surface.cells, surface.hazard_cells.overlaps[TARGETS]),
        "lift_note": LIFT_NOTE,
        "unflagged_area_note": areal.UNFLAGGED_NOTE,
        "not_computed": list(surface.not_computed),
        "models": models,
    }

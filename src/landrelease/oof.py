# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Out-of-fold evaluation: what each model scores on ground its training never saw.

Cross-validation already fits one model per fold and scores the fold it held out; until now the
probabilities were turned into metrics and dropped. This module keeps them, in three shapes:

* :func:`oof_frame` - one row per (model, held-out sample): the probability the fold's metrics
  were thresholded from, never a second prediction;
* :func:`fold_bundle` - what a persisted fold model carries beside the model itself, so that a
  later stage can check it belongs to the run it is asked to score;
* :func:`fold_assignment` - which fold held out which block and which hazard record, with the
  block grid's anchor, so the prediction grid can be scored by the fold model that never saw a
  cell's ground;
* :func:`assign_cells` - that choice, made for every grid cell: exactly one fold model per cell,
  or none.

Like :mod:`landrelease.evaluation` and :mod:`landrelease.areal`, it holds pure functions: no I/O
and no ``Config``. What it deliberately does not do: read or write files, or score anything
(:mod:`landrelease.oof_io`).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from landrelease.evaluation import CrossValidation, FoldFit
from landrelease.sampling import KIND_COL, LABEL_COL, LABEL_STATE_COL, RECORDS_COL

#: Fold models live in this directory inside the models directory, beside the final models.
FOLDS_DIR = "folds"
#: The fold assignment of a run, written once beside its fold models.
ASSIGNMENT_NAME = "assignment.json"
ASSIGNMENT_SCHEMA = "landrelease/oof_assignment/1"

#: The fold recorded for a row, block or record of a fold that was never scored.
SKIPPED_FOLD = -1

#: The rules that choose a cell's fold, in order of precedence (owner, 2026-10-19).
RECORD, MIXED, BLOCK, NEAREST = "record", "mixed", "block", "nearest"
RULES = (RECORD, MIXED, BLOCK, NEAREST)


class FoldModelError(RuntimeError):
    """Raised when fold models or a fold assignment do not belong to the run being scored."""


OOF_COLUMNS = ["run_id", "model", "fold", "sample_id", "label", "label_state", "kind", "x", "y", "probability"]

#: What a fold bundle copies from its final model's bundle: enough to load, check and score it.
#: Not the metrics, the importances or the label counts - those describe the final model.
FOLD_BUNDLE_KEYS = (
    "model_name",
    "feature_set",
    "feature_columns",
    "feature_spec",
    "crs",
    "positive_label_states",
    "run_id",
    "threshold",
    "risk_thresholds",
    "resolved_inputs",
    "input_digests",
    "landrelease_version",
)


def oof_frame(run: CrossValidation, frame: pd.DataFrame, model_name: str, run_id: str) -> pd.DataFrame:
    """One row per held-out sample of every scored fold, in the columns of :data:`OOF_COLUMNS`.

    ``frame`` is the table the cross-validation indexed into - the usable rows, in the same order.
    A sample in a skipped fold has no row: no model held it out and scored it.
    """
    parts = [_fold_rows(fit, frame, model_name, run_id) for fit in run.fits if fit.probability is not None]
    if not parts:
        return pd.DataFrame(columns=OOF_COLUMNS)
    return pd.concat(parts, ignore_index=True)[OOF_COLUMNS]


def _fold_rows(fit: FoldFit, frame: pd.DataFrame, model_name: str, run_id: str) -> pd.DataFrame:
    rows = frame.iloc[fit.test_idx]
    return pd.DataFrame(
        {
            "run_id": run_id,
            "model": model_name,
            "fold": np.full(len(rows), fit.fold, dtype=np.int64),
            "sample_id": rows["sample_id"].to_numpy(),
            "label": rows[LABEL_COL].to_numpy(dtype=np.int64),
            "label_state": _text_column(rows, LABEL_STATE_COL),
            "kind": _text_column(rows, KIND_COL),
            # Where the sample lies, so the cell it falls in can be found from this file alone.
            "x": rows["x"].to_numpy(dtype="float64"),
            "y": rows["y"].to_numpy(dtype="float64"),
            "probability": np.asarray(fit.probability, dtype="float64"),
        }
    )


def _text_column(rows: pd.DataFrame, column: str) -> np.ndarray:
    """The column as text, or nulls when the table predates it - never an invented value."""
    if column not in rows.columns:
        return np.full(len(rows), None, dtype=object)
    return rows[column].astype(str).to_numpy(dtype=object)


def fold_bundle(final_bundle: dict[str, Any], fit: FoldFit) -> dict[str, Any]:
    """The bundle persisted for one fold model: the final bundle's identity, this fold's model."""
    return {
        **{key: final_bundle[key] for key in FOLD_BUNDLE_KEYS if key in final_bundle},
        "model": fit.model,
        "fold": fit.fold,
        "n_test_rows": len(fit.test_idx),
    }


def fold_assignment(
    run: CrossValidation,
    frame: pd.DataFrame,
    anchor: tuple[float, float],
    block_size_m: float,
    run_id: str,
) -> dict[str, Any]:
    """Which fold held out each block and each hazard record, with the grid that cut the blocks.

    ``anchor`` is the lower-left corner the blocks were cut from - the minimum sample ``x`` and
    ``y`` at sampling time, which the block ids do not store. A block or record of a skipped fold
    is recorded with :data:`SKIPPED_FOLD`, so a later stage can tell "held out, never scored"
    from "never sampled". ``records`` is ``None`` when the table carries no record keys.

    Raises when a block or a record holds rows of two folds: the split would not have kept it
    whole, and nothing downstream could say which model never saw it.
    """
    folds = _fold_of_row(run, len(frame))
    ax, ay = (float(v) for v in anchor)
    bx = np.floor((frame["x"].to_numpy(dtype="float64") - ax) / block_size_m).astype(np.int64)
    by = np.floor((frame["y"].to_numpy(dtype="float64") - ay) / block_size_m).astype(np.int64)
    blocks = _one_fold_each(zip(zip(bx.tolist(), by.tolist()), folds.tolist()), "block")
    records = None
    if RECORDS_COL in frame.columns:
        keyed = ((str(record), fold) for keys, fold in zip(frame[RECORDS_COL], folds.tolist()) for record in keys)
        records = _one_fold_each(keyed, "record")
    return {
        "schema": ASSIGNMENT_SCHEMA,
        "run_id": run_id,
        "block_size_m": float(block_size_m),
        "anchor": [ax, ay],
        "scored_folds": sorted(fit.fold for fit in run.fits),
        "skipped_folds": sorted(fold for fold, _ in run.skipped),
        "rows_in_skipped_folds": int(sum(len(idx) for _, idx in run.skipped)),
        "blocks": [[x, y, fold] for (x, y), fold in sorted(blocks.items())],
        "records": None if records is None else dict(sorted(records.items())),
    }


def _fold_of_row(run: CrossValidation, n_rows: int) -> np.ndarray:
    folds = np.full(n_rows, SKIPPED_FOLD, dtype=np.int64)
    for fit in run.fits:
        folds[fit.test_idx] = fit.fold
    return folds


def _one_fold_each(pairs: Iterable[tuple[Hashable, int]], what: str, of: str = "folds") -> dict[Hashable, int]:
    """``{key: fold}`` (or group), refusing a key seen in two."""
    out: dict[Hashable, int] = {}
    for key, fold in pairs:
        seen = out.setdefault(key, fold)
        if seen != fold:
            raise ValueError(
                f"{what} {key!r} holds rows of {of} {seen} and {fold}: the split did not keep it whole, "
                f"so no single fold model can be said to have never seen it"
            )
    return out


# --------------------------------------------------------------------------- the cell-to-fold rule


def assign_cells(x: np.ndarray, y: np.ndarray, assignment: dict[str, Any], touches: pd.DataFrame) -> pd.DataFrame:
    """The rule that decided each cell's fold, and that fold - :data:`SKIPPED_FOLD` when unassessed.

    In order of precedence (owner, 2026-10-19):

    1. ``record`` - the cell touches sampled hazard records, all held out by one fold;
    2. ``mixed`` - they were held out by several folds: the fold of the record with the largest
       intersection in the cell, ties by record id;
    3. ``block`` - otherwise the fold of the cell's own block, when that block holds samples;
    4. ``nearest`` - otherwise the fold of the nearest block holding samples, by distance between
       block centres, ties by the block's position in ``assignment["blocks"]``.

    A rule that lands on a skipped fold leaves the cell unassessed: every remaining model trained
    on that ground. ``touches`` holds one row per (``cell`` position, ``record_id``, ``area_m2``)
    with positive area; records the assignment does not list were never sampled and are ignored.
    """
    rule, fold = _assign(x, y, assignment, touches)
    return pd.DataFrame({"rule": rule, "fold": fold})


def group_assignment(
    frame: pd.DataFrame, anchor: tuple[float, float], block_size_m: float, groups: np.ndarray
) -> dict[str, Any]:
    """Which cross-validation group holds each block and each hazard record - :func:`fold_assignment` for groups.

    A split's fold assignment is this with every group replaced by its fold, so a cell assigned once to a group
    (:func:`assign_cell_groups`) has its fold in any split of the same groups. Raises when a block or a record holds
    rows of two groups, which grouping by connected components never produces.
    """
    groups = np.asarray(groups, dtype=np.int64)
    ax, ay = (float(v) for v in anchor)
    bx = np.floor((frame["x"].to_numpy(dtype="float64") - ax) / block_size_m).astype(np.int64)
    by = np.floor((frame["y"].to_numpy(dtype="float64") - ay) / block_size_m).astype(np.int64)
    blocks = _one_fold_each(zip(zip(bx.tolist(), by.tolist()), groups.tolist()), "block", "groups")
    records = None
    if RECORDS_COL in frame.columns:
        keyed = ((str(record), group) for keys, group in zip(frame[RECORDS_COL], groups.tolist()) for record in keys)
        records = _one_fold_each(keyed, "record", "groups")
    return {
        "block_size_m": float(block_size_m),
        "anchor": [ax, ay],
        "blocks": [[x, y, group] for (x, y), group in sorted(blocks.items())],
        "records": None if records is None else dict(sorted(records.items())),
    }


def assign_cell_groups(x: np.ndarray, y: np.ndarray, assignment: dict[str, Any], touches: pd.DataFrame) -> pd.DataFrame:
    """The rule and the cross-validation group of each cell, by :func:`assign_cells`' precedence.

    ``assignment`` is :func:`group_assignment`'s. The groups are those of the sampling stage, so every cell gets one:
    a cell's fold in any split is then ``group -> fold`` of that split, the answer :func:`assign_cells` gives for it.
    """
    rule, group = _assign(x, y, assignment, touches)
    return pd.DataFrame({"rule": rule, "group": group})


def _assign(
    x: np.ndarray, y: np.ndarray, assignment: dict[str, Any], touches: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """``(rule, label)`` per cell, the label being whatever the assignment lists per block and record."""
    rule = np.full(len(x), "", dtype=object)
    label = np.full(len(x), SKIPPED_FOLD, dtype=np.int64)
    cells, cell_rules, cell_labels = _record_folds(touches, assignment.get("records") or {})
    rule[cells], label[cells] = cell_rules, cell_labels

    size = float(assignment["block_size_m"])
    ax, ay = (float(v) for v in assignment["anchor"])
    bx = np.floor((np.asarray(x, dtype="float64") - ax) / size).astype(np.int64)
    by = np.floor((np.asarray(y, dtype="float64") - ay) / size).astype(np.int64)
    blocks = np.asarray(assignment["blocks"], dtype=np.int64).reshape(-1, 3)

    rest = np.flatnonzero(rule == "")
    position = _block_position(bx[rest], by[rest], blocks)
    found = position >= 0
    rule[rest[found]], label[rest[found]] = BLOCK, blocks[position[found], 2]

    rest = rest[~found]
    rule[rest], label[rest] = NEAREST, _nearest_block_fold(bx[rest], by[rest], blocks)
    return rule, label


def _record_folds(touches: pd.DataFrame, records: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cells decided by rules 1 and 2: their positions, rule names and folds."""
    keyed = touches.assign(fold=touches["record_id"].astype(str).map(records)).dropna(subset=["fold"])
    if keyed.empty:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=object), np.zeros(0, dtype=np.int64)
    keyed = keyed.astype({"fold": np.int64})
    n_folds = keyed.groupby("cell")["fold"].nunique()
    top = keyed.sort_values(["cell", "area_m2", "record_id"], ascending=[True, False, True]).drop_duplicates("cell")
    cells = top["cell"].to_numpy(dtype=np.int64)
    rules = np.where(n_folds.loc[cells].to_numpy() > 1, MIXED, RECORD).astype(object)
    return cells, rules, top["fold"].to_numpy(dtype=np.int64)


def _block_position(bx: np.ndarray, by: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Position of each ``(bx, by)`` in ``blocks``, or -1 where no block holding samples is there."""
    if len(bx) == 0 or len(blocks) == 0:
        return np.full(len(bx), -1, dtype=np.int64)
    lo_x, lo_y = min(bx.min(), blocks[:, 0].min()), min(by.min(), blocks[:, 1].min())
    span = max(by.max(), blocks[:, 1].max()) - lo_y + 1
    keys = pd.Index((blocks[:, 0] - lo_x) * span + (blocks[:, 1] - lo_y))
    return keys.get_indexer((bx - lo_x) * span + (by - lo_y)).astype(np.int64)


def _nearest_block_fold(bx: np.ndarray, by: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Fold of the nearest block holding samples, ties by block position; one query per distinct block."""
    if len(bx) == 0 or len(blocks) == 0:
        return np.full(len(bx), SKIPPED_FOLD, dtype=np.int64)
    distinct, inverse = np.unique(np.column_stack([bx, by]), axis=0, return_inverse=True)
    points = distinct.astype("float64")
    tree = cKDTree(blocks[:, :2].astype("float64"))
    nearest, _ = tree.query(points, k=1)
    # Block indices are integers, so two different distances differ by far more than this margin,
    # and every block at exactly the nearest distance comes back - the tie the rule breaks by position.
    tied = tree.query_ball_point(points, r=nearest + 1e-9)
    chosen = np.fromiter((min(candidates) for candidates in tied), dtype=np.int64, count=len(distinct))
    return blocks[chosen, 2][inverse.reshape(-1)]


def rule_counts(cells: pd.DataFrame, hazard_area_m2: np.ndarray) -> dict[str, dict[str, Any]]:
    """Per rule: the cells it decided, how many it left unassessed, and their hazard area."""
    rules = cells["rule"].to_numpy()
    unassessed = cells["fold"].to_numpy() == SKIPPED_FOLD
    area = np.asarray(hazard_area_m2, dtype="float64")
    return {
        rule: {
            "cells": int((rules == rule).sum()),
            "unassessed": int(((rules == rule) & unassessed).sum()),
            "hazard_area_m2": float(area[rules == rule].sum()),
        }
        for rule in RULES
    }

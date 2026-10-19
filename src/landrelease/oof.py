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
  cell's ground.

Like :mod:`landrelease.evaluation` and :mod:`landrelease.areal`, it holds pure functions: no I/O
and no ``Config``. What it deliberately does not do: write files (:mod:`landrelease.oof_io`), or
decide which model scores a grid cell - that rule needs the grid and the hazard layer, and is
applied at prediction time.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from landrelease.evaluation import CrossValidation, FoldFit
from landrelease.sampling import KIND_COL, LABEL_COL, LABEL_STATE_COL, RECORDS_COL

#: Fold models live in this directory inside the models directory, beside the final models.
FOLDS_DIR = "folds"
#: The fold assignment of a run, written once beside its fold models.
ASSIGNMENT_NAME = "assignment.json"
ASSIGNMENT_SCHEMA = "landrelease/oof_assignment/1"

#: The fold recorded for a row, block or record of a fold that was never scored.
SKIPPED_FOLD = -1

OOF_COLUMNS = ["run_id", "model", "fold", "sample_id", "label", "label_state", "kind", "probability"]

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


def _one_fold_each(pairs: Iterable[tuple[Hashable, int]], what: str) -> dict[Hashable, int]:
    """``{key: fold}``, refusing a key seen in two folds."""
    out: dict[Hashable, int] = {}
    for key, fold in pairs:
        seen = out.setdefault(key, fold)
        if seen != fold:
            raise ValueError(
                f"{what} {key!r} holds rows of folds {seen} and {fold}: the split did not keep it whole, "
                f"so no single fold model can be said to have never seen it"
            )
    return out

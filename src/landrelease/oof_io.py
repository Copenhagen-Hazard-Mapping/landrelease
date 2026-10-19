# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reading and writing the out-of-fold artefacts, so :mod:`landrelease.oof` can stay pure.

Fold models are written here too, but through the pipeline's digest-writing model writer - the
one path by which this project pickles anything. What it deliberately does not do: decide what a
fold bundle holds or which fold held out what (:mod:`landrelease.oof`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from landrelease import oof
from landrelease.config import Config
from landrelease.evaluation import CrossValidation
from landrelease.sampling import BLOCK_COL, RECORDS_COL

log = logging.getLogger(__name__)


def write_oof_predictions(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    log.info("out-of-fold probabilities: %d row(s) -> %s", len(frame), path)
    return path


def write_assignment(assignment: dict[str, Any], path: Path) -> Path:
    """Strict JSON, floats **unrounded**: the anchor must reproduce every block exactly.

    The artefact writer rounds to six decimals, and a sample sitting on the minimum ``x`` would
    then fall a micrometre west of the anchor and into the block beside its own.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(assignment, allow_nan=False, indent=1) + "\n")
    return path


def with_record_keys(features: pd.DataFrame, samples_path: Path) -> pd.DataFrame:
    """``features`` with each sample's hazard-record keys, read from the samples when it lacks them.

    The feature table does not carry the keys; ``samples.parquet`` does. They are joined on
    ``sample_id`` only when the two files describe the same points - ``sample_id`` is a row
    number, so a samples file from another sampling run would match by id and be wrong. Without
    them the table is returned unchanged and the fold assignment records no records.
    """
    if RECORDS_COL in features.columns:
        return features
    if not samples_path.exists():
        log.warning("no samples file at %s: the fold assignment will carry no hazard-record keys", samples_path)
        return features
    samples = pd.read_parquet(samples_path).set_index("sample_id")
    if RECORDS_COL not in samples.columns or not samples.index.is_unique:
        log.warning(
            "%s carries no %r column: the fold assignment will carry no hazard-record keys", samples_path, RECORDS_COL
        )
        return features
    ids = features["sample_id"]
    same_points = ids.isin(samples.index).all() and np.array_equal(
        samples.loc[ids, ["x", "y"]].to_numpy(dtype="float64"), features[["x", "y"]].to_numpy(dtype="float64")
    )
    if not same_points:
        log.warning(
            "%s does not describe the points of the feature table - re-run `features`; the fold assignment "
            "will carry no hazard-record keys",
            samples_path,
        )
        return features
    return features.assign(**{RECORDS_COL: samples.loc[ids, RECORDS_COL].to_numpy()})


def write_fold_models(models_dir: Path, run: CrossValidation, bundle: dict[str, Any]) -> list[Path]:
    """Each fold's model, digest-checked like the final one, so `predict` can score held-out ground."""
    # Deferred: the pipeline imports this module, and its model writer is the one that records the
    # digest every load verifies. A second writer here would be a second way to pickle a model.
    from landrelease.pipeline import _model_path, _write_model

    folds_dir = models_dir / oof.FOLDS_DIR
    folds_dir.mkdir(parents=True, exist_ok=True)
    name = bundle["model_name"]
    return [
        _write_model(oof.fold_bundle(bundle, fit), _model_path(folds_dir, f"{name}_fold{fit.fold}")) for fit in run.fits
    ]


def write_out_of_fold(
    cfg: Config,
    run_id: str,
    features: pd.DataFrame,
    clean: pd.DataFrame,
    runs: dict[str, CrossValidation],
    held_out: list[pd.DataFrame],
) -> None:
    """The out-of-fold probabilities of every model, and the run's fold assignment.

    The split depends on the groups and the labels only, so every model's folds are the same
    and the assignment is written once, from the first. Blocks were cut from every sample at
    sampling time, so the anchor is taken from the whole table when it carries recorded
    blocks, and from the rows that were folded when blocks had to be recomputed here.
    """
    write_oof_predictions(pd.concat(held_out, ignore_index=True), cfg.path("oof_predictions"))
    anchored = features if BLOCK_COL in features.columns else clean
    anchor = (float(anchored["x"].min()), float(anchored["y"].min()))
    first = next(iter(runs.values()))
    assignment = oof.fold_assignment(first, clean, anchor, cfg.evaluation.block_size_m, run_id)
    write_assignment(assignment, cfg.path("models") / oof.FOLDS_DIR / oof.ASSIGNMENT_NAME)
    if first.skipped:
        log.warning(
            "%d sample(s) sit in %d fold(s) that were never scored and have no out-of-fold probability",
            assignment["rows_in_skipped_folds"],
            len(first.skipped),
        )

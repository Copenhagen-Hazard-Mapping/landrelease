# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Reading and writing the out-of-fold artefacts, so :mod:`landrelease.oof` can stay pure.

Fold models are written and read here too, but through the pipeline's digest-checked model writer
and loader - the one path by which this project pickles and unpickles anything. At prediction
time it scores the out-of-fold surface. What it deliberately does not do: decide what a fold
bundle holds, which fold held out what, or which fold scores a cell (:mod:`landrelease.oof`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from landrelease import areal, io, oof, records
from landrelease.config import Config
from landrelease.evaluation import CrossValidation
from landrelease.sampling import BLOCK_COL, LABEL_STATE_COL, RECORDS_COL

#: The label written on the union rows of ``hazard_cells.parquet`` for the scored targets: every
#: hazard record but released land, as the areal metrics score them.
TARGETS = "targets"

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


# --------------------------------------------------------------------------- the surface, at predict


def write_oof_surface(cfg: Config, run_id: str, grid: gpd.GeoDataFrame, feats: pd.DataFrame) -> Path | None:
    """Score every grid cell with the one fold model the rule gives it, for every tabular model.

    ``grid`` and ``feats`` are the prediction grid and its feature table, row for row. Writes
    ``oof_surface.parquet`` (``cell_id``, ``model``, ``rule``, ``fold``, ``score``; ``score`` is NaN
    where the cell is unassessed or has no usable feature) and ``hazard_cells.parquet``. A run
    trained before fold models existed has no assignment: nothing is written, and the log says so.
    """
    path = cfg.path("models") / oof.FOLDS_DIR / oof.ASSIGNMENT_NAME
    if not path.exists():
        log.warning("no fold assignment at %s, so no out-of-fold surface: re-run `train`", path)
        return None
    assignment = json.loads(path.read_text())
    _require_run(assignment.get("run_id"), run_id, path.name)

    squares = areal.cell_squares(grid, cfg.predict.grid_resolution_m)
    touches, hazard_cells, target_area = _hazard_cells(cfg, grid, squares)
    cells = oof.assign_cells(grid["x"].to_numpy(), grid["y"].to_numpy(), assignment, touches)
    for rule, counts in oof.rule_counts(cells, target_area).items():
        log.info("out-of-fold rule %-7s %s", rule, json.dumps(counts))

    surfaces = [
        surface
        for name in cfg.models.enabled
        if (surface := _model_surface(cfg, name, run_id, assignment, grid, cells, feats)) is not None
    ]
    _write_parquet(hazard_cells, cfg.path("hazard_cells"))
    if not surfaces:
        log.warning("no tabular model among %s, so no out-of-fold surface", list(cfg.models.enabled))
        return None
    return _write_parquet(pd.concat(surfaces, ignore_index=True), cfg.path("oof_surface"))


def _require_run(found: object, expected: str, what: str) -> None:
    if found != expected:
        raise oof.FoldModelError(
            f"{what} belongs to run {found!r}, but the models being scored come from run {expected!r}. "
            f"Re-run `train`, so the fold models and the final models come from one run."
        )


def _hazard_cells(
    cfg: Config, grid: gpd.GeoDataFrame, squares: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """``(touches, hazard_cells rows, per-cell target area)`` - all empty without a hazard layer.

    The record rows say which records lie under a cell and how much of each; the union rows say
    how much hazard ground per state, overlaps counted once. Record ids are taken before repair,
    so a record keeps the id it was sampled under even when an empty geometry is dropped.
    """
    columns = ["cell_id", "layer", "record_id", "label_state", "overlap_m2"]
    touches = pd.DataFrame({"cell": np.zeros(0, dtype=np.int64), "record_id": [], "area_m2": []})
    hazards_path = cfg.path("hazards")
    if not hazards_path.exists():
        return touches, pd.DataFrame(columns=columns), np.zeros(len(grid))
    raw = io.read_vec(hazards_path, crs=str(grid.crs))
    hazards, _ = areal.prepare_hazards(raw.assign(_record_id=records.record_ids(raw)))
    cell_idx, hazard_idx, area = areal.hazard_incidence(squares, hazards)
    ids = hazards["_record_id"].to_numpy(dtype=object)[hazard_idx]
    states = hazards[LABEL_STATE_COL].astype(str).to_numpy(dtype=object) if LABEL_STATE_COL in hazards else None
    touches = pd.DataFrame({"cell": cell_idx, "record_id": ids, "area_m2": area})
    cell_ids = grid["cell_id"].to_numpy()
    rows = [
        pd.DataFrame(
            {
                "cell_id": cell_ids[cell_idx],
                "layer": "record",
                "record_id": ids,
                "label_state": None if states is None else states[hazard_idx],
                "overlap_m2": area,
            }
        )
    ]
    targets, _ = areal.split_released_land(hazards)
    unions = {TARGETS: targets} | ({} if states is None else {s: hazards[states == s] for s in sorted(set(states))})
    overlaps = {label: areal.hazard_overlap(squares, subset) for label, subset in unions.items()}
    rows += [_union_rows(cell_ids, label, overlap) for label, overlap in overlaps.items()]
    return touches, pd.concat(rows, ignore_index=True)[columns], overlaps[TARGETS]


def _union_rows(cell_ids: np.ndarray, label: str, overlap: np.ndarray) -> pd.DataFrame:
    touched = np.flatnonzero(overlap > 0.0)
    return pd.DataFrame(
        {
            "cell_id": cell_ids[touched],
            "layer": "union",
            "record_id": None,
            "label_state": label,
            "overlap_m2": overlap[touched],
        }
    )


def _model_surface(
    cfg: Config,
    name: str,
    run_id: str,
    assignment: dict[str, Any],
    grid: gpd.GeoDataFrame,
    cells: pd.DataFrame,
    feats: pd.DataFrame,
) -> pd.DataFrame | None:
    """One model's out-of-fold score per cell, or ``None`` for a graph model (no surface, by decision)."""
    bundles = _fold_bundles(cfg.path("models"), name, run_id, assignment)
    if not bundles:
        return None
    if getattr(next(iter(bundles.values()))["model"], "requires_coords", False):
        log.info("%s is a graph model: no out-of-fold surface (decided 2026-10-19)", name)
        return None
    score = np.full(len(grid), np.nan)
    fold = cells["fold"].to_numpy()
    chunk = max(int(cfg.predict.chunk_size), 1)
    for number, bundle in bundles.items():
        columns = bundle["feature_columns"]
        idx = np.flatnonzero((fold == number) & feats[columns].notna().any(axis=1).to_numpy())
        for start in range(0, len(idx), chunk):
            part = idx[start : start + chunk]
            score[part] = bundle["model"].positive_proba(feats.iloc[part][columns])
    return pd.DataFrame(
        {
            "cell_id": grid["cell_id"].to_numpy(),
            "model": name,
            "rule": cells["rule"].to_numpy(),
            "fold": cells["fold"].to_numpy(),
            "score": score,
        }
    )


def _fold_bundles(models_dir: Path, name: str, run_id: str, assignment: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Every scored fold's bundle for ``name``, each checked to belong to ``run_id``."""
    # Deferred for the reason write_fold_models gives: the loader checks the digest every bundle carries.
    from landrelease.pipeline import _load_model, _model_path

    folds_dir = models_dir / oof.FOLDS_DIR
    bundles: dict[int, dict[str, Any]] = {}
    for number in assignment["scored_folds"]:
        path = _model_path(folds_dir, f"{name}_fold{number}")
        if not path.exists():
            raise oof.FoldModelError(f"{path.name} is missing for run {run_id!r}. Re-run `train`.")
        bundles[number] = _load_model(path)
        _require_run(bundles[number].get("run_id"), run_id, path.name)
    return bundles


def _write_parquet(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    log.info("%d row(s) -> %s", len(frame), path)
    return path

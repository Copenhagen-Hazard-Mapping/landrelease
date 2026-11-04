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

from landrelease import areal, io, oof, oof_metrics, records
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


# --------------------------------------------------------------------------- the surface, at predict


def write_oof_surface(
    cfg: Config, run_id: str, grid: gpd.GeoDataFrame, feats: pd.DataFrame
) -> oof_metrics.OofSurface | None:
    """Score every grid cell with the one fold model the rule gives it, for every tabular model.

    ``grid`` and ``feats`` are the prediction grid and its feature table, row for row. Writes
    ``oof_surface.parquet`` (``cell_id``, ``model``, ``rule``, ``fold``, ``score``; ``score`` is NaN
    where the cell is unassessed or has no usable feature) and ``hazard_cells.parquet``, and returns
    what the metrics read; both files carry ``run_id`` as their first column. A run trained before fold
    models existed has no assignment: nothing is written, and the log says so.
    """
    path = cfg.path("models") / oof.FOLDS_DIR / oof.ASSIGNMENT_NAME
    if not path.exists():
        log.warning("no fold assignment at %s, so no out-of-fold surface: re-run `train`", path)
        return None
    assignment = json.loads(path.read_text())
    _require_run(assignment.get("run_id"), run_id, path.name)

    squares = areal.cell_squares(grid, cfg.predict.grid_resolution_m)
    hazards, hazard_cells = _hazard_cells(cfg, grid, squares)
    cells = oof.assign_cells(grid["x"].to_numpy(), grid["y"].to_numpy(), assignment, hazard_cells.touches)
    for rule, counts in oof.rule_counts(cells, hazard_cells.overlaps[oof_metrics.TARGETS]).items():
        log.info("out-of-fold rule %-7s %s", rule, json.dumps(counts))

    scores: dict[str, np.ndarray] = {}
    not_computed: list[str] = []
    for name in cfg.models.enabled:
        score = _model_scores(cfg, name, run_id, assignment, cells, feats)
        if score is None:
            not_computed.append(name)
        else:
            scores[name] = score
    _write_parquet(_hazard_rows(grid["cell_id"].to_numpy(), hazard_cells), cfg.path("hazard_cells"), run_id)
    if not scores:
        log.warning("no tabular model among %s, so no out-of-fold surface", list(cfg.models.enabled))
        return None
    _write_parquet(_surface_rows(grid["cell_id"].to_numpy(), cells, scores), cfg.path("oof_surface"), run_id)
    samples_path = cfg.path("oof_predictions")
    samples = pd.read_parquet(samples_path) if samples_path.exists() else pd.DataFrame(columns=oof.OOF_COLUMNS)
    return oof_metrics.OofSurface(grid, hazards, hazard_cells, cells, scores, samples, not_computed)


def _require_run(found: object, expected: str, what: str) -> None:
    if found != expected:
        raise oof.FoldModelError(
            f"{what} belongs to run {found!r}, but the models being scored come from run {expected!r}. "
            f"Re-run `train`, so the fold models and the final models come from one run."
        )


def _hazard_cells(
    cfg: Config, grid: gpd.GeoDataFrame, squares: np.ndarray
) -> tuple[gpd.GeoDataFrame, oof_metrics.HazardCells]:
    """The hazards as scored, and their incidence over the cells - empty without a hazard layer.

    Record ids are taken before repair, so a record keeps the id it was sampled under even when an
    empty geometry is dropped.
    """
    hazards_path = cfg.path("hazards")
    if not hazards_path.exists():
        hazards = gpd.GeoDataFrame(geometry=[], crs=grid.crs)
        return hazards, oof_metrics.hazard_cells(squares, hazards, np.zeros(0, dtype=object))
    raw = io.read_vec(hazards_path, crs=str(grid.crs), assume_crs=cfg.declared_crs("hazards"))
    hazards, _ = areal.prepare_hazards(raw.assign(_record_id=records.record_ids(raw)))
    return hazards, oof_metrics.hazard_cells(squares, hazards, hazards["_record_id"].to_numpy(dtype=object))


def _hazard_rows(cell_ids: np.ndarray, cells: oof_metrics.HazardCells) -> pd.DataFrame:
    """``hazard_cells.parquet``: ``record`` rows per touching record, ``union`` rows per union label.

    A record touching no cell gets one ``untouched`` row (``cell_id`` -1, no overlap), so the file
    names every record the areal figures count - those outside the grid included.
    """
    touches = cells.touches
    untouched = cells.records[~cells.records["record_id"].isin(set(touches["record_id"]))]
    rows = [
        pd.DataFrame(
            {
                "cell_id": cell_ids[touches["cell"].to_numpy(dtype=np.int64)],
                "layer": "record",
                "record_id": touches["record_id"].to_numpy(dtype=object),
                "label_state": touches["label_state"].to_numpy(dtype=object),
                "overlap_m2": touches["area_m2"].to_numpy(dtype="float64"),
            }
        )
    ]
    rows.append(
        pd.DataFrame(
            {
                "cell_id": np.full(len(untouched), -1, dtype=cell_ids.dtype),
                "layer": "untouched",
                "record_id": untouched["record_id"].to_numpy(dtype=object),
                "label_state": untouched["label_state"].to_numpy(dtype=object),
                "overlap_m2": np.zeros(len(untouched)),
            }
        )
    )
    for label, overlap in cells.overlaps.items():
        touched = np.flatnonzero(overlap > 0.0)
        rows.append(
            pd.DataFrame(
                {
                    "cell_id": cell_ids[touched],
                    "layer": "union",
                    "record_id": None,
                    "label_state": label,
                    "overlap_m2": overlap[touched],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _surface_rows(cell_ids: np.ndarray, cells: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "cell_id": cell_ids,
                    "model": name,
                    "rule": cells["rule"].to_numpy(),
                    "fold": cells["fold"].to_numpy(),
                    "score": score,
                }
            )
            for name, score in scores.items()
        ],
        ignore_index=True,
    )


def _model_scores(
    cfg: Config,
    name: str,
    run_id: str,
    assignment: dict[str, Any],
    cells: pd.DataFrame,
    feats: pd.DataFrame,
) -> np.ndarray | None:
    """One model's out-of-fold score per cell, or ``None`` for a graph model (no surface, by decision)."""
    bundles = _fold_bundles(cfg.path("models"), name, run_id, assignment)
    if not bundles:
        return None
    if getattr(next(iter(bundles.values()))["model"], "requires_coords", False):
        log.info("%s is a graph model: no out-of-fold surface (decided 2026-10-19)", name)
        return None
    score = np.full(len(cells), np.nan)
    fold = cells["fold"].to_numpy()
    chunk = max(int(cfg.predict.chunk_size), 1)
    for number, bundle in bundles.items():
        columns = bundle["feature_columns"]
        idx = np.flatnonzero((fold == number) & feats[columns].notna().any(axis=1).to_numpy())
        for start in range(0, len(idx), chunk):
            part = idx[start : start + chunk]
            score[part] = bundle["model"].positive_proba(feats.iloc[part][columns])
    return score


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


def _write_parquet(frame: pd.DataFrame, path: Path, run_id: str) -> Path:
    """``frame`` with ``run_id`` as its first column: file names carry no run id, so the file does."""
    frame.insert(0, "run_id", pd.Categorical([run_id] * len(frame)))
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    log.info("%d row(s) -> %s", len(frame), path)
    return path

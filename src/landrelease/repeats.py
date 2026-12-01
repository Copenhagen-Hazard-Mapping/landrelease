# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Item 1's repeats: the base run's samples refitted under other fold and model seeds, scored out of fold.

A repeat answers one question: how far does a figure move when only the split and the model seed change? It never
resamples. It reads the base run's samples and sample features (their sha256 recorded and checked by every task) and
the cell-feature cache (:mod:`landrelease.cell_features`), and it uses the pipeline's own code for everything it
computes: :func:`evaluation.fit_folds` for the folds, the scoring loop of ``oof_io._model_scores`` for the cells,
:func:`oof.assign_cells` for each cell's rule and fold, and :func:`oof_metrics.report` for ``oof_metrics.json``.
It fits no final model, writes no prediction layer, no final surface, no areal metrics and no heat map.

Three modes (plan section 4): **seeded** sets ``evaluation.fold_seed`` and ``models.seed`` to the seed; **legacy**
sets neither, so it must give the base run's ``oof_metrics.json``; **model-seed-only** keeps the legacy folds and
sets ``models.seed`` alone, for the random forest. Every model runs on one thread (``n_jobs = 1``, set on the
estimator here, never in the config or its fingerprint; owner, 2026-11-24).

The work is split into three tasks, each run in its own process by :mod:`landrelease.repeat_runner`:

* :func:`prepare`, once per set: each cell's cross-validation group (:func:`oof.assign_cell_groups`) and the hazard
  ground of each group (:func:`oof_metrics.hazard_ground_by_group`) - neither depends on a seed;
* :func:`fit`, per (seed, model): the folds, the held-out samples' probabilities and every cell's out-of-fold
  score, the cell's fold taken as ``group -> fold`` of this split;
* :func:`assemble`, per seed: :func:`oof.assign_cells` gives each cell's rule and fold, and the fold must equal the
  one :func:`fit` scored with, else the repeat fails; then the report and the repeat's files, ``sites.parquet`` for
  the bootstrap over sites (:mod:`landrelease.site_bootstrap`) among them. A legacy repeat also writes
  ``oof_surface.parquet`` (:func:`write_surface`), so that the comparison with the base run can check its scores.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj

from landrelease import areal, oof, oof_io, oof_metrics, site_bootstrap
from landrelease import cell_features as CF
from landrelease import evaluation as E
from landrelease import features as F
from landrelease.artefacts import _write_json, library_versions
from landrelease.config import Config
from landrelease.digest import sha256
from landrelease.models import Model, build_model, estimator_params, model_seed
from landrelease.pipeline import Pipeline
from landrelease.sampling import BLOCK_COL, LABEL_COL, RECORDS_COL

log = logging.getLogger(__name__)

SEEDED, LEGACY, MODEL_SEED_ONLY = "seeded", "legacy", "model_seed_only"
MODES = (SEEDED, LEGACY, MODEL_SEED_ONLY)
#: The model a model-seed-only repeat fits: the only one whose predictions depend on the model seed.
SEED_DEPENDENT_MODEL = "random_forest"
FOLD_BALANCE_SCHEMA = "landrelease/fold_balance/1"
SHARED, PARTS = "shared", "parts"
PREPARED, CELL_GROUPS, GROUND = "prepared.json", "cell_groups.parquet", "ground_by_group.parquet"
SITES, SURFACE = "sites.parquet", "oof_surface.parquet"
#: A legacy repeat's files that ``scripts/compare_metrics.py --repeat-b`` compares, by the path key of the base
#: run's file each is compared with.
COMPARED = {
    "oof_predictions": "oof_predictions.parquet",
    "oof_surface": SURFACE,
    "oof_metrics": "oof_metrics.json",
    "fold_assignment": "assignment.json",
}
M2_PER_KM2 = 1e6
#: The parameter that sets a model's threads. Logistic regression has none: scikit-learn 1.8 ignores its ``n_jobs``
#: and warns that it will be removed, and a binary lbfgs fit runs on one thread anyway.
THREAD_PARAMS = {"random_forest": "n_jobs", "lightgbm": "n_jobs", "xgboost": "n_jobs", "catboost": "thread_count"}
#: Their key paths in ``oof_metrics.json``: set by a repeat, so not failed by ``--repeat-b`` (owner, 2026-11-26).
THREAD_PATHS = frozenset(f"models.{name}.params.{key}" for name, key in THREAD_PARAMS.items())


def repeat_dir_name(seed: int | None) -> str:
    return "legacy" if seed is None else f"seed_{seed}"


def repeat_config(cfg: Config, mode: str, seed: int | None, models: list[str]) -> Config:
    """``cfg`` with the mode's seeds and only ``models`` enabled; every other setting as it was."""
    if mode not in MODES:
        raise ValueError(f"unknown repeat mode {mode!r}; one of {MODES}")
    evaluation = dataclasses.replace(cfg.evaluation, fold_seed=seed if mode == SEEDED else None)
    pinned = [name for name in cfg.models.pinned if name in models]
    chosen = dataclasses.replace(cfg.models, enabled=list(models), pinned=pinned, seed=None if mode == LEGACY else seed)
    return dataclasses.replace(cfg, evaluation=evaluation, models=chosen)


# --------------------------------------------------------------------------- shared inputs


@dataclasses.dataclass(frozen=True)
class Rows:
    """The training table exactly as ``Pipeline.run_training`` builds it."""

    clean: pd.DataFrame
    spec: F.FeatureSpec
    groups: np.ndarray
    grid: E.BlockGrid | None
    anchor: tuple[float, float]


def training_rows(pipe: Pipeline) -> Rows:
    cfg = pipe.cfg
    spec = F.feature_spec(cfg, cfg.features.feature_set)
    features = oof_io.with_record_keys(F.load_features(cfg), cfg.path("samples"))
    clean = pipe._usable_rows(features, spec)
    groups = pipe._block_groups(clean)
    anchored = features if BLOCK_COL in features.columns else clean  # as oof_io.write_out_of_fold anchors
    anchor = (float(anchored["x"].min()), float(anchored["y"].min()))
    return Rows(clean, spec, groups, pipe._block_grid(clean, groups), anchor)


def require_samples(cfg: Config, set_dir: Path) -> None:
    """Refuse to go on when the samples are no longer the bytes :func:`prepare` recorded."""
    recorded = json.loads((set_dir / SHARED / PREPARED).read_text())["samples_sha256"]
    if sha256(cfg.path("samples")) != recorded:
        raise ValueError("the samples file changed since this repeat set began; start a new set")


def prepare(cfg: Config, set_dir: Path) -> None:
    """Each cell's group and each group's hazard ground, once per set; and the samples' sha256."""
    pipe = Pipeline(cfg)
    shared = set_dir / SHARED
    shared.mkdir(parents=True, exist_ok=False)
    samples_sha = sha256(cfg.path("samples"))
    rows = training_rows(pipe)
    grid = _cached_grid(cfg)
    squares = areal.cell_squares(grid, cfg.predict.grid_resolution_m)
    hazards, cells = oof_io._hazard_cells(cfg, grid, squares)
    assignment = oof.group_assignment(rows.clean, rows.anchor, cfg.evaluation.block_size_m, rows.groups)
    by_group = oof.assign_cell_groups(grid["x"].to_numpy(), grid["y"].to_numpy(), assignment, cells.touches)
    by_group[["group"]].to_parquet(shared / CELL_GROUPS, index=False)
    targets = areal.split_released_land(hazards)[0]
    ids = targets["_record_id"].astype(str).to_numpy() if len(targets) else np.zeros(0, dtype=object)
    ground = oof_metrics.hazard_ground_by_group(squares, targets, ids, assignment["records"] or {})
    ground.groupby("group", as_index=False)["area_m2"].sum().to_parquet(shared / GROUND, index=False)
    (shared / PREPARED).write_text(json.dumps({"samples_sha256": samples_sha, "n_cells": len(grid)}))
    log.info("repeat set prepared: %d cell(s), %d group(s) with hazard ground", len(grid), len(ground))


# --------------------------------------------------------------------------- one model of one seed


def _one_thread(model: Model) -> Model:
    """The model on one thread (owner, 2026-11-24): parallelism is across repeats, not inside one."""
    key = THREAD_PARAMS.get(model.name)
    if key is not None:
        model.estimator.set_params(**{key: 1})
    return model


def _cached_grid(cfg: Config) -> gpd.GeoDataFrame:
    """The cached grid in the run's CRS as ``predict`` names it: parquet keeps the CRS, but not its spelling."""
    grid = CF.load_grid(cfg)
    crs = Pipeline(cfg).crs
    if grid.crs is None or not pyproj.CRS(grid.crs).equals(pyproj.CRS(crs)):
        raise ValueError("the cell-feature cache's grid is in another CRS than this run; rebuild the cache")
    return grid.set_crs(crs, allow_override=True)


def _row_folds(run: E.CrossValidation, n_rows: int) -> np.ndarray:
    """Each row's fold by its number in the split, skipped folds included."""
    fold = np.full(n_rows, oof.SKIPPED_FOLD, dtype=np.int64)
    for fit in run.fits:
        fold[fit.test_idx] = fit.fold
    for number, idx in run.skipped:
        fold[idx] = number
    return fold


def _cell_folds(set_dir: Path, groups: np.ndarray, row_folds: np.ndarray, scored: list[int]) -> np.ndarray:
    """Each cell's fold as ``group -> fold`` of this split; unassessed where the fold was skipped."""
    fold_of_group = pd.Series(row_folds, index=groups).groupby(level=0).first()
    fold_of_group[~fold_of_group.isin(scored)] = oof.SKIPPED_FOLD
    cell_groups = pd.read_parquet(set_dir / SHARED / CELL_GROUPS)["group"]
    return cell_groups.map(fold_of_group).fillna(oof.SKIPPED_FOLD).to_numpy(dtype=np.int64)


def _cell_scores(
    cfg: Config, run: E.CrossValidation, cell_fold: np.ndarray, columns: list[str], used: list[str]
) -> np.ndarray:
    """Every cell scored by its fold's model: ``oof_io._model_scores``' loop, the models taken from ``run``.

    A cell is scored where any of the set's ``columns`` holds a value, as for the full model, so that a baseline on a
    subset (``used``) assesses the same cells; its model imputes what the subset lacks.
    """
    _, feats = CF.load(cfg)
    usable = feats[columns].notna().any(axis=1).to_numpy()
    score = np.full(len(feats), np.nan)
    chunk = max(int(cfg.predict.chunk_size), 1)
    for fit in run.fits:
        idx = np.flatnonzero((cell_fold == fit.fold) & usable)
        for start in range(0, len(idx), chunk):
            part = idx[start : start + chunk]
            score[part] = fit.model.positive_proba(feats.iloc[part][used])
    return score


def _used(cfg: Config, rows: Rows, columns: list[str] | None) -> list[str]:
    """The columns a model sees: the set's, or a baseline's subset of them in the set's order."""
    return rows.spec.columns if columns is None else F.feature_spec(cfg, cfg.features.feature_set, columns).columns


def _fit_folds(cfg: Config, rows: Rows, model: str, columns: list[str] | None = None) -> E.CrossValidation:
    """``Pipeline.run_training``'s call of :func:`evaluation.fit_folds`, on one thread and without importance.

    ``columns``, a subset of the set's, is what a baseline's model sees; the rows stay those of the full set.
    """

    def factory() -> Model:
        return _one_thread(build_model(cfg, model, cfg.features.feature_set, columns))

    return fold_split(cfg, rows, factory, _used(cfg, rows, columns))


def fold_split(cfg: Config, rows: Rows, factory: Callable[[], Any], used: list[str]) -> E.CrossValidation:
    """:func:`evaluation.fit_folds` on ``rows``, ``factory``'s models seeing ``used``: the split of this seed."""
    clean = rows.clean
    return E.fit_folds(
        factory,
        clean[used],
        clean[LABEL_COL].to_numpy(),
        rows.groups,
        n_splits=cfg.evaluation.n_splits,
        grid=rows.grid,
        block_buffer_m=cfg.evaluation.block_buffer_m,
        threshold=cfg.evaluation.threshold,
        coords=clean[["x", "y"]].to_numpy(dtype="float64"),
        seed=model_seed(cfg),
        fold_seed=cfg.evaluation.fold_seed,
    )


def fit(
    cfg: Config, set_dir: Path, repeat_dir: Path, model: str, run_id: str, columns: list[str] | None = None
) -> None:
    """One model of one repeat: its folds, its held-out samples and its out-of-fold cell scores, as parts.

    ``columns``: a baseline's feature subset (Gate 2 item 2), recorded with the parts.
    """
    require_samples(cfg, set_dir)
    rows = training_rows(Pipeline(cfg))
    run = _fit_folds(cfg, rows, model, columns)
    used = _used(cfg, rows, columns)
    params = estimator_params(run.fits[0].model.estimator) if run.fits else {}
    write_parts(
        cfg,
        Fitted(set_dir, repeat_dir, rows, run, model, run_id),
        lambda cell_fold: _cell_scores(cfg, run, cell_fold, rows.spec.columns, used),
        {"params": params} | ({} if columns is None else {"columns": used}),
    )


@dataclasses.dataclass(frozen=True)
class Fitted:
    """One model's split of one repeat, and where its parts go."""

    set_dir: Path
    repeat_dir: Path
    rows: Rows
    run: E.CrossValidation
    model: str
    run_id: str


def write_parts(
    cfg: Config, fitted: Fitted, cell_scores: Callable[[np.ndarray], np.ndarray], extra: dict[str, Any]
) -> None:
    """A model's parts: held-out samples, each cell's fold and ``cell_scores(cell_fold)``, the record, the folds.

    ``extra`` goes into the record: the model's ``params``, and a baseline's ``columns``.
    """
    set_dir, rows, run, model, run_id = fitted.set_dir, fitted.rows, fitted.run, fitted.model, fitted.run_id
    clean = rows.clean
    parts = fitted.repeat_dir / PARTS
    parts.mkdir(parents=True, exist_ok=True)
    oof.oof_frame(run, clean, model, run_id).to_parquet(parts / f"{model}.samples.parquet", index=False)
    row_folds = _row_folds(run, len(clean))
    scored = sorted(fit.fold for fit in run.fits)
    graph = bool(run.fits) and run.fits[0].model.requires_coords
    if not graph:  # a graph model has no out-of-fold surface, by decision (2026-10-19)
        cell_fold = _cell_folds(set_dir, rows.groups, row_folds, scored)
        pd.DataFrame({"fold": cell_fold, "score": cell_scores(cell_fold)}).to_parquet(
            parts / f"{model}.cells.parquet", index=False
        )
    ground = pd.read_parquet(set_dir / SHARED / GROUND)
    record = {
        **extra,
        "assignment": oof.fold_assignment(run, clean, rows.anchor, cfg.evaluation.block_size_m, run_id),
        "fold_balance": fold_balance(
            clean,
            rows.groups,
            row_folds,
            dict(zip(ground["group"].tolist(), ground["area_m2"].tolist(), strict=True)),
            (run.n_splits, scored),
            run_id,
        ),
        "graph": graph,
    }
    (parts / f"{model}.json").write_text(json.dumps(record))
    folds_frame = pd.DataFrame(
        {
            "sample_id": clean["sample_id"].to_numpy(),
            "group": rows.groups,
            "fold": row_folds,
            LABEL_COL: clean[LABEL_COL],
        }
    )
    folds_frame.to_parquet(parts / f"{model}.folds.parquet", index=False)


# --------------------------------------------------------------------------- fold balance


def fold_balance(
    frame: pd.DataFrame,
    groups: np.ndarray,
    row_folds: np.ndarray,
    ground_m2: dict[int, float],
    split: tuple[int, list[int]],
    run_id: str,
) -> dict[str, Any]:
    """Per fold: rows, positives, sites and hazard ground held out, and each as a share of the total.

    A site is a hazard record with a positive row in the fold. Hazard ground is the ground of the groups whose rows
    the fold holds (:func:`oof_metrics.hazard_ground_by_group`); the ground no sampled record covers
    (:data:`oof_metrics.UNSAMPLED_GROUP`) is reported once, beside the folds, and counts in the total. ``split`` is
    ``(n_splits, the scored folds)``; ``frame`` gives each row's label and, where it has them, its hazard records.
    """
    n_splits, scored = split
    labels = frame[LABEL_COL].to_numpy()
    records = frame[RECORDS_COL].to_numpy() if RECORDS_COL in frame.columns else np.full(len(frame), None)
    rows = []
    for number in range(n_splits):
        held = row_folds == number
        positive_keys = records[held & (labels == 1)]
        sites = {str(r) for keys in positive_keys if keys is not None for r in keys}
        ground = sum(ground_m2.get(int(g), 0.0) for g in np.unique(np.asarray(groups)[held]))
        rows.append(
            {
                "fold": number,
                "scored": number in scored,
                "rows": int(held.sum()),
                "positives": int((labels[held] == 1).sum()),
                "sites": len(sites),
                "hazard_ground_km2": ground / M2_PER_KM2,
            }
        )
    unsampled = ground_m2.get(oof_metrics.UNSAMPLED_GROUP, 0.0) / M2_PER_KM2
    totals = {column: sum(r[column] for r in rows) for column in ("rows", "positives", "sites")}
    totals["hazard_ground_km2"] = sum(r["hazard_ground_km2"] for r in rows) + unsampled
    for row in rows:
        for column in ("rows", "positives", "sites", "hazard_ground_km2"):
            share_column = "hazard_ground_share" if column == "hazard_ground_km2" else f"{column}_share"
            row[share_column] = row[column] / totals[column] if totals[column] else None
    return {
        "schema": FOLD_BALANCE_SCHEMA,
        "run_id": run_id,
        "n_splits": n_splits,
        "folds": rows,
        "totals": totals,
        "unsampled_hazard_ground_km2": unsampled,
    }


# --------------------------------------------------------------------------- one seed's artefacts


def _parts(repeat_dir: Path, models: list[str]) -> dict[str, dict[str, Any]]:
    parts = {name: json.loads((repeat_dir / PARTS / f"{name}.json").read_text()) for name in models}
    first = next(iter(parts.values()))
    for name, part in parts.items():
        for key in ("assignment", "fold_balance"):
            if part[key] != first[key]:
                raise ValueError(
                    f"model {name!r} was split differently from {models[0]!r} ({key}): a repeat is one split"
                )
    return parts


def _require_same_folds(cells: pd.DataFrame, repeat_dir: Path, parts: dict[str, dict[str, Any]]) -> None:
    """The fold each cell was scored with must be the one :func:`oof.assign_cells` gives it."""
    for name, part in parts.items():
        if part["graph"]:
            continue
        scored_with = pd.read_parquet(repeat_dir / PARTS / f"{name}.cells.parquet")["fold"].to_numpy()
        differing = int((scored_with != cells["fold"].to_numpy()).sum())
        if differing:
            raise RuntimeError(f"{differing} cell(s) were scored by another fold than assign_cells gives them ({name})")


@dataclasses.dataclass(frozen=True)
class Gathered:
    """One repeat's parts read back: the surface the report reads, each model's record and the split."""

    surface: oof_metrics.OofSurface
    parts: dict[str, dict[str, Any]]
    assignment: dict[str, Any]
    models: list[str]


def gather(cfg: Config, set_dir: Path, repeat_dir: Path, models: list[str]) -> Gathered:
    """The parts of ``models`` as one surface; every cell's fold checked against :func:`oof.assign_cells`'."""
    require_samples(cfg, set_dir)
    parts = _parts(repeat_dir, models)
    assignment = parts[models[0]]["assignment"]
    grid = _cached_grid(cfg)
    hazards, hazard_cells = oof_io._hazard_cells(cfg, grid, areal.cell_squares(grid, cfg.predict.grid_resolution_m))
    cells = oof.assign_cells(grid["x"].to_numpy(), grid["y"].to_numpy(), assignment, hazard_cells.touches)
    _require_same_folds(cells, repeat_dir, parts)
    scores = {
        name: pd.read_parquet(repeat_dir / PARTS / f"{name}.cells.parquet")["score"].to_numpy()
        for name in models
        if not parts[name]["graph"]
    }
    samples = pd.concat([pd.read_parquet(repeat_dir / PARTS / f"{name}.samples.parquet") for name in models])
    samples = samples.reset_index(drop=True)
    not_computed = [name for name in models if parts[name]["graph"]]
    surface = oof_metrics.OofSurface(grid, hazards, hazard_cells, cells, scores, samples, not_computed)
    return Gathered(surface, parts, assignment, models)


def assemble(cfg: Config, set_dir: Path, repeat_dir: Path, run_id: str) -> oof_metrics.OofSurface:
    """One repeat's ``oof_metrics.json`` and the rest of its files, from its models' parts; returns its surface."""
    gathered = gather(cfg, set_dir, repeat_dir, list(cfg.models.enabled))
    threshold = cfg.evaluation.threshold
    body = oof_metrics.report(gathered.surface, step_m=cfg.predict.grid_resolution_m, threshold=threshold)
    sites = site_bootstrap.site_table(gathered.surface, threshold, cfg.field_map.limits)
    write_repeat(cfg, repeat_dir, run_id, gathered, body, sites)
    return gathered.surface


def write_repeat(
    cfg: Config, repeat_dir: Path, run_id: str, gathered: Gathered, body: dict[str, Any], sites: pd.DataFrame
) -> None:
    """``oof_metrics.json`` from ``body`` with each model's record, and the repeat's other files; parts removed."""
    parts, models = gathered.parts, gathered.models
    for name, entry in body["models"].items():
        entry["params"] = parts[name]["params"]
        if "columns" in parts[name]:
            entry["columns"] = parts[name]["columns"]
    header = Pipeline(cfg)._artefact_header(run_id, cfg.evaluation.threshold, cfg.evaluation.risk_thresholds)
    document = {"schema": oof_metrics.SCHEMA, **header, **body, "library_versions": library_versions()}
    _write_json(document, repeat_dir / "oof_metrics.json")
    oof_io.write_oof_predictions(gathered.surface.samples, repeat_dir / "oof_predictions.parquet")
    oof_io.write_assignment(gathered.assignment, repeat_dir / "assignment.json")
    _write_json(parts[models[0]]["fold_balance"], repeat_dir / "fold_balance.json")
    folds_frame = pd.read_parquet(repeat_dir / PARTS / f"{models[0]}.folds.parquet")
    folds_frame.insert(0, "run_id", pd.Categorical([run_id] * len(folds_frame)))
    folds_frame.to_parquet(repeat_dir / "folds.parquet", index=False)
    sites.to_parquet(repeat_dir / SITES, index=False)
    shutil.rmtree(repeat_dir / PARTS)
    log.info("repeat %s: %d model(s) -> %s", run_id, len(models), repeat_dir.name)


def comparison_paths(repeat_dir: Path) -> dict[str, Path]:
    """The files of :data:`COMPARED` in one repeat's folder."""
    return {key: repeat_dir / name for key, name in COMPARED.items()}


def write_surface(surface: oof_metrics.OofSurface, repeat_dir: Path, run_id: str) -> Path:
    """``oof_surface.parquet`` as ``predict`` writes it, for the legacy comparison's score check (owner, 2026-11-26)."""
    rows = oof_io._surface_rows(surface.grid["cell_id"].to_numpy(), surface.cells, surface.scores)
    return oof_io._write_parquet(rows, repeat_dir / SURFACE, run_id)

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The shared refit of the diagnostics after the nested search (owner, 2026-12-04): one outer cell sample, two scores.

Neither score is stored: a seeded repeat keeps no cell scores (``oof_surface.parquet`` is written in legacy mode
only) and a study record keeps only the aggregates. So each stored outer cell sample of a tuning set (``(seed, outer
fold)``, :mod:`landrelease.tuning_prepare`) is scored twice per model, both with the current defaults:

- **(a) block CV:** the seed's block cross-validation (``repeats._fit_folds``, as a seeded repeat fits) on all rows;
  each cell is scored by the model of its group's fold, exactly as the repeat scores it (``repeats._cell_folds`` and
  ``_cell_scores``). A cell whose group's fold was skipped stays unscored (NaN): it is counted, and left out of the
  ranking but not out of the area, as in the report.
- **(b) held-out region:** the defaults fitted on the outer training rows with the block buffer around the held-out
  fold, exactly the nested search's outer score of the defaults (``tuning.outer_scores``).

Both scores rank the same cells with the same weights, ground and budgets (:mod:`landrelease.cell_sample`): they
differ only in the model. Also here: which stored files exist, the highest capture attainable at each budget, the
per-site view (a site counts as found when at least one of its cells with hazard ground is flagged) and what a random
ranking is expected to find there, the samples of several folds pooled as one area, a sample without one group, the
sites' cells, read from the hazard layer over the grid (about the prepare's memory), and the records' categories with
the ground of each (owner, 2026-12-04).

The baseline ``nearest_positive`` (owner, 2026-12-09; :mod:`landrelease.nearest_positive`) is scored on the same
cells as a third "model": (a) each cell by the positive records of the block-CV folds that did not hold its group out,
(b) by those of the buffered outer training rows, the score minus the distance (ties by position, as the models').

It writes nothing and prints nothing: the scripts ``transfer_gap.py`` and ``fold_errors.py`` report.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from landrelease import areal, baselines, oof_io, oof_metrics, repeats
from landrelease import cell_sample as CS
from landrelease import evaluation as E
from landrelease import nearest_positive as NP
from landrelease import tuning as T
from landrelease import tuning_prepare as TP
from landrelease import tuning_runner as TR
from landrelease import tuning_spaces as TS
from landrelease.config import Config

#: A cell no block-CV fold model scored.
UNSCORED = -1


@dataclasses.dataclass(frozen=True)
class Scored:
    """One (seed, outer fold, model): its outer cell sample, score (a) and (b), and the stored score of (b)."""

    seed: int
    fold: int
    model: str
    sample: CS.CellSample
    block: np.ndarray | None
    outer: np.ndarray
    stored: float | None
    seconds: float


@dataclasses.dataclass(frozen=True)
class Sites:
    """Per (site, cell) with the site's hazard ground: the cell (grid position) and the site's index; the sites'
    record ids (never printed) and records."""

    cell: np.ndarray
    site: np.ndarray
    record_ids: np.ndarray
    records: gpd.GeoDataFrame


# --------------------------------------------------------------------------- what is stored


def _yes(path: Path) -> str:
    return "yes" if path.is_file() else "no"


def available(set_dir: Path, pairs: Sequence[tuple[int, int]], models: Sequence[str]) -> list[str]:
    """Which of the set's shared files, outer cell samples and study records exist; names, no path."""
    shared = set_dir / TP.SHARED
    names = (TP.PREPARED, TP.SPLIT, TP.CELLS, TP.GROUND)
    lines = ["shared files: " + ", ".join(f"{n} {_yes(shared / n)}" for n in names)]
    missing = [(s, o) for s, o in pairs if not TP.sample_path(set_dir, TP.OUTER, s, o).is_file()]
    text = ", ".join(f"seed {s} fold {o}" for s, o in missing) or "none"
    lines.append(f"outer cell samples: {len(pairs) - len(missing)} of {len(pairs)} pairs stored; missing: {text}")
    wanted = [(s, o, m) for s, o in pairs for m in models]
    absent = [(s, o, m) for s, o, m in wanted if not (set_dir / TR.RESULTS / TR.study_name(s, o, m)).is_file()]
    text = ", ".join(f"seed {s} fold {o} {m}" for s, o, m in absent) or "none"
    lines.append(f"study records: {len(wanted) - len(absent)} of {len(wanted)} stored; missing: {text}")
    return lines


def stored_defaults(set_dir: Path, seed: int, fold: int, model: str) -> float | None:
    """The held-out capture of the defaults in the study record; ``None`` without the record."""
    path = set_dir / TR.RESULTS / TR.study_name(seed, fold, model)
    if not path.is_file():
        return None
    return json.loads(path.read_text())["outer"]["defaults"]["objective"]


# --------------------------------------------------------------------------- the two scores


def cell_block_folds(sample: CS.CellSample, fold_of_group: pd.Series, scored: Sequence[int]) -> np.ndarray:
    """Each cell's block-CV fold by its group; :data:`UNSCORED` where the group has no fold or the fold was skipped."""
    folds = fold_of_group[fold_of_group.isin(list(scored))]
    return pd.Series(sample.group).map(folds).fillna(UNSCORED).to_numpy(dtype=np.int64)


def n_unscored(scores: np.ndarray) -> int:
    return int((~np.isfinite(np.asarray(scores, dtype="float64"))).sum())


@dataclasses.dataclass(frozen=True)
class BlockFit:
    """One seed's block cross-validation of one model: its fold models and each group's fold. It does not depend on
    the outer fold, so one fit serves the seed's five outer samples."""

    run: E.CrossValidation
    fold_of_group: pd.Series


def fit_block(inputs: T.Inputs) -> BlockFit:
    """The seed's block cross-validation, as a seeded repeat fits it (``repeats._fit_folds``)."""
    run = repeats._fit_folds(inputs.cfg, inputs.rows, inputs.model)
    row_folds = repeats._row_folds(run, len(inputs.rows.clean))
    return BlockFit(run, pd.Series(row_folds, index=inputs.rows.groups).groupby(level=0).first())


def block_scores(inputs: T.Inputs, fitted: BlockFit | None = None) -> np.ndarray:
    """Score (a): the seed's block-CV fold models on the outer sample, each cell by its group's fold; NaN unscored.
    ``fitted``: the seed's :func:`fit_block`, fitted here when not given."""
    fitted = fitted if fitted is not None else fit_block(inputs)
    run = fitted.run
    cell_fold = cell_block_folds(inputs.outer, fitted.fold_of_group, [fit.fold for fit in run.fits])
    scores = np.full(len(cell_fold), np.nan)
    columns = inputs.rows.spec.columns
    for fit in run.fits:
        idx = np.flatnonzero(cell_fold == fit.fold)
        if len(idx):
            scores[idx] = fit.model.positive_proba(inputs.outer_X.iloc[idx][columns])
    return scores


def outer_defaults_scores(inputs: T.Inputs) -> np.ndarray:
    """Score (b): the defaults fitted on the outer training rows, buffered, as ``tuning.outer_scores`` fits them."""
    params = TS.to_params(inputs.model, TS.trial_zero(inputs.cfg, inputs.model))
    model = T._fit(inputs, params, T._buffered(inputs, inputs.outer_train, inputs.outer_test))
    return np.asarray(model.positive_proba(inputs.outer_X[inputs.rows.spec.columns]), dtype="float64")


def score_pair(
    config: Path, set_dir: Path, seed: int, fold: int, model: str, fits: dict[tuple[int, str], BlockFit]
) -> Scored:
    """Both scores of one stored outer cell sample; ``fits`` caches the block CV per (seed, model) across folds."""
    if model == NP.NAME:
        return nearest_pair(config, set_dir, seed, fold)
    start = time.perf_counter()
    inputs = T.load_inputs(config, set_dir, seed, fold, model)
    if (seed, model) not in fits:
        fits[(seed, model)] = fit_block(inputs)
    block, outer = block_scores(inputs, fits[(seed, model)]), outer_defaults_scores(inputs)
    stored = stored_defaults(set_dir, seed, fold, model)
    return Scored(seed, fold, model, inputs.outer, block, outer, stored, time.perf_counter() - start)


def nearest_pair(config: Path, set_dir: Path, seed: int, fold: int) -> Scored:
    """``nearest_positive`` on one stored outer cell sample: (a) under the seed's block CV, (b) on the held-out
    region."""
    start = time.perf_counter()
    inputs = T.load_inputs(config, set_dir, seed, fold, baselines.FOREST)  # the rows, split and samples; no model
    rows, table = baselines.nearest_rows(inputs.cfg)
    grid = repeats._cached_grid(inputs.cfg)
    x, y = (grid[axis].to_numpy(dtype="float64")[inputs.outer.cell] for axis in ("x", "y"))
    run = repeats.fold_split(inputs.cfg, rows, lambda: NP.NearestPositive(table), [NP.ROW_COLUMN])
    fold_of_group = pd.Series(repeats._row_folds(run, len(rows.clean)), index=rows.groups).groupby(level=0).first()
    cell_fold = cell_block_folds(inputs.outer, fold_of_group, [fit.fold for fit in run.fits])
    block = np.full(len(cell_fold), np.nan)
    for fit in run.fits:
        idx = np.flatnonzero(cell_fold == fit.fold)
        block[idx] = -fit.model.distance(x[idx], y[idx])
    train = T._buffered(inputs, inputs.outer_train, inputs.outer_test)
    labels = rows.clean["label"].to_numpy()
    outer_model = NP.NearestPositive(table).fit(rows.clean.iloc[train][[NP.ROW_COLUMN]], labels[train])
    outer_model.require_unseen(inputs.outer_test)
    outer = -outer_model.distance(x, y)
    return Scored(seed, fold, NP.NAME, inputs.outer, block, outer, None, time.perf_counter() - start)


def score_held_out(config: Path, set_dir: Path, seed: int, fold: int, model: str) -> Scored:
    """Score (b) alone of one stored outer cell sample; no block CV is fitted (``block`` is ``None``)."""
    start = time.perf_counter()
    inputs = T.load_inputs(config, set_dir, seed, fold, model)
    outer = outer_defaults_scores(inputs)
    stored = stored_defaults(set_dir, seed, fold, model)
    return Scored(seed, fold, model, inputs.outer, None, outer, stored, time.perf_counter() - start)


# --------------------------------------------------------------------------- views of a sample


def highest_capture(sample: CS.CellSample) -> list[float | None]:
    """Per budget, the capture of a ranking by the cells' own hazard ground: the most any score can reach."""
    return CS.capture(sample.ground, sample)


def site_hits(
    sample: CS.CellSample, flagged: np.ndarray, touch_cell: np.ndarray, touch_site: np.ndarray
) -> tuple[int, int]:
    """The sites with a cell in ``sample``, and those of them with at least one flagged cell."""
    touch_cell = np.asarray(touch_cell, dtype=np.int64)
    pos = np.searchsorted(sample.cell, touch_cell)
    inside = pos < len(sample.cell)
    inside[inside] = sample.cell[pos[inside]] == touch_cell[inside]
    sites = np.asarray(touch_site)[inside]
    hit = sites[np.asarray(flagged)[pos[inside]]]
    return len(np.unique(sites)), len(np.unique(hit))


def site_chance(
    sample: CS.CellSample, budget: float, touch_cell: np.ndarray, touch_site: np.ndarray
) -> tuple[int, float]:
    """The sites with a cell in ``sample``, and how many of them a random ranking is expected to find at ``budget``.

    A random ranking flags each cell of the area with the budget's chance ``k / n`` (``k`` the budget's cells, as
    :func:`landrelease.cell_sample.flagged` counts them), a cell of weight ``w`` standing for ``w`` cells; a site
    whose cells in the sample weigh ``m`` in all is found with the chance ``1 - (1 - k / n) ** m``.
    """
    pairs = np.unique(np.column_stack([np.asarray(touch_cell, np.int64), np.asarray(touch_site, np.int64)]), axis=0)
    pos = np.searchsorted(sample.cell, pairs[:, 0])
    inside = pos < len(sample.cell)
    inside[inside] = sample.cell[pos[inside]] == pairs[inside, 0]
    if not inside.any():
        return 0, 0.0
    sites, weight = np.unique(pairs[inside, 1], return_inverse=True)
    m = np.bincount(weight, weights=sample.weight[pos[inside]])
    n = round(sample.n_area)
    p = oof_metrics.budget_count(budget, n) / n if n else 0.0
    return len(sites), float((1.0 - (1.0 - p) ** m).sum())


def found_at_random(sample: CS.CellSample, touch_cell: np.ndarray, touch_site: np.ndarray) -> list[float | None]:
    """Per budget, the share of the sample's sites a random ranking is expected to find (:func:`site_chance`)."""
    out = []
    for budget in oof_metrics.BUDGETS:
        n, expected = site_chance(sample, budget, touch_cell, touch_site)
        out.append(expected / n if n else None)
    return out


def pool(samples: Sequence[CS.CellSample]) -> tuple[CS.CellSample, np.ndarray]:
    """Samples of disjoint cells as one area, sorted by cell; and the order that sorts their scores, concatenated."""
    cell = np.concatenate([s.cell for s in samples])
    order = np.argsort(cell, kind="stable")
    parts = [np.concatenate([getattr(s, name) for s in samples])[order] for name in ("group", "weight", "ground")]
    return CS.CellSample(cell[order], *parts, float(sum(s.n_area for s in samples))), order


def largest_group(set_dir: Path) -> int:
    """The cross-validation group with the most hazard ground (the ground of no sampled record left out)."""
    ground = pd.read_parquet(set_dir / TP.SHARED / TP.GROUND)
    sampled = ground[ground["group"] != oof_metrics.UNSAMPLED_GROUP].groupby("group")["area_m2"].sum()
    return int(sampled.idxmax())


def group_ground(set_dir: Path, sample: CS.CellSample, group: int) -> np.ndarray:
    """Per cell of ``sample``, the hazard ground (m²) of ``group``."""
    ground = pd.read_parquet(set_dir / TP.SHARED / TP.GROUND)
    on = ground[ground["group"] == group].groupby("cell")["area_m2"].sum()
    return on.reindex(sample.cell).fillna(0.0).to_numpy(dtype="float64")


def without_group(sample: CS.CellSample, group: int, ground_of_group: np.ndarray) -> CS.CellSample:
    """``sample`` without ``group``'s cells, and without its ground in the other cells; the area shrinks to match."""
    keep = sample.group != group
    rest = np.clip(sample.ground - np.asarray(ground_of_group, dtype="float64"), 0.0, None)
    weight = sample.weight[keep]
    return CS.CellSample(sample.cell[keep], sample.group[keep], weight, rest[keep], float(weight.sum()))


def site_layers(cfg: Config) -> tuple[Sites, np.ndarray]:
    """The scored hazard records (the ground's records, ``tuning_prepare._scored_union``) and their cells with
    ground, over the cached grid: about the prepare's memory; and the grid's cell squares."""
    grid = repeats._cached_grid(cfg)
    squares = areal.cell_squares(grid, cfg.predict.grid_resolution_m)
    hazards, incidence = oof_io._hazard_cells(cfg, grid, squares)
    scored, _ = TP._scored_union(hazards)
    ids = np.array(sorted({str(r) for r in scored["_record_id"]}), dtype=object)
    touches = incidence.touches
    touches = touches[touches["record_id"].astype(str).isin(set(ids.tolist())) & (touches["area_m2"] > 0)]
    site = np.searchsorted(ids, touches["record_id"].astype(str).to_numpy(dtype=object))
    return Sites(touches["cell"].to_numpy(dtype=np.int64), site.astype(np.int64), ids, scored), squares


def load_sites(cfg: Config) -> Sites:
    """The sites of :func:`site_layers`, without the squares."""
    return site_layers(cfg)[0]


# --------------------------------------------------------------------------- record categories


def categorical_attributes(records: gpd.GeoDataFrame, max_categories: int) -> list[str]:
    """Text columns with 2 to ``max_categories`` values and fewer values than records; no ``_`` column."""
    out = []
    for name in records.columns:
        if name == records.geometry.name or str(name).startswith("_"):
            continue
        column = records[name]
        if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            continue
        n = column.nunique(dropna=True)
        if 1 < n <= max_categories and n < len(records):
            out.append(name)
    return out


def category_codes(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Each value's category index: the sorted labels, then missing as the last index; and the labels."""
    text = [None if pd.isna(v) else str(v) for v in values.astype("object")]
    labels = sorted({v for v in text if v is not None})
    index = {label: i for i, label in enumerate(labels)}
    return np.array([len(labels) if v is None else index[v] for v in text], dtype=np.int64), labels


@dataclasses.dataclass(frozen=True)
class RecordCells:
    """Every (cell, record row) pair with positive ground: the cell, the record's row, the area and the piece of the
    record inside the cell."""

    cell: np.ndarray
    row: np.ndarray
    area: np.ndarray
    piece: np.ndarray


def record_cells(squares: np.ndarray, records: gpd.GeoDataFrame) -> RecordCells:
    """Each record's ground per cell, once (the incidence rule of ``areal.hazard_incidence``): an STRtree of the
    records, so each square meets only the few records near it."""
    squares = np.asarray(squares, dtype=object)
    polygons = np.asarray(records.geometry.to_numpy())
    if not len(squares) or not len(polygons):
        empty = np.zeros(0, dtype=np.int64)
        return RecordCells(empty, empty, np.zeros(0), np.zeros(0, dtype=object))
    cell, row = shapely.STRtree(polygons).query(squares, predicate="intersects")
    piece = shapely.intersection(squares[cell], polygons[row])
    area = shapely.area(piece)
    keep = areal.is_hit(area)
    return RecordCells(cell[keep].astype(np.int64), row[keep].astype(np.int64), area[keep], piece[keep])


def ground_by_category(cells: RecordCells, codes: np.ndarray) -> pd.DataFrame:
    """Hazard ground per (cell, category): ``cell``, ``category``, ``area_m2``; per category the union of its
    records, so ground under records of two categories counts in both. A cell one record of the category touches
    takes that record's area; where several do, the union of their pieces inside the cell."""
    if not len(cells.cell):
        return pd.DataFrame({"cell": np.zeros(0, np.int64), "category": np.zeros(0, np.int64), "area_m2": np.zeros(0)})
    category = np.asarray(codes, dtype=np.int64)[cells.row]
    order = np.lexsort((cells.cell, category))
    cat, cell = category[order], cells.cell[order]
    starts = np.flatnonzero(np.r_[True, (cat[1:] != cat[:-1]) | (cell[1:] != cell[:-1])])
    size = np.diff(np.r_[starts, len(order)])
    area = cells.area[order[starts]].astype("float64")
    for g in np.flatnonzero(size > 1):
        pieces = cells.piece[order[starts[g] : starts[g] + size[g]]]
        area[g] = float(shapely.area(shapely.union_all(pieces)))
    rows = pd.DataFrame({"cell": cell[starts], "category": cat[starts], "area_m2": area})
    return rows.sort_values(["cell", "category"], kind="stable").reset_index(drop=True)


def category_ground(squares: np.ndarray, records: gpd.GeoDataFrame, codes: np.ndarray) -> pd.DataFrame:
    """:func:`ground_by_category` of the records' cells; for several attributes, compute :func:`record_cells` once."""
    return ground_by_category(record_cells(squares, records), codes)

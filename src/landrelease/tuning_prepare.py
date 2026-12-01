# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What a tuning set's studies share, built once: the outer split, every cell's group and hazard ground, and per
(seed, outer fold) the cell samples the studies score, with their features.

Gate 2 item 3 (plan section 6.0). Written into ``<set>/shared/`` by one process, so that each study reads a few
hundred thousand cells instead of the whole grid:

- ``outer_split.parquet``: each group's region and outer fold (:class:`landrelease.outer_regions.OuterSplit`);
- ``cells.parquet``: per grid cell its cross-validation group (``oof.assign_cell_groups``, the rule the repeats use),
  its outer fold, whether any feature has a value (the cells the pipeline scores) and its hazard ground;
- ``ground.parquet``: the hazard ground per (cell, group), ``oof_metrics.hazard_ground_by_group``, so that the inner
  area can drop the ground of the held-out fold's groups (plan section 6.1, step 3);
- ``samples/inner_seed<s>_fold<o>.parquet`` and ``samples/outer_...``: :mod:`landrelease.cell_sample` draws (seeds
  ``[s, o, 2]`` and ``[s, o, 3]``) with each cell's features.

The ground is that of the ``positive`` records, the union capture is measured on, when the layer declares label
states; otherwise every target record's (the union is named in ``prepared.json``). The inner area is every scored
cell of the other outer folds, its ground without that of the held-out fold's groups; the outer area is the held-out
fold's scored cells with all their ground, as the report counts it. ``prepared.json`` also names the fold holding the
largest group, by rows and by hazard ground, for the sensitivity check (owner, 2026-12-01).
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from landrelease import areal, oof, oof_io, oof_metrics, repeats
from landrelease import cell_features as CF
from landrelease import cell_sample as CS
from landrelease import outer_regions as OR
from landrelease.config import Config
from landrelease.digest import sha256
from landrelease.pipeline import Pipeline
from landrelease.sampling import LABEL_COL, LABEL_STATE_COL

SHARED, SAMPLES = repeats.SHARED, "samples"
PREPARED, SPLIT, CELLS, GROUND = repeats.PREPARED, "outer_split.parquet", "cells.parquet", "ground.parquet"
INNER, OUTER = "inner", "outer"
#: The stream of each draw beside the seed and the outer fold.
STREAMS = {INNER: 2, OUTER: 3}
POSITIVE = "positive"
#: The sample's own columns, kept apart from the feature columns by their prefix.
OWN = {"cell": "_cell", "group": "_group", "weight": "_weight", "ground": "_ground"}


@dataclasses.dataclass(frozen=True)
class Settings:
    """The outer split (grid ``km``, ``n_folds`` folds, ``outer_seed``) and the background cells per sample."""

    km: float
    n_folds: int
    outer_seed: int
    background: int | None


def outer_split(cfg: Config, settings: Settings) -> tuple[repeats.Rows, OR.OuterSplit]:
    """The training rows and their outer split, as every study rebuilds it."""
    rows = repeats.training_rows(Pipeline(cfg))
    clean = rows.clean
    split = OR.OuterSplit.build(
        clean["x"].to_numpy(), clean["y"].to_numpy(), rows.groups, settings.km, settings.n_folds, settings.outer_seed
    )
    return rows, split


def _scored_union(hazards) -> tuple[object, str]:
    if LABEL_STATE_COL in hazards.columns:
        return hazards[hazards[LABEL_STATE_COL].astype(str).eq(POSITIVE).to_numpy()], POSITIVE
    return areal.split_released_land(hazards)[0], oof_metrics.TARGETS


def cell_tables(cfg: Config, rows: repeats.Rows, split: OR.OuterSplit) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """``cells`` (cell, group, fold, usable, ground), ``ground`` (cell, group, area_m2) and the ground's union."""
    grid = repeats._cached_grid(cfg)
    squares = areal.cell_squares(grid, cfg.predict.grid_resolution_m)
    hazards, incidence = oof_io._hazard_cells(cfg, grid, squares)
    assignment = oof.group_assignment(rows.clean, rows.anchor, cfg.evaluation.block_size_m, rows.groups)
    x, y = grid["x"].to_numpy(), grid["y"].to_numpy()
    group = oof.assign_cell_groups(x, y, assignment, incidence.touches)["group"].to_numpy(dtype=np.int64)
    scored, union = _scored_union(hazards)
    ids = scored["_record_id"].astype(str).to_numpy() if len(scored) else np.zeros(0, dtype=object)
    ground = oof_metrics.hazard_ground_by_group(squares, scored, ids, assignment["records"] or {})
    ground = ground[["cell", "group", "area_m2"]].astype({"cell": np.int64, "group": np.int64})
    feats = CF.load(cfg)[1]
    cells = pd.DataFrame(
        {
            "cell": np.arange(len(grid), dtype=np.int64),
            "group": group,
            "fold": split.fold_of(group),
            "usable": feats[rows.spec.columns].notna().any(axis=1).to_numpy(),
            "ground": np.bincount(ground["cell"], weights=ground["area_m2"], minlength=len(grid)),
        }
    )
    return cells, ground, union


def area_sample(
    cells: pd.DataFrame, ground: pd.DataFrame, split: OR.OuterSplit, kind: str, seed: int, fold: int, background
) -> CS.CellSample:
    """The ``kind`` area of outer fold ``fold``, drawn under ``[seed, fold, stream]``; ``background=None``: all."""
    cell_fold = cells["fold"].to_numpy()
    usable = cells["usable"].to_numpy() & (cell_fold != OR.NO_FOLD)
    if kind == OUTER:
        area, area_ground = usable & (cell_fold == fold), cells["ground"].to_numpy()
    else:
        kept = split.fold_of(ground["group"].to_numpy()) != fold
        area = usable & (cell_fold != fold)
        area_ground = np.bincount(
            ground["cell"].to_numpy()[kept], weights=ground["area_m2"].to_numpy()[kept], minlength=len(cells)
        )
    chosen = np.flatnonzero(area)
    groups = cells["group"].to_numpy()[chosen]
    return CS.draw(chosen, area_ground[chosen], groups, background, [seed, fold, STREAMS[kind]])


def sample_path(set_dir: Path, kind: str, seed: int, fold: int) -> Path:
    return set_dir / SHARED / SAMPLES / f"{kind}_seed{seed}_fold{fold}.parquet"


def _write_sample(sample: CS.CellSample, feats: pd.DataFrame, path: Path) -> None:
    frame = feats.iloc[sample.cell].reset_index(drop=True)
    own = pd.DataFrame({OWN[k]: getattr(sample, k) for k in OWN})
    frame = pd.concat([own, frame], axis=1)
    frame.attrs["n_area"] = json.dumps(sample.n_area)
    frame.to_parquet(path, index=False)


def read_sample(set_dir: Path, kind: str, seed: int, fold: int) -> tuple[CS.CellSample, pd.DataFrame]:
    """A prepared sample and its cells' features."""
    frame = pd.read_parquet(sample_path(set_dir, kind, seed, fold))
    sample = CS.CellSample(
        frame[OWN["cell"]].to_numpy(dtype=np.int64),
        frame[OWN["group"]].to_numpy(dtype=np.int64),
        frame[OWN["weight"]].to_numpy(dtype="float64"),
        frame[OWN["ground"]].to_numpy(dtype="float64"),
        float(json.loads(frame.attrs["n_area"])),
    )
    return sample, frame.drop(columns=list(OWN.values()))


def full_inner(cfg: Config, set_dir: Path, fold: int) -> tuple[CS.CellSample, pd.DataFrame]:
    """The whole inner area of ``fold`` at weight 1, with its features: the pilot's comparison."""
    shared = set_dir / SHARED
    cells, ground = pd.read_parquet(shared / CELLS), pd.read_parquet(shared / GROUND)
    split = OR.OuterSplit.read(shared / SPLIT)
    sample = area_sample(cells, ground, split, INNER, 0, fold, None)
    return sample, CF.load(cfg)[1].iloc[sample.cell].reset_index(drop=True)


def _largest(rows: repeats.Rows, split: OR.OuterSplit, ground: pd.DataFrame) -> dict[str, int]:
    sampled = ground[ground["group"] != oof_metrics.UNSAMPLED_GROUP].groupby("group")["area_m2"].sum()
    by_ground = int(split.fold_of(np.array([int(sampled.idxmax())]))[0]) if len(sampled) else OR.NO_FOLD
    return {"by_rows": split.largest_group_fold(rows.groups), "by_ground": by_ground}


def _record(cfg: Config, rows, split, cells, ground, union, pairs, settings) -> dict:
    fold = split.fold_of(rows.groups)
    labels = rows.clean[LABEL_COL].to_numpy()
    return {
        "samples_sha256": sha256(cfg.path("samples")),
        "n_cells": len(cells),
        "settings": dataclasses.asdict(settings),
        "pairs": [list(p) for p in pairs],
        "ground_union": union,
        "n_regions": split.n_regions,
        "n_split_groups": split.n_split_groups,
        "rows_per_fold": [int((fold == o).sum()) for o in range(split.n_folds)],
        "positives_per_fold": [int(((fold == o) & (labels == 1)).sum()) for o in range(split.n_folds)],
        "largest_group_fold": _largest(rows, split, ground),
    }


def prepare(cfg: Config, set_dir: Path, pairs: Sequence[tuple[int, int]], settings: Settings) -> None:
    """Build ``<set>/shared/`` for the (seed, outer fold) ``pairs``; written aside and renamed when complete."""
    final = set_dir / SHARED
    if (final / PREPARED).is_file():
        raise FileExistsError("this tuning set is prepared already")
    partial = set_dir / f"{SHARED}.partial"
    if partial.exists():
        shutil.rmtree(partial)  # an earlier prepare that stopped half way; never readable as prepared
    (partial / SAMPLES).mkdir(parents=True)
    rows, split = outer_split(cfg, settings)
    cells, ground, union = cell_tables(cfg, rows, split)
    split.write(partial / SPLIT)
    cells.to_parquet(partial / CELLS, index=False)
    ground.to_parquet(partial / GROUND, index=False)
    feats = CF.load(cfg)[1]
    for seed, fold in pairs:
        for kind in (INNER, OUTER):
            sample = area_sample(cells, ground, split, kind, seed, fold, settings.background)
            _write_sample(sample, feats, partial / SAMPLES / f"{kind}_seed{seed}_fold{fold}.parquet")
    record = _record(cfg, rows, split, cells, ground, union, pairs, settings)
    (partial / PREPARED).write_text(json.dumps(record, indent=2))
    if final.exists():
        shutil.rmtree(final)
    partial.rename(final)

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The prediction grid's features, built once per feature configuration and read by every repeat and trial.

Cell features depend on the feature settings, the input layers, the boundary and the grid step - never on a seed -
so one table serves every seed, baseline and trial of a dataset. ``predict`` builds the same table on every run
(:func:`landrelease.predict.cell_feature_table`); this module builds it once with that function and keeps it.

The cache lives in ``paths.cell_features/<key>/``, ``<key>`` the digest of :func:`cache_key`. A config that would
build other features has another key and finds no cache: it is told to build one, never handed a wrong one. An
input is identified by path, size and modification time, not by content - hashing country-scale rasters on every
read costs more than it gives - and the boundary, which sets the grid, by its sha256. A copied file therefore
misses the cache, which is safe. ``key.json`` beside the tables repeats the key, and :func:`load` refuses a cache
whose record differs from the config's key.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from landrelease import __version__, predict
from landrelease.config import Config
from landrelease.digest import sha256

log = logging.getLogger(__name__)

SCHEMA = "landrelease/cell_features/1"
KEY_NAME = "key.json"
GRID_NAME = "grid.parquet"
FEATURES_NAME = "features.parquet"
#: Inputs the features never read; the hazard layer is the label, not a covariate.
NOT_FEATURE_INPUTS = ("hazards",)


def cache_key(cfg: Config) -> dict[str, Any]:
    """Everything the cell features depend on, as JSON values."""
    from landrelease.pipeline import Pipeline

    inputs = {}
    for key in cfg.input_keys():
        if key in NOT_FEATURE_INPUTS:
            continue
        path = cfg.path(key)
        stat = path.stat() if path.is_file() else None
        inputs[key] = {
            "path": str(path),
            "size": None if stat is None else stat.st_size,
            "mtime_ns": None if stat is None else stat.st_mtime_ns,
        }
    boundary = cfg.path("boundary")
    return {
        "schema": SCHEMA,
        "landrelease_version": __version__,
        "crs": Pipeline(cfg).crs,
        "grid_resolution_m": float(cfg.predict.grid_resolution_m),
        "features": json.loads(json.dumps(dataclasses.asdict(cfg.features), default=str)),
        "boundary_sha256": sha256(boundary) if boundary.is_file() else None,
        "inputs": inputs,
    }


def cache_dir(cfg: Config) -> Path:
    """The cache directory for ``cfg``'s features, whether or not it exists yet."""
    blob = json.dumps(cache_key(cfg), sort_keys=True).encode("utf-8")
    return cfg.path("cell_features") / hashlib.sha256(blob).hexdigest()[:16]


def build(cfg: Config) -> Path:
    """Build and write the cache; refuses an existing one (it is never overwritten). Returns its directory."""
    from landrelease.pipeline import Pipeline

    target = cache_dir(cfg)
    if target.exists():
        raise FileExistsError(f"a cell-feature cache for these settings exists already: {target.name}")
    pipe = Pipeline(cfg)
    grid = predict._prediction_grid(pipe)
    feats = predict.cell_feature_table(pipe, grid, columns=[])
    partial = target.with_name(f"{target.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)  # an earlier build that stopped half way; it was never readable as a cache
    partial.mkdir(parents=True)
    grid.to_parquet(partial / GRID_NAME, index=False)
    feats.to_parquet(partial / FEATURES_NAME, index=False)
    (partial / KEY_NAME).write_text(json.dumps(cache_key(cfg), indent=2, sort_keys=True))
    partial.rename(target)
    log.info("cell features: %d cell(s), %d column(s) -> %s", len(grid), feats.shape[1], target.name)
    return target


def require(cfg: Config) -> Path:
    """The cache directory for ``cfg``; refuses a missing cache or one built from other inputs."""
    target = cache_dir(cfg)
    if not target.is_dir():
        raise FileNotFoundError(
            "no cell-feature cache for this config's feature settings and inputs; build it with "
            "`landrelease cell-features --config <config>`"
        )
    recorded = json.loads((target / KEY_NAME).read_text())
    expected = json.loads(json.dumps(cache_key(cfg)))
    if recorded != expected:
        changed = sorted(k for k in set(recorded) | set(expected) if recorded.get(k) != expected.get(k))
        raise ValueError(f"the cell-feature cache {target.name} does not match this config: {changed} differ")
    return target


def load_grid(cfg: Config) -> gpd.GeoDataFrame:
    """The cached prediction grid alone, checked as :func:`load` checks it: what needs the cells, not their features."""
    return gpd.read_parquet(require(cfg) / GRID_NAME)


def load(cfg: Config) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """``(grid, features)`` from the cache, row for row; refuses a missing cache or one built from other inputs."""
    target = require(cfg)
    grid = gpd.read_parquet(target / GRID_NAME)
    feats = pd.read_parquet(target / FEATURES_NAME)
    if len(grid) != len(feats):
        raise ValueError(f"the cell-feature cache {target.name} is damaged: {len(grid)} cells, {len(feats)} rows")
    return grid, feats

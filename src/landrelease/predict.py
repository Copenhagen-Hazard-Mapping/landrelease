# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The `predict` stage: score the prediction grid with a trained model and write the map.

Loads the mapped model, checks that it was measured at the configured operating point, builds the grid's
features in chunks and scores them in one call, and writes ``predictions.gpkg`` and the final surface of every
enabled tabular model. The prediction grid itself is laid out here too (:func:`_grid_in`), on the axes the heat
maps share. What it deliberately does not do: train, or write the areal metrics, the out-of-fold surface or the
heat maps - those writers stay on the :class:`~landrelease.pipeline.Pipeline`, which training and the
out-of-fold run use as well.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from landrelease import evaluation as E
from landrelease import features as F
from landrelease import heatmap, io
from landrelease.model_store import _load_model, _model_path

if TYPE_CHECKING:
    from landrelease.pipeline import Pipeline

log = logging.getLogger(__name__)


class OperatingPointError(RuntimeError):
    """Raised when a model is scored at a different operating point than it was measured at."""


#: Edge densification (in source-CRS units) applied before reprojecting study-area bounds.
_AREA_DENSIFY_STEPS = 100


def _operating_point(pipe: Pipeline, bundle: dict[str, Any], model_name: str) -> tuple[str, float, list[float]]:
    """The operating point to score at, taken from the bundle and checked against the config.

    The bundle wins. Every number the training run reported - PoD, FAR, the confusion matrix -
    was measured at the threshold recorded in it, and scoring the grid at a different one
    would produce a map and a metrics file that describe different models while sharing a
    `run_id`. Editing the YAML between `train` and `predict` is exactly the way that happens,
    and it leaves no trace to notice afterwards, so it is refused here.
    """
    missing = [k for k in ("run_id", "threshold", "risk_thresholds") if k not in bundle]
    if missing:
        raise OperatingPointError(
            f"model {model_name!r} was trained before the operating point was recorded "
            f"(missing {', '.join(missing)}); retrain required. Falling back to the current "
            f"config would attach today's threshold to yesterday's metrics."
        )
    threshold = float(bundle["threshold"])
    bands = [float(v) for v in bundle["risk_thresholds"]]
    cfg_threshold = float(pipe.cfg.evaluation.threshold)
    cfg_bands = [float(v) for v in pipe.cfg.evaluation.risk_thresholds]
    if threshold != cfg_threshold or bands != cfg_bands:
        raise OperatingPointError(
            f"model {model_name!r} was trained at threshold {threshold} with bands {bands}, "
            f"but the config now says threshold {cfg_threshold} with bands {cfg_bands}. "
            f"Changing the operating point changes what every reported metric means: retrain, "
            f"or restore the config this model was measured under."
        )
    return str(bundle["run_id"]), threshold, bands


def run_predict(pipe: Pipeline, model_name: str | None = None) -> Path:
    model_name = model_name or pipe.cfg.models.enabled[0]
    bundle = _load_model(_model_path(pipe.cfg.path("models"), model_name))
    model = bundle["model"]
    cols: list[str] = bundle["feature_columns"]
    run_id, threshold, thresholds = _operating_point(pipe, bundle, model_name)

    area = _prediction_area(pipe)
    grid = _grid_in(pipe, area)
    feats = cell_feature_table(pipe, grid, cols)

    risk = np.full(len(grid), np.nan)
    usable = np.flatnonzero(feats[cols].notna().any(axis=1).to_numpy()) if len(feats) else np.zeros(0, dtype=int)
    if len(usable):
        if model.requires_coords and len(usable) > 200_000:
            log.warning(
                "%s builds a graph over %d grid cells at once; consider a coarser "
                "predict.grid_resolution_m or a tabular model for country-scale exports",
                model_name,
                len(usable),
            )
        coords = grid[["x", "y"]].to_numpy(dtype="float64")[usable]
        risk[usable] = model.positive_proba(feats.iloc[usable][cols], coords)

    codes = E.risk_levels(risk, thresholds)
    out = grid.drop(columns=["x", "y"]).copy()
    out["risk"] = risk
    out["risk_level"] = codes
    out["risk_label"] = E.risk_level_names(codes)
    out["model"] = model_name
    path = pipe.cfg.path("predictions")
    io.write_vec(out, path, layer_metadata={"run_id": run_id})
    log.info("risk distribution %s", json.dumps(E.risk_distribution(codes)))
    pipe._write_areal_metrics(grid, risk, run_id, threshold, thresholds, model_name)
    surfaces = {
        "final": _write_final_surface(pipe, grid, feats, run_id, (model_name, model, risk)),
        "oof": pipe._write_oof(grid, feats, run_id, threshold, thresholds),
    }
    pipe._write_heatmaps(area.bounds, grid, run_id, surfaces)
    return path


def cell_feature_table(pipe: Pipeline, grid: gpd.GeoDataFrame, columns: list[str]) -> pd.DataFrame:
    """The feature table of the prediction grid, row for row; ``columns`` name the frame of an empty grid.

    Feature building is the expensive, index-heavy step, so it runs in chunks; scoring then happens in a single
    call. That ordering matters for the graph models: their neighbourhood is built over whatever points are handed
    to them at once, so scoring chunk by chunk would make a cell's risk depend on the chunk size it happened to land
    in. One call keeps `predict.chunk_size` a pure memory knob.
    """
    builder = F.FeatureBuilder(pipe.cfg, crs=pipe.crs)
    chunk = max(int(pipe.cfg.predict.chunk_size), 1)
    parts = [builder.transform(grid.iloc[start : start + chunk]) for start in range(0, len(grid), chunk)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def _write_final_surface(
    pipe: Pipeline, grid: gpd.GeoDataFrame, feats: pd.DataFrame, run_id: str, mapped: tuple[str, Any, np.ndarray]
) -> dict[str, np.ndarray]:
    """Every enabled tabular model's final score per cell, written to ``final_surface.parquet``.

    ``predictions.gpkg`` holds one model; the heat maps draw them all. That model's ``risk`` is
    taken as it is, the others are loaded and scored on the same features, each refused unless it
    comes from ``run_id``. Graph models get no surface here either, as for the out-of-fold one.
    """
    mapped_name, mapped_model, risk = mapped
    scores: dict[str, np.ndarray] = {}
    for name in pipe.cfg.models.enabled:
        bundle = {"model": mapped_model, "run_id": run_id} if name == mapped_name else _bundle(pipe, name)
        if bundle.get("run_id") != run_id:
            raise OperatingPointError(
                f"model {name!r} comes from run {bundle.get('run_id')!r}, the mapped model from run {run_id!r}; "
                f"re-run `train`, so every enabled model comes from one run."
            )
        if bundle["model"].requires_coords:
            log.info("%s is a graph model: no final surface for the heat maps", name)
            continue
        scores[name] = risk if name == mapped_name else _tabular_score(bundle, feats)
    if scores:
        path = pipe.cfg.path("final_surface")
        path.parent.mkdir(parents=True, exist_ok=True)
        heatmap.surface_frame(run_id, grid["cell_id"].to_numpy(), scores).to_parquet(path, index=False)
    return scores


def _bundle(pipe: Pipeline, name: str) -> dict[str, Any]:
    return _load_model(_model_path(pipe.cfg.path("models"), name))


def _area_bounds(pipe: Pipeline, area) -> list[float]:
    """Study-area bounds in the metric CRS, converting from lon/lat when declared.

    The edges of a lon/lat rectangle are not straight lines in a projected CRS, and their
    extremum is not always at a corner: along a constant-latitude edge the UTM northing is
    minimal *at the central meridian*, so a box straddling it dips ~100 m below the bbox of
    its four corners. The outline is therefore densified before transforming, which makes
    the resulting bounds cover the requested region whatever its position in the zone.
    """
    bounds = [float(b) for b in area.bounds]
    if area.crs and str(area.crs) != str(pipe.crs):
        outline = shapely.box(bounds[0], bounds[1], bounds[2], bounds[3])
        step = max(bounds[2] - bounds[0], bounds[3] - bounds[1]) / _AREA_DENSIFY_STEPS
        if step > 0:
            outline = shapely.segmentize(outline, step)
        reprojected = gpd.GeoSeries([outline], crs=area.crs).to_crs(pipe.crs)
        bounds = [float(v) for v in reprojected.total_bounds]
    return bounds


def _prediction_grid(pipe: Pipeline) -> gpd.GeoDataFrame:
    return _grid_in(pipe, _prediction_area(pipe))


def prediction_lattice(pipe: Pipeline) -> heatmap.Lattice:
    """The prediction grid as a raster: one pixel per cell of `_prediction_grid`, centred on its point.

    For rasters built to be sampled at those cells (`scripts/fetch_rasters.py`): written on this
    lattice, a cell reads the value of its own square, and a training sample that of the square
    containing it. The axes are `heatmap.grid_axes`, as for the cells and the heat maps.
    """
    step = pipe.cfg.predict.grid_resolution_m
    xs, ys = heatmap.grid_axes(_prediction_area(pipe).bounds, step, max_cells=pipe.cfg.predict.max_grid_cells)
    return heatmap.Lattice(xs, ys, step, pipe.crs)


def _prediction_area(pipe: Pipeline) -> shapely.Geometry:
    boundary = io.read_vec(pipe.cfg.path("boundary"), crs=pipe.crs, assume_crs=pipe.cfg.declared_crs("boundary"))
    return boundary.geometry.union_all() if hasattr(boundary.geometry, "union_all") else boundary.geometry.unary_union


def _grid_in(pipe: Pipeline, area: shapely.Geometry) -> gpd.GeoDataFrame:
    """Cell centres inside ``area`` on the axes of :func:`heatmap.grid_axes`, which the rasters share."""
    step = pipe.cfg.predict.grid_resolution_m
    xs, ys = heatmap.grid_axes(area.bounds, step, max_cells=pipe.cfg.predict.max_grid_cells)
    gx, gy = np.meshgrid(xs, ys)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=pipe.crs)
    inside = pts[pts.geometry.within(area)].reset_index(drop=True)
    inside["cell_id"] = np.arange(len(inside))
    inside["x"] = inside.geometry.x
    inside["y"] = inside.geometry.y
    log.info("prediction grid: %d cells at %g m", len(inside), step)
    return inside


def _tabular_score(bundle: dict[str, Any], feats: pd.DataFrame) -> np.ndarray:
    """A tabular model's score per row of ``feats``, NaN where no feature is usable - as ``run_predict`` scores."""
    columns = bundle["feature_columns"]
    score = np.full(len(feats), np.nan)
    usable = np.flatnonzero(feats[columns].notna().any(axis=1).to_numpy()) if len(feats) else np.zeros(0, dtype=int)
    if len(usable):
        score[usable] = bundle["model"].positive_proba(feats.iloc[usable][columns])
    return score

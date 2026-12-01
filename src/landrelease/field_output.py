# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease field-map``: read a finished run, write the field map into ``paths.field_map``.

Reads the run's ``oof_metrics.json`` (the numbers), ``final_surface.parquet`` (the scores the map classes),
``predictions.gpkg`` (where each cell is) and the noise band file, and writes:

* ``priority_<model>.tif`` - classes 1-4, 0 for no map data (nodata), on the heat-map lattice, with its ``.qml``;
* ``priority_<model>.gpkg`` - ``priority_classes`` (cell squares dissolved per class), ``no_map_data`` (the squares
  of the cells with no score), ``lookup``; the run, label policy and hazard filter in the layer metadata;
* ``priority_<model>_lookup.csv``, ``priority_classes.qml``, ``no_map_data.qml``, ``boundary.qml`` (for the
  workspace's boundary layer: a dashed outline) and ``legend_<model>.pdf``.

``summary_lines`` is what the owner pastes back from a real run: numbers and words only, no path, no coordinate.
``mockup_figure`` draws the mock-up of :mod:`landrelease.field_render` from the same reading.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from landrelease import field_map as FM
from landrelease import field_render as FR
from landrelease import io
from landrelease.areal import cell_squares
from landrelease.field_text import Label, load_labels
from landrelease.heatmap import Lattice, write_classes

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from landrelease.config import Config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Reading:
    """Everything the outputs are made from."""

    artefact: dict[str, Any]
    plan: FM.ClassPlan
    texts: FM.FieldTexts
    bands: tuple[float, ...]
    table: list[Label]
    cells: gpd.GeoDataFrame
    classes: np.ndarray
    footer: FR.Footer


def read_run(cfg: Config, model: str, band_path: Path | None) -> Reading:
    """Read the run and the band; refused when either is missing or does not hold ``model``.

    ``band_path`` ``None`` is ``--no-noise-band``: every class on the coarsest ladder, and the legend says so.
    """
    bands, sources = (FM.NO_BAND, None) if band_path is None else FM.read_noise(band_path, model)
    artefact = json.loads(cfg.path("oof_metrics").read_text())
    plan = FM.class_plan(FM.read_curve(artefact, model), cfg.field_map)
    table = load_labels()
    texts = FM.field_texts(table, plan, bands, sources)
    cells = _cells_with_scores(cfg, model)
    footer = FR.Footer(
        run_id=str(artefact.get("run_id")),
        date=datetime.now(UTC).date().isoformat(),
        model=model,
        label_policy=", ".join(artefact.get("positive_label_states") or []),
        hazard_filter=str(artefact.get("hazard_filter")),
    )
    classes = FM.classify(cells["score"].to_numpy(dtype="float64"), plan.edges)
    return Reading(artefact, plan, texts, bands, table, cells, classes, footer)


def _cells_with_scores(cfg: Config, model: str) -> gpd.GeoDataFrame:
    """The prediction grid's cells with the final surface's score of ``model``; NaN where it gave none."""
    grid = gpd.read_file(cfg.path("predictions"), columns=["cell_id"])
    surface = pd.read_parquet(cfg.path("final_surface"), columns=["cell_id", "model", "score"])
    scores = surface[surface["model"].astype(str) == model]
    if scores.empty:
        raise KeyError(f"the final surface holds no score of model {model!r}; enable it and run predict first")
    merged = grid.merge(scores[["cell_id", "score"]], on="cell_id", how="left", validate="one_to_one")
    merged["x"], merged["y"] = merged.geometry.x, merged.geometry.y
    return merged


def run_field_map(cfg: Config, model: str, band_path: Path | None) -> list[Path]:
    """Write every field-map output of ``model``; return their paths."""
    reading = read_run(cfg, model, band_path)
    out = cfg.path("field_map")
    out.mkdir(parents=True, exist_ok=True)
    tags = {"run_id": reading.footer.run_id, "model": model, "rule": reading.plan.rule}
    written = [_write_raster(cfg, reading, out / f"priority_{model}.tif", tags)]
    written.append(_write_text(out / f"priority_{model}.qml", FR.raster_qml(reading.table)))
    written.append(_write_gpkg(cfg, reading, out / f"priority_{model}.gpkg", tags))
    rows = FM.lookup_rows(reading.artefact, model, reading.plan, reading.texts, reading.bands)
    lookup = out / f"priority_{model}_lookup.csv"
    pd.DataFrame(rows).to_csv(lookup, index=False)
    written.append(lookup)
    written.append(_write_text(out / "priority_classes.qml", FR.classes_qml(reading.table)))
    written.append(_write_text(out / "no_map_data.qml", FR.no_map_data_qml(reading.table)))
    written.append(_write_text(out / "boundary.qml", FR.boundary_qml()))
    legend = FR.legend_figure(reading.texts, reading.table, reading.footer, synthetic=False)
    written.append(FR.save_pdf(legend, out / f"legend_{model}.pdf"))
    log.info("field map of %s: %d file(s) in %s", model, len(written), out.name)
    return written


def _lattice(cfg: Config, cells: gpd.GeoDataFrame) -> Lattice:
    """The heat-map lattice over the cells: their own axes, which lie on the prediction grid's."""
    step = cfg.predict.grid_resolution_m
    axes = []
    for column in ("x", "y"):
        low, high = float(cells[column].min()), float(cells[column].max())
        axes.append(low + step * np.arange(round((high - low) / step) + 1))
    return Lattice(axes[0], axes[1], step, str(cells.crs))


def _write_raster(cfg: Config, reading: Reading, path: Path, tags: dict[str, str]) -> Path:
    xy = (reading.cells["x"].to_numpy(), reading.cells["y"].to_numpy())
    return write_classes(path, _lattice(cfg, reading.cells), xy, reading.classes, tags)


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def class_polygons(cfg: Config, reading: Reading) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The cell squares dissolved per class, and those of the cells with no map data."""
    squares = cell_squares(reading.cells, cfg.predict.grid_resolution_m)
    labels = {c.number: c.label for c in reading.texts.classes} | {FM.NO_MAP_DATA: reading.texts.no_map_data[0]}

    def dissolved(numbers: tuple[int, ...]) -> gpd.GeoDataFrame:
        parts = [(n, shapely.coverage_union_all(squares[reading.classes == n])) for n in numbers]
        parts = [(n, geom) for n, geom in parts if not geom.is_empty]
        frame = {"class": [n for n, _ in parts], "label": [labels[n] for n, _ in parts]}
        return gpd.GeoDataFrame(frame, geometry=[g for _, g in parts], crs=reading.cells.crs)

    return dissolved((1, 2, 3, 4)), dissolved((FM.NO_MAP_DATA,))


def _write_gpkg(cfg: Config, reading: Reading, path: Path, tags: dict[str, str]) -> Path:
    if path.exists():
        path.unlink()
    classes, no_data = class_polygons(cfg, reading)
    metadata = {**tags, "label_policy": reading.footer.label_policy, "hazard_filter": reading.footer.hazard_filter}
    io.write_vec(classes, path, layer="priority_classes", layer_metadata=metadata)
    io.write_vec(no_data, path, layer="no_map_data", layer_metadata=metadata)
    rows = FM.lookup_rows(reading.artefact, tags["model"], reading.plan, reading.texts, reading.bands)
    pyogrio.write_dataframe(pd.DataFrame(rows), path, layer="lookup", driver="GPKG", layer_metadata=metadata)
    return path


def summary_lines(cfg: Config, model: str, band_path: Path | None) -> list[str]:
    """Per class its area, km², words, ladder and band; then the rule and the model. No path, no coordinate."""
    reading = read_run(cfg, model, band_path)
    lines = []
    for numbers, text, band in zip(reading.plan.classes, reading.texts.classes, reading.bands, strict=True):
        lines.append(
            f"class {numbers.number}: {FM.km2_text(numbers.area_km2)} km², {FM.share_text(numbers.area_share)} of "
            f"the area; held {text.held_words} ({numbers.held:.3f}); ladder {text.ladder}, band {_band(band)}"
        )
    no_data = int((reading.classes == FM.NO_MAP_DATA).sum())
    lines.append(f"no map data: {no_data} cell(s)")
    lines.append(FM.plan_line(reading.plan, model))
    return lines


def _band(band: float) -> str:
    return "none" if band == float("inf") else f"{band:.3f}"


def mockup_figure(cfg: Config, model: str, band_path: Path | None) -> Figure:
    """The mock-up map of a (synthetic) run: classes and hatch over its base map, legend beside it."""
    reading = read_run(cfg, model, band_path)
    classes, no_data = class_polygons(cfg, reading)
    layers: dict[str, Any] = {"classes": classes, "no_map_data": no_data}
    for name in ("boundary", "roads", "waterways", "buildings"):
        path = cfg.path(name)
        if path.exists():
            layers[name] = gpd.read_file(path).to_crs(reading.cells.crs)
    return FR.map_figure(layers, reading.texts, reading.table, reading.footer)

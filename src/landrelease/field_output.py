# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease field-map``: read a finished run, write the field map into ``paths.field_map``.

Reads the run's ``oof_metrics.json`` (the numbers), ``final_surface.parquet`` (the scores the map classes),
``predictions.gpkg`` (where each cell is) and the noise band file; for the map page also the boundary, the base
layers of ``field.base_layers`` and the label layers of ``field.place_labels``. The hazard records' cut-off and the
area's name are given (:class:`~landrelease.field_render.Place`): no run records the cut-off. It writes:

* ``priority_<model>.tif`` - classes 1-4, 0 for no map data (nodata), on the heat-map lattice, with its ``.qml``;
* ``priority_<model>.gpkg`` - ``priority_classes`` (cell squares dissolved per class), ``no_map_data`` (the squares
  of the cells with no score), ``lookup``; the run, label policy and hazard filter in the layer metadata; every
  layer valid as written, its class areas kept (:mod:`landrelease.field_vectors`), or the command refuses;
* ``priority_<model>_classes.geojson`` - the class polygons in EPSG:4326, snapped to 1e-6 degrees, 6 decimals, the
  run, label policy and hazard filter on every feature; read back and checked valid before anything else is
  written; with ``priority_<model>_classes.qml`` beside it, the style QGIS loads by itself;
* ``priority_<model>_lookup.csv``, ``priority_classes.qml``, ``no_map_data.qml``, ``boundary.qml`` (for the
  workspace's boundary layer: a dashed outline) and ``legend_<model>.pdf``;
* ``map_<model>.pdf`` - the whole area on one A3 page with the legend (:mod:`landrelease.field_face`);
* ``priority_<model>_notes.txt`` - the sidecar: the technical small print kept off the face (label policy, hazard
  filter, the cut-off and the area as given). Both PDFs carry label policy and hazard filter in their metadata.

The options of :mod:`landrelease.field_overlays` (each off by default; owner, 2026-12-11) add a legend line from the
test by time and two overlays, each a GeoPackage layer, a GeoJSON and its styles, and lines in the notes; with every
option off the outputs are as before. ``out`` (``--out-dir``) writes into a new folder; one that exists is refused.

``summary_lines`` is what the owner pastes back from a real run: numbers and words only, no path, no coordinate.
``mockup_figure`` draws the mock-up of :mod:`landrelease.field_render` from the same reading.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from landrelease import field_face as FF
from landrelease import field_map as FM
from landrelease import field_overlays as OV
from landrelease import field_render as FR
from landrelease import field_vectors as FV
from landrelease import io
from landrelease.areal import cell_squares
from landrelease.config import resolve_stem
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
    #: What the field map's options add (:mod:`landrelease.field_overlays`); ``None`` with every option off.
    overlays: OV.Overlays | None = None


def read_run(
    cfg: Config, model: str, band_path: Path | None, place: FR.Place, options: OV.Options | None = None
) -> Reading:
    """Read the run and the band; refused when either is missing or does not hold ``model``.

    ``band_path`` ``None`` is ``--no-noise-band``: every class on the coarsest ladder, and the legend says so. The
    options are applied last, after the classes and every number: they add rows and lines, never change one.
    """
    bands, sources = (FM.NO_BAND, None) if band_path is None else FM.read_noise(band_path, model)
    artefact = json.loads(cfg.path("oof_metrics").read_text())
    curve = FM.read_curve(artefact, model)
    plan = FM.class_plan(curve, cfg.field_map)
    table = load_labels()
    texts = FM.field_texts(table, plan, bands, sources)
    cells = _cells_with_scores(cfg, model)
    footer = FR.Footer(
        run_id=str(artefact.get("run_id")),
        date=datetime.now(UTC).date().isoformat(),
        model=model,
        label_policy=", ".join(artefact.get("positive_label_states") or []),
        hazard_filter=str(artefact.get("hazard_filter")),
        place=place,
        sources=cfg.field_map.sources,
    )
    classes = FM.classify(cells["score"].to_numpy(dtype="float64"), plan.edges)
    if options is None or not options.on:
        return Reading(artefact, plan, texts, bands, table, cells, classes, footer)
    overlays = OV.build(cfg, cells, plan.edges, artefact, model, options)
    no_data = int((classes == FM.NO_MAP_DATA).sum())
    texts = OV.legend_texts(texts, table, overlays, no_data)
    OV.require_fit(texts, table, footer)
    return Reading(artefact, plan, texts, bands, table, cells, classes, footer, overlays)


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


def run_field_map(
    cfg: Config,
    model: str,
    band_path: Path | None,
    place: FR.Place,
    options: OV.Options | None = None,
    out: Path | None = None,
) -> list[Path]:
    """Write every field-map output of ``model``; return their paths.

    ``out`` (``--out-dir``) writes into a new folder instead of ``paths.field_map``: one that exists is refused, so
    a map is never written over another.
    """
    if out is not None and out.exists():
        raise FileExistsError(f"--out-dir {out.name!r} exists already; a field map is never written over another")
    reading = read_run(cfg, model, band_path, place, options)
    out = cfg.path("field_map") if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    tags = {"run_id": reading.footer.run_id, "model": model, "rule": reading.plan.rule}
    polygons = class_polygons(cfg, reading)  # valid, or refused before anything is written
    extra = [] if reading.overlays is None else OV.polygons(cfg, reading.cells, reading.overlays)
    written = [FV.write_geojson(polygons[0], out / FR.geojson_name(model), _travelling(reading, tags))]
    written.append(_write_text(out / FR.geojson_style_name(model), FR.classes_qml(reading.table)))
    written.append(_write_raster(cfg, reading, out / f"priority_{model}.tif", tags))
    written.append(_write_text(out / f"priority_{model}.qml", FR.raster_qml(reading.table)))
    written.append(_write_gpkg(reading, polygons, out / f"priority_{model}.gpkg", tags, extra))
    rows = FM.lookup_rows(reading.artefact, model, reading.plan, reading.texts, reading.bands)
    lookup = out / f"priority_{model}_lookup.csv"
    pd.DataFrame(rows).to_csv(lookup, index=False)
    written.append(lookup)
    written.append(_write_text(out / "priority_classes.qml", FR.classes_qml(reading.table)))
    written.append(_write_text(out / "no_map_data.qml", FR.no_map_data_qml(reading.table)))
    written.append(_write_text(out / "boundary.qml", FR.boundary_qml()))
    metadata = FR.pdf_metadata(reading.footer, reading.texts.title)
    legend = FR.legend_figure(reading.texts, reading.table, reading.footer, synthetic=False)
    written.append(FR.save_pdf(legend, out / f"legend_{model}.pdf", metadata))
    layers = _with_overlays(map_layers(cfg, reading, polygons[1]), extra)
    page = FF.map_figure(layers, reading.texts, reading.table, reading.footer, None)
    written.append(FR.save_pdf(page, out / f"map_{model}.pdf", metadata))
    written.append(_write_text(out / f"priority_{model}_notes.txt", _notes(reading)))
    written += _write_overlays(out, model, reading, extra, tags)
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
    """The cell squares dissolved per class, and those of the cells with no map data; each layer valid, its class
    areas kept (:func:`landrelease.field_vectors.valid_layer`), or refused."""
    squares = cell_squares(reading.cells, cfg.predict.grid_resolution_m)
    labels = {c.number: c.label for c in reading.texts.classes} | {FM.NO_MAP_DATA: reading.texts.no_map_data[0]}

    def dissolved(numbers: tuple[int, ...], layer: str) -> gpd.GeoDataFrame:
        parts = [(n, shapely.coverage_union_all(squares[reading.classes == n])) for n in numbers]
        parts = [(n, geom) for n, geom in parts if not geom.is_empty]
        frame = {"class": [n for n, _ in parts], "label": [labels[n] for n, _ in parts]}
        return FV.valid_layer(gpd.GeoDataFrame(frame, geometry=[g for _, g in parts], crs=reading.cells.crs), layer)

    return dissolved((1, 2, 3, 4), "priority_classes"), dissolved((FM.NO_MAP_DATA,), "no_map_data")


def _notes(reading: Reading) -> str:
    """The notes file: the sidecar lines, then the lines of the options that are on."""
    lines = FR.sidecar_lines(reading.footer, reading.texts)
    if reading.overlays is not None:
        lines += OV.note_lines(reading.overlays, reading.classes, reading.table)
    return "\n".join(lines) + "\n"


def _with_overlays(layers: FF.MapLayers, extra: list[tuple[str, gpd.GeoDataFrame, str]]) -> FF.MapLayers:
    return replace(layers, overlays=tuple((frame, key) for _, frame, key in extra)) if extra else layers


def _write_overlays(
    out: Path, model: str, reading: Reading, extra: list[tuple[str, gpd.GeoDataFrame, str]], tags: dict[str, str]
) -> list[Path]:
    """Each overlay as a GeoJSON in EPSG:4326 with its style beside it, and the style of its GeoPackage layer."""
    rows = {row.key: row for row in reading.table}
    written = []
    for name, frame, key in extra:
        style = FR.overlay_qml(rows[key])
        written.append(FV.write_geojson(frame, out / f"priority_{model}_{name}.geojson", _travelling(reading, tags)))
        written.append(_write_text(out / f"priority_{model}_{name}.qml", style))
        written.append(_write_text(out / f"{name}.qml", style))
    return written


def _write_gpkg(
    reading: Reading,
    polygons: tuple[gpd.GeoDataFrame, gpd.GeoDataFrame],
    path: Path,
    tags: dict[str, str],
    extra: list[tuple[str, gpd.GeoDataFrame, str]] | None = None,
) -> Path:
    if path.exists():
        path.unlink()
    classes, no_data = polygons
    metadata = _travelling(reading, tags)
    io.write_vec(classes, path, layer="priority_classes", layer_metadata=metadata)
    io.write_vec(no_data, path, layer="no_map_data", layer_metadata=metadata)
    rows = FM.lookup_rows(reading.artefact, tags["model"], reading.plan, reading.texts, reading.bands)
    pyogrio.write_dataframe(pd.DataFrame(rows), path, layer="lookup", driver="GPKG", layer_metadata=metadata)
    for name, frame, _ in extra or ():
        io.write_vec(frame, path, layer=name, layer_metadata=metadata)
    return path


def _travelling(reading: Reading, tags: dict[str, str]) -> dict[str, str]:
    """What travels with a layer: the run, model and rule, the label policy and the hazard filter."""
    return {**tags, "label_policy": reading.footer.label_policy, "hazard_filter": reading.footer.hazard_filter}


def summary_lines(
    cfg: Config, model: str, band_path: Path | None, place: FR.Place, options: OV.Options | None = None
) -> list[str]:
    """Per class its area, km², words, ladder and band; then the rule and the model; then the options' counts. No
    path, no coordinate."""
    reading = read_run(cfg, model, band_path, place, options)
    lines = []
    for numbers, text, band in zip(reading.plan.classes, reading.texts.classes, reading.bands, strict=True):
        lines.append(
            f"class {numbers.number}: {FM.km2_text(numbers.area_km2)} km², {FM.share_text(numbers.area_share)} of "
            f"the area; held {text.held_words} ({numbers.held:.3f}); ladder {text.ladder}, band {_band(band)}"
        )
    no_data = int((reading.classes == FM.NO_MAP_DATA).sum())
    lines.append(f"no map data: {no_data} cell(s)")
    lines.append(FM.plan_line(reading.plan, model))
    if reading.overlays is not None:
        lines += OV.summary_lines(reading.overlays, reading.classes)
    return lines


def _band(band: float) -> str:
    return "none" if band == float("inf") else f"{band:.3f}"


def mockup_figure(
    cfg: Config, model: str, band_path: Path | None, place: FR.Place, options: OV.Options | None = None
) -> Figure:
    """The mock-up page of a (synthetic) run: the map page of a real run, with the mock-up mark."""
    reading = read_run(cfg, model, band_path, place, options)
    _, no_data = class_polygons(cfg, reading)
    extra = [] if reading.overlays is None else OV.polygons(cfg, reading.cells, reading.overlays)
    mark = next(row.text for row in reading.table if row.key == "synthetic.mark")
    layers = _with_overlays(map_layers(cfg, reading, no_data), extra)
    return FF.map_figure(layers, reading.texts, reading.table, reading.footer, mark)


def map_layers(cfg: Config, reading: Reading, no_data: gpd.GeoDataFrame) -> FF.MapLayers:
    """What the map page draws, in the cells' CRS; the boundary and a base layer only where their file exists.

    A base layer is filtered by ``field.base_filter``; with a boundary it is cut there, and its part outside the
    boundary up to the frame becomes the faint context. The classes come as two images: the lower-priority fill below
    the base lines and the three priority classes above them.
    """
    crs = reading.cells.crs
    xy = (reading.cells["x"].to_numpy(), reading.cells["y"].to_numpy())
    lattice = _lattice(cfg, reading.cells)
    image, extent = FF.class_image(lattice, xy, reading.classes, reading.table, levels=FF.LOWER_LEVELS)
    priority, _ = FF.class_image(lattice, xy, reading.classes, reading.table, levels=FF.PRIORITY_LEVELS)
    present = {name: cfg.path(name) for name in ("boundary", *cfg.field_map.base_layers)}
    frames = {name: gpd.read_file(path).to_crs(crs) for name, path in present.items() if path.exists()}
    boundary = frames.pop("boundary", None)
    for name, rule in cfg.field_map.base_filter.items():
        if name in frames:
            frames[name] = FF.filtered(frames[name], rule)
    context: dict[str, gpd.GeoDataFrame] = {}
    if boundary is not None and len(boundary):
        area, view = boundary.geometry.union_all(), shapely.box(*FF.view_box(tuple(boundary.total_bounds)))
        for name in list(frames):
            frames[name], context[name] = FF.split_context(frames[name], area, view)
    view = FF.view_box(tuple(boundary.total_bounds)) if boundary is not None and len(boundary) else None
    places = _place_labels(cfg, crs, view)
    return FF.MapLayers(image, extent, no_data, boundary, frames, places, context, str(crs), priority)


def _place_labels(cfg: Config, crs: Any, bounds: tuple[float, ...] | None) -> tuple[FF.PlaceLabel, ...]:
    """The names of every label layer, largest first, of the features inside ``bounds``, the map's frame (left,
    bottom, right, top; not the boundary's bounding box: owner, 2026-12-08); a missing layer refused."""
    labels: list[FF.PlaceLabel] = []
    for layer in cfg.field_map.place_labels:
        path = cfg.resolve(Path(layer.path))
        found = path if path.suffix else resolve_stem(path)
        if found is None or not found.is_file():
            raise FileNotFoundError(f"field.place_labels: no layer at {layer.path!r} (a stem or a file under the root)")
        frame = gpd.read_file(found).to_crs(crs)
        if bounds is not None:
            frame = frame[frame.intersects(shapely.box(*bounds))]
        labels.extend(FF.largest(frame, layer))
    return tuple(labels)

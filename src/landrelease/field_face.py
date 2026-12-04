# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's page: the map with what a reader needs to find their way on it, the legend beside it.

Added after the owner's review of the mock-ups (2026-12-04):

* :func:`map_figure` - the classes as an image on the heat-map lattice (:func:`class_image`), the no-map-data hatch,
  the boundary dashed, the base layers of ``field.base_layers`` with a short legend naming them in plain words, the
  largest named places of ``field.place_labels``, a scale bar and a north arrow; the legend of
  :mod:`landrelease.field_render` beside it. With a ``mark`` (the mock-ups) the mark is drawn across the map and in
  the footer; a real run passes none;
* :func:`largest` - which features of a label layer are named: the ``count`` largest by ``size_field``, else by
  area (polygons) or length (lines);
* :func:`scale_length_km` - the scale bar's length.

The page is drawn in the run's projected CRS, so the scale bar's kilometres are the map's. The north arrow points to
grid north, the top of the page; in a UTM zone that lies within a few degrees of true north. Every name on the page
comes from the label table or, for places, from the configured layer at run time; none is written in code. It does
not cut the area into sheets (proposed 2026-12-04, waiting for the owner).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from landrelease.field_config import PlaceLayer
from landrelease.field_map import FieldTexts
from landrelease.field_render import BOUNDARY_GREY, Footer, _pyplot, _rows, draw_legend
from landrelease.field_text import Label
from landrelease.heatmap import Lattice

if TYPE_CHECKING:
    import geopandas as gpd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

A3 = (16.54, 11.69)
#: Base-layer line widths and point size; the colours are the table's.
BASE_STYLE = {"roads": {"linewidth": 0.8}, "waterways": {"linewidth": 1.2}, "buildings": {"markersize": 2}}
LABEL_COLOURS = {"place": "#252525", "line": "#2171b5"}
HALO = 2.5


@dataclass(frozen=True)
class PlaceLabel:
    """One name on the map: its text, where it goes (run CRS), and its kind (``place`` or ``line``)."""

    text: str
    x: float
    y: float
    kind: str


@dataclass(frozen=True)
class MapLayers:
    """What the map shows: the class image and its extent (left, right, bottom, top), the hatch, the boundary, the
    base layers by key (GeoDataFrames, in drawing order) and the place names. ``no_map_data`` and ``boundary`` may be
    ``None``."""

    image: np.ndarray
    extent: tuple[float, float, float, float]
    no_map_data: Any
    boundary: Any
    base: dict[str, Any]
    places: tuple[PlaceLabel, ...] = ()


# --------------------------------------------------------------------------- pure parts


def _rgb(colour: str) -> tuple[int, int, int]:
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def class_image(
    lattice: Lattice, xy: tuple[np.ndarray, np.ndarray], classes: np.ndarray, table: list[Label]
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """An RGBA ``uint8`` image of the classes on ``lattice`` (row 0 at the top), in the table's colours and
    opacities; no map data and cells off the grid are clear. Returns it with its extent (left, right, bottom, top)."""
    rows = _rows(table)
    image = np.zeros((len(lattice.ys), len(lattice.xs), 4), dtype=np.uint8)
    r, c = lattice.pixels(*xy)
    for n in (1, 2, 3, 4):
        row = rows[f"class.{n}.label"]
        chosen = classes == n
        image[r[chosen], c[chosen]] = (*_rgb(row.colour), round(float(row.opacity) * 255))
    half = lattice.step / 2
    extent = (lattice.xs[0] - half, lattice.xs[-1] + half, lattice.ys[0] - half, lattice.ys[-1] + half)
    return image, tuple(float(v) for v in extent)


def scale_length_km(width_m: float) -> float:
    """The scale bar: the largest 1, 2 or 5 × 10^k km that is at most a fifth of the map's width (metres)."""
    target = width_m / 5 / 1000
    power = 10.0 ** math.floor(math.log10(target))
    best = max(step * power for step in (1, 2, 5) if step * power <= target + 1e-12)
    return float(f"{best:.6g}")


def largest(frame: gpd.GeoDataFrame, layer: PlaceLayer) -> tuple[PlaceLabel, ...]:
    """The ``layer.count`` largest named features of ``frame``, largest first, ties in file order.

    Size is ``layer.size_field`` when set, else area for polygons and length for lines; points need the field.
    A feature without a name or a size is skipped. Raises ``KeyError`` for a missing field, naming it.
    """
    for name in (layer.name_field, layer.size_field):
        if name is not None and name not in frame.columns:
            raise KeyError(f"place layer {layer.path!r} has no field {name!r}; it has {sorted(frame.columns)}")
    names = frame[layer.name_field].astype("string").str.strip()
    lines = frame.geom_type.isin(["LineString", "MultiLineString"]).to_numpy()
    size = _sizes(frame, layer, lines)
    keep = (names.fillna("") != "").to_numpy() & np.isfinite(size)
    order = [i for i in np.argsort(-size, kind="stable") if keep[i]][: layer.count]
    return tuple(_label(str(names.iloc[i]), frame.geometry.iloc[i], bool(lines[i])) for i in order)


def _sizes(frame: gpd.GeoDataFrame, layer: PlaceLayer, lines: np.ndarray) -> np.ndarray:
    if layer.size_field is not None:
        return pd.to_numeric(frame[layer.size_field], errors="coerce").to_numpy(dtype="float64")
    points = frame.geom_type.isin(["Point", "MultiPoint"]).to_numpy()
    if points.any():
        raise ValueError(f"place layer {layer.path!r} holds points: set size_field to rank them, e.g. a population")
    return np.where(lines, frame.geometry.length.to_numpy(), frame.geometry.area.to_numpy())


def _label(text: str, geom: Any, line: bool) -> PlaceLabel:
    if line:
        anchor = geom.interpolate(0.5, normalized=True)
    elif geom.geom_type == "Point":
        anchor = geom
    else:
        anchor = geom.representative_point()
    return PlaceLabel(text, float(anchor.x), float(anchor.y), "line" if line else "place")


# --------------------------------------------------------------------------- drawing


def map_figure(layers: MapLayers, texts: FieldTexts, table: list[Label], footer: Footer, mark: str | None) -> Figure:
    """One A3 landscape page: the map left, the legend right; ``mark`` across the map and in the footer when given."""
    plt = _pyplot()
    rows = _rows(table)
    figure = plt.figure(figsize=A3)
    ax = figure.add_axes((0.03, 0.1, 0.56, 0.84))
    ax.set_axis_off()
    for name, frame in layers.base.items():
        if len(frame):
            frame.plot(ax=ax, zorder=1, color=rows[f"base.{name}"].colour, **BASE_STYLE[name])
    ax.imshow(layers.image, extent=layers.extent, origin="upper", interpolation="nearest", zorder=2)
    grey = rows["no_map_data.label"].colour
    if layers.no_map_data is not None and len(layers.no_map_data):
        layers.no_map_data.plot(ax=ax, facecolor="none", edgecolor=grey, hatch="//", linewidth=0.3, zorder=3)
    if layers.boundary is not None:
        layers.boundary.boundary.plot(ax=ax, color=BOUNDARY_GREY, linestyle="--", linewidth=1.0, zorder=4)
    left, right = _frame(ax, layers)
    _place_names(ax, layers.places)
    _north_arrow(ax, rows)
    _scale_bar(ax, rows, left, right - left)
    _base_legend(ax, rows, list(layers.base))
    if mark is not None:
        face = {"fontsize": 22, "color": "#4d4d4d", "alpha": 0.35, "rotation": 30, "ha": "center", "va": "center"}
        ax.text(0.5, 0.5, mark, transform=ax.transAxes, zorder=7, **face)
    legend_ax = figure.add_axes((0.63, 0.06, 0.35, 0.88))
    draw_legend(legend_ax, texts, table, footer, synthetic=mark is not None)
    return figure


def _frame(ax: Axes, layers: MapLayers) -> tuple[float, float]:
    """Limit the map to the boundary (or the class image) with a small margin; return its left and right."""
    left, right, bottom, top = layers.extent
    if layers.boundary is not None and len(layers.boundary):
        left, bottom, right, top = (float(v) for v in layers.boundary.total_bounds)
    pad = 0.02 * max(right - left, top - bottom)
    ax.set_xlim(left - pad, right + pad)
    ax.set_ylim(bottom - pad, top + pad)
    ax.set_aspect("equal")
    return left - pad, right + pad


def _place_names(ax: Axes, places: tuple[PlaceLabel, ...]) -> None:
    from matplotlib import patheffects

    halo = [patheffects.withStroke(linewidth=HALO, foreground="white")]
    for place in places:
        style = "italic" if place.kind == "line" else "normal"
        look = {"style": style, "color": LABEL_COLOURS[place.kind], "path_effects": halo}
        ax.text(place.x, place.y, place.text, fontsize=9, ha="center", va="center", zorder=6, clip_on=True, **look)


def _north_arrow(ax: Axes, rows: dict[str, Label]) -> None:
    """An arrow to the top of the page, "N" above it, just right of the map's top corner."""
    arrow = {"arrowstyle": "-|>", "color": "#252525", "linewidth": 1.5, "mutation_scale": 14}
    where = {"xycoords": "axes fraction", "annotation_clip": False}
    ax.annotate("", xy=(1.03, 0.97), xytext=(1.03, 0.89), arrowprops=arrow, **where)
    look = {"ha": "center", "va": "bottom", "fontsize": 12, "fontweight": "bold", "clip_on": False}
    ax.text(1.03, 0.975, rows["face.north"].text, transform=ax.transAxes, **look)


def _scale_bar(ax: Axes, rows: dict[str, Label], left: float, width_m: float) -> None:
    """A black-and-white bar below the map's lower left corner, in the map's own metres."""
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import blended_transform_factory

    km = scale_length_km(width_m)
    half = km * 1000 / 2
    along = blended_transform_factory(ax.transData, ax.transAxes)
    for i, colour in enumerate(("#252525", "white")):
        look = {"facecolor": colour, "edgecolor": "#252525", "linewidth": 0.6, "clip_on": False}
        ax.add_patch(Rectangle((left + i * half, -0.03), half, 0.012, transform=along, **look))
    words = rows["face.scale"].text.replace("{scale_km}", f"{km:g}")
    ax.text(left, -0.035, "0", transform=along, ha="center", va="top", fontsize=8, clip_on=False)
    ax.text(left + 2 * half, -0.035, words, transform=along, ha="center", va="top", fontsize=8, clip_on=False)


def _base_legend(ax: Axes, rows: dict[str, Label], names: list[str]) -> None:
    """The base layers drawn, each a short swatch and its plain name, in a row below the map's lower right."""
    x = 0.55
    for name in names:
        row = rows[f"base.{name}"]
        if row.pattern == "point":
            ax.plot([x + 0.02], [-0.024], "o", color=row.colour, markersize=3, transform=ax.transAxes, clip_on=False)
        else:
            style = {"color": row.colour, "linewidth": BASE_STYLE[name]["linewidth"] * 1.5}
            ax.plot([x, x + 0.04], [-0.024, -0.024], transform=ax.transAxes, clip_on=False, **style)
        ax.text(x + 0.05, -0.024, row.text, transform=ax.transAxes, va="center", fontsize=9, clip_on=False)
        x += 0.15

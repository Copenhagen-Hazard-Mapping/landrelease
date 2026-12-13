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

After the owner looked at run K's real map (2026-12-07): rivers thinner, above the classes and below the roads,
roads a little stronger, so they help to find places (:data:`BASE_ZORDER`, :data:`BASE_STYLE`); the base lines
outside the boundary faint (:data:`CONTEXT_ALPHA`) and cut at the frame (:func:`split_context`); a base layer's
classes filtered by ``field.base_filter`` (:func:`filtered`); place names with a dot, none overlapping another, the
first kept; the boundary in the base legend; the north arrow on the map; latitude and longitude ticks along the frame
(:mod:`landrelease.field_grid`); the sources line and the hazard line at the page's foot.

After the owner's second look (2026-12-07, step 20): roads thinner and lighter, drawn below the three priority classes
and above the lower-priority fill and the rivers, so no cell of classes 1 to 3 is covered by a line (the class image
split by level: :data:`PRIORITY_LEVELS` above the lines, :data:`LOWER_LEVELS` below); a place name that would leave
the frame or lie under the north arrow's ground goes to another side of its dot (:data:`SIDES`), measured after the
map's aspect is applied; the page logs how many names it drew and left out (counts only).
"""

from __future__ import annotations

import logging
import math
import textwrap
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from landrelease import field_grid
from landrelease.field_config import BaseFilter, PlaceLayer
from landrelease.field_map import FieldTexts
from landrelease.field_render import BOUNDARY_GREY, LEGEND_AXES, Footer, _pyplot, _rows, draw_legend, foot_lines
from landrelease.field_text import Label
from landrelease.heatmap import Lattice

if TYPE_CHECKING:
    import geopandas as gpd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

log = logging.getLogger(__name__)

A3 = (16.54, 11.69)
#: Base-layer line widths and point size; the colours are the table's. Rivers thin, roads thin and light.
BASE_STYLE = {"roads": {"linewidth": 0.6}, "waterways": {"linewidth": 0.5}, "buildings": {"markersize": 2}}
#: The classes drawn above the base lines, and those below them.
PRIORITY_LEVELS = (1, 2, 3)
LOWER_LEVELS = (4,)
#: The levels: buildings, the lower-priority fill (:data:`CLASS_ZORDER`), rivers, roads, then the priority classes.
CLASS_ZORDER = 2
#: The least pixels per inch of the class images in a PDF: the 100 ppi of the sheets of steps 29 to 31, at which
#: a viewer's smoothing blurs an edge by a hundredth of an inch (owner, 2026-12-13).
IMAGE_PPI = 100
BASE_ZORDER = {"buildings": 1.5, "waterways": 2.2, "roads": 2.5}
PRIORITY_ZORDER = 2.8
#: The overlays of the field map's options: above the priority classes, below the no-map-data hatch and the boundary.
OVERLAY_ZORDER = 2.9
#: Where a place name may go, in order: offset from its dot (points) and alignment. Upper right first.
SIDES = (((3, 3), "left", "bottom"), ((-3, 3), "right", "bottom"), ((3, -3), "left", "top"), ((-3, -3), "right", "top"))
#: The base lines outside the boundary: this opacity, and their width scaled by :data:`CONTEXT_WIDTH`.
CONTEXT_ALPHA = 0.3
CONTEXT_WIDTH = 0.7
#: The frame's margin around the boundary, a share of its larger side; context lines are cut there.
MARGIN = 0.04
#: The foot lines' wrap width in characters: an A3 page's width at 7.5 pt.
FOOT_WRAP = 210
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
    #: The base layers' parts outside the boundary, by key, drawn faint (:func:`split_context`).
    context: dict[str, Any] = field(default_factory=dict)
    #: The map's CRS, for the latitude and longitude ticks; ``None`` draws none.
    crs: str | None = None
    #: The classes of :data:`PRIORITY_LEVELS`, drawn above the base lines; ``None`` draws ``image`` alone.
    priority: np.ndarray | None = None
    #: The overlays of the field map's options (:mod:`landrelease.field_overlays`), each its cells' squares and its
    #: label-table key, drawn above the classes in order; none by default.
    overlays: tuple[tuple[Any, str], ...] = ()


# --------------------------------------------------------------------------- pure parts


def _rgb(colour: str) -> tuple[int, int, int]:
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def class_image(
    lattice: Lattice,
    xy: tuple[np.ndarray, np.ndarray],
    classes: np.ndarray,
    table: list[Label],
    levels: tuple[int, ...] = (1, 2, 3, 4),
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """An RGBA ``uint8`` image of the classes in ``levels`` on ``lattice`` (row 0 at the top), in the table's colours
    and opacities; other classes, no map data and cells off the grid are clear. Returns it with its extent (left,
    right, bottom, top)."""
    rows = _rows(table)
    image = np.zeros((len(lattice.ys), len(lattice.xs), 4), dtype=np.uint8)
    r, c = lattice.pixels(*xy)
    for n in levels:
        row = rows[f"class.{n}.label"]
        chosen = classes == n
        image[r[chosen], c[chosen]] = (*_rgb(row.colour), round(float(row.opacity) * 255))
    half = lattice.step / 2
    extent = (lattice.xs[0] - half, lattice.xs[-1] + half, lattice.ys[0] - half, lattice.ys[-1] + half)
    return image, tuple(float(v) for v in extent)


def bled(image: np.ndarray) -> np.ndarray:
    """``image`` with every clear pixel given the colour of the nearest drawn one, still clear.

    A PDF keeps a clear pixel's colour beside its soft mask; left black, a viewer that smooths the image while
    scaling blends that black into each edge, a grey fringe round every class (owner, 2026-12-13). Bled, it can blend
    only the colours drawn. An image with nothing drawn is returned as it is; it is not drawn (:func:`map_figure`).
    """
    clear = image[..., 3] == 0
    if not clear.any() or clear.all():
        return image
    from scipy import ndimage

    nearest = ndimage.distance_transform_edt(clear, return_distances=False, return_indices=True)
    out = image.copy()
    out[..., :3] = image[nearest[0], nearest[1], :3]
    return out


def under_priority(lower: np.ndarray, priority: np.ndarray) -> np.ndarray:
    """The lower-priority fill laid under the priority classes too, so an edge between them blends two class colours,
    never the page. The priority classes are opaque, so what is seen does not change."""
    drawn = lower[..., 3] > 0
    if not drawn.any():
        return lower
    out = lower.copy()
    out[priority[..., 3] > 0] = lower[drawn][0]
    return out


def _class_images(ax: Axes, layers: MapLayers) -> None:
    """The classes: one image, or the lower-priority fill below the base lines and the priority classes above them;
    each bled (:func:`bled`), the fill also under the priority classes (:func:`under_priority`).

    Interpolation "none": a PDF then holds each image as it is, so the bled colours reach the file; resampled
    ("nearest"), matplotlib premultiplies by alpha and every clear pixel turns black again. The PNG draws "none" as
    "nearest". Each cell is repeated to at least :data:`IMAGE_PPI` (:func:`cell_repeat`), so a viewer that smooths the
    image blends only a thin seam at each edge, as on the sheets before."""
    look = {"extent": layers.extent, "origin": "upper", "interpolation": "none"}
    lower = layers.image if layers.priority is None else under_priority(layers.image, layers.priority)
    width_in = ax.get_position().width * ax.figure.get_figwidth()
    for image, zorder in ((lower, CLASS_ZORDER), (layers.priority, PRIORITY_ZORDER)):
        if image is not None and (image[..., 3] > 0).any():
            k = cell_repeat(image.shape[1], width_in)
            ax.imshow(np.repeat(np.repeat(bled(image), k, axis=0), k, axis=1), zorder=zorder, **look)


def cell_repeat(columns: int, width_in: float) -> int:
    """How often each cell is repeated so an image of ``columns`` cells across ``width_in`` inches holds at least
    :data:`IMAGE_PPI` pixels per inch."""
    return max(1, math.ceil(IMAGE_PPI * width_in / columns))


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
    ranked = size if layer.size_order == "smallest_first" else -size
    order = [i for i in np.argsort(ranked, kind="stable") if keep[i]][: layer.count]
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


def filtered(frame: gpd.GeoDataFrame, rule: BaseFilter) -> gpd.GeoDataFrame:
    """The features of ``frame`` whose ``rule.column`` holds one of ``rule.keep``; a missing column is refused."""
    if rule.column not in frame.columns:
        raise KeyError(f"field.base_filter: the layer has no column {rule.column!r}; it has {sorted(frame.columns)}")
    return frame[frame[rule.column].astype("string").isin(rule.keep).fillna(False).to_numpy(dtype=bool)]


def split_context(frame: gpd.GeoDataFrame, area: Any, view: Any) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """``frame`` cut into its part inside ``area`` and its part outside it but inside ``view`` (the frame)."""
    import geopandas as gpd

    return gpd.clip(frame, area), gpd.clip(frame, view.difference(area))


def view_box(bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """The frame around ``bounds`` (left, bottom, right, top): a margin of :data:`MARGIN` of the larger side."""
    left, bottom, right, top = bounds
    pad = MARGIN * max(right - left, top - bottom)
    return left - pad, bottom - pad, right + pad, top + pad


# --------------------------------------------------------------------------- drawing


def map_figure(layers: MapLayers, texts: FieldTexts, table: list[Label], footer: Footer, mark: str | None) -> Figure:
    """One A3 landscape page: the map left, the legend right; ``mark`` across the map and in the footer when given."""
    plt = _pyplot()
    rows = _rows(table)
    figure = plt.figure(figsize=A3)
    ax = figure.add_axes((0.05, 0.1, 0.54, 0.82))
    ax.set_axis_off()
    _base(ax, rows, layers)
    _class_images(ax, layers)
    _overlays(ax, rows, layers.overlays)
    grey = rows["no_map_data.label"].colour
    if layers.no_map_data is not None and len(layers.no_map_data):
        layers.no_map_data.plot(ax=ax, facecolor="none", edgecolor=grey, hatch="//", linewidth=0.3, zorder=3)
    if layers.boundary is not None:
        layers.boundary.boundary.plot(ax=ax, color=BOUNDARY_GREY, linestyle="--", linewidth=1.0, zorder=4)
    bounds = _frame(ax, layers)
    ground = _north_arrow(ax, rows)
    _place_names(ax, layers.places, ground)
    _scale_bar(ax, rows, bounds[0], bounds[2] - bounds[0])
    _base_legend(ax, rows, [*layers.base, *(["boundary"] if layers.boundary is not None else [])])
    if layers.crs is not None:
        _graticule(ax, field_grid.ticks(layers.crs, bounds))
    _foot(figure, foot_lines(footer, table))
    if mark is not None:
        face = {"fontsize": 22, "color": "#4d4d4d", "alpha": 0.35, "rotation": 30, "ha": "center", "va": "center"}
        ax.text(0.5, 0.5, mark, transform=ax.transAxes, zorder=7, **face)
    legend_ax = figure.add_axes(LEGEND_AXES["A3"][1])
    draw_legend(legend_ax, texts, table, footer, synthetic=mark is not None)
    return figure


def _overlays(ax: Axes, rows: dict[str, Label], overlays: tuple[tuple[Any, str], ...]) -> None:
    """Each overlay above the classes and the roads (:data:`OVERLAY_ZORDER`): a solid fill in the table's colour, or
    sparse small dots in its colour that leave the class colour, the lines and the names readable."""
    from landrelease.field_render import dots_style

    for i, (frame, key) in enumerate(overlays):
        row = rows[key]
        if frame is None or not len(frame):
            continue
        zorder = OVERLAY_ZORDER + 0.01 * i
        if row.pattern == "dots":
            frame.plot(ax=ax, zorder=zorder, **dots_style(row))
        else:
            frame.plot(ax=ax, color=row.colour, alpha=float(row.opacity), linewidth=0.0, zorder=zorder)


def _foot(figure: Figure, lines: list[str]) -> None:
    """The sources line and the hazard line at the page's foot, each wrapped to :data:`FOOT_WRAP` characters."""
    y = 0.045
    for line in lines:
        wrapped = textwrap.wrap(line, FOOT_WRAP)
        figure.text(0.05, y, "\n".join(wrapped), fontsize=7.5, color="#333333", va="top")
        y -= 0.013 * len(wrapped) + 0.004


def _base(ax: Axes, rows: dict[str, Label], layers: MapLayers) -> None:
    """The base layers in a fixed order (buildings, rivers, roads); their context outside the boundary faint."""
    for name in sorted({*layers.base, *layers.context}, key=lambda n: BASE_ZORDER[n]):
        style = {"color": rows[f"base.{name}"].colour, **BASE_STYLE[name]}
        frame = layers.base.get(name)
        if frame is not None and len(frame):
            frame.plot(ax=ax, zorder=BASE_ZORDER[name], **style)
        outside = layers.context.get(name)
        if outside is not None and len(outside):
            faint = {key: value * CONTEXT_WIDTH for key, value in BASE_STYLE[name].items()}
            outside.plot(ax=ax, zorder=BASE_ZORDER[name], alpha=CONTEXT_ALPHA, **{**style, **faint})


def _frame(ax: Axes, layers: MapLayers) -> tuple[float, float, float, float]:
    """Limit the map to the boundary (or the class image) with :data:`MARGIN`; return the frame's bounds."""
    left, right, bottom, top = layers.extent
    if layers.boundary is not None and len(layers.boundary):
        left, bottom, right, top = (float(v) for v in layers.boundary.total_bounds)
    bounds = view_box((left, bottom, right, top))
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_aspect("equal")
    return bounds


def _graticule(ax: Axes, ticks: field_grid.Ticks) -> None:
    """Short ticks into the map at each crossing, the label outside the frame: longitude on top, latitude left."""
    from matplotlib.transforms import blended_transform_factory

    look = {"color": "#252525", "linewidth": 0.6, "clip_on": False, "zorder": 6}
    text = {"fontsize": 7, "color": "#252525", "clip_on": False}
    along_x = blended_transform_factory(ax.transData, ax.transAxes)
    along_y = blended_transform_factory(ax.transAxes, ax.transData)
    for x, words in ticks.top:
        ax.plot([x, x], [1.0, 0.985], transform=along_x, **look)
        ax.plot([x, x], [0.0, 0.015], transform=along_x, **look)
        ax.text(x, 1.008, words, transform=along_x, ha="center", va="bottom", **text)
    for y, words in ticks.left:
        ax.plot([0.0, 0.012], [y, y], transform=along_y, **look)
        ax.plot([1.0, 0.988], [y, y], transform=along_y, **look)
        ax.text(-0.008, y, words, transform=along_y, ha="right", va="center", rotation=90, **text)


def _place_names(ax: Axes, places: tuple[PlaceLabel, ...], ground: Any) -> None:
    """Each name on the first side of its dot that lies inside the frame and off the north arrow's ``ground``; a
    name with no such side, or overlapping a name already drawn (the first, the larger, keeps the spot), is left out.
    Logs the counts drawn and left out."""
    ax.apply_aspect()  # the frame's final box: the names are measured where they will be drawn
    renderer = ax.figure.canvas.get_renderer()
    frame, blocked = ax.get_window_extent(renderer), ground.get_window_extent(renderer)
    taken: list[Any] = []
    for place in places:
        text = _placed(ax, place, renderer, frame, blocked)
        if text is None:
            continue
        extent = text.get_window_extent(renderer)
        if any(extent.overlaps(other) for other in taken):
            text.remove()
            continue
        taken.append(extent)
        if place.kind == "place":
            ax.plot([place.x], [place.y], "o", color=LABEL_COLOURS["place"], markersize=2.5, zorder=6)
    if places:
        left_out = len(places) - len(taken)
        log.info("place names: %d of %d drawn, %d left out for lack of room", len(taken), len(places), left_out)


def _placed(ax: Axes, place: PlaceLabel, renderer: Any, frame: Any, blocked: Any) -> Any:
    """The name's text on its first side (:data:`SIDES`; a line's name centred) inside ``frame`` and off
    ``blocked``, or ``None``."""
    from matplotlib import patheffects

    point = place.kind == "place"
    halo = [patheffects.withStroke(linewidth=HALO, foreground="white")]
    look = {"style": "normal" if point else "italic", "color": LABEL_COLOURS[place.kind], "path_effects": halo}
    for offset, ha, va in SIDES if point else (((0, 0), "center", "center"),):
        where = {"xytext": offset, "textcoords": "offset points", "ha": ha, "va": va, "zorder": 6}
        text = ax.annotate(place.text, (place.x, place.y), fontsize=9, annotation_clip=True, **where, **look)
        extent = text.get_window_extent(renderer)
        inside = frame.x0 <= extent.x0 and extent.x1 <= frame.x1 and frame.y0 <= extent.y0 and extent.y1 <= frame.y1
        if inside and not extent.overlaps(blocked):
            return text
        text.remove()
    return None


def _north_arrow(ax: Axes, rows: dict[str, Label]) -> Any:
    """An arrow to the top of the page, "N" above it, inside the map's top right corner on a white ground; returns
    the ground, which no place name may cover."""
    from matplotlib.patches import Rectangle

    look_ground = {"facecolor": "white", "edgecolor": "#bdbdbd", "linewidth": 0.5, "alpha": 0.9, "zorder": 7}
    ground = ax.add_patch(Rectangle((0.925, 0.84), 0.05, 0.14, transform=ax.transAxes, **look_ground))
    arrow = {"arrowstyle": "-|>", "color": "#252525", "linewidth": 1.5, "mutation_scale": 14}
    where = {"xycoords": "axes fraction", "annotation_clip": False, "zorder": 8}
    ax.annotate("", xy=(0.95, 0.93), xytext=(0.95, 0.855), arrowprops=arrow, **where)
    look = {"ha": "center", "va": "bottom", "fontsize": 12, "fontweight": "bold", "zorder": 8}
    ax.text(0.95, 0.935, rows["face.north"].text, transform=ax.transAxes, **look)
    return ground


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
    x = 0.4
    for name in names:
        row = rows[f"base.{name}"]
        if row.pattern == "point":
            ax.plot([x + 0.02], [-0.024], "o", color=row.colour, markersize=3, transform=ax.transAxes, clip_on=False)
        else:
            width = BASE_STYLE.get(name, {"linewidth": 0.67})["linewidth"] * 1.5
            style = {"color": row.colour, "linewidth": width, "linestyle": "--" if row.pattern == "dash" else "-"}
            ax.plot([x, x + 0.04], [-0.024, -0.024], transform=ax.transAxes, clip_on=False, **style)
        ax.text(x + 0.05, -0.024, row.text, transform=ax.transAxes, va="center", fontsize=9, clip_on=False)
        x += 0.15

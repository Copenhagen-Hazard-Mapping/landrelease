# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map after the owner's second look at run K's real map (2026-12-07, step 20, items 2a-2b). Synthetic.

Written before the code. Pinned:

* a. roads thinner and lighter, drawn below the three priority classes and above the lower-priority fill and the
  rivers: no cell of classes 1 to 3 is covered by a line; the class image is split by level for that;
* b. a place name near the map frame's edge is placed on another side of its dot so it stays inside the frame, never
  under the north arrow's ground, and the names' places are measured after the map's aspect is applied; the page
  logs how many names it drew and how many it left out for lack of room (counts only).
"""

from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, box
from test_field_review import CRS, _footer, _texts

from landrelease import field_face as FF
from landrelease import field_text as FT
from landrelease.heatmap import Lattice

pytest.importorskip("matplotlib")

LEFT, BOTTOM, RIGHT, TOP = 400_000.0, 4_000_000.0, 410_000.0, 4_008_000.0


@pytest.fixture(scope="module")
def table() -> list[FT.Label]:
    return FT.load_labels()


def _lattice() -> Lattice:
    return Lattice(np.arange(40) * 250.0 + LEFT + 125, np.arange(32) * 250.0 + BOTTOM + 125, 250.0, CRS)


def _layers(table, places=()) -> FF.MapLayers:
    """Class 1 in the left half, class 4 in the right; one road and one river across the middle."""
    lattice = _lattice()
    xs, ys = np.meshgrid(lattice.xs, lattice.ys)
    classes = np.where(xs.ravel() < (LEFT + RIGHT) / 2, 1, 4).astype("uint8")
    xy = (xs.ravel(), ys.ravel())
    low, extent = FF.class_image(lattice, xy, classes, table, levels=FF.LOWER_LEVELS)
    high, _ = FF.class_image(lattice, xy, classes, table, levels=FF.PRIORITY_LEVELS)
    middle = (BOTTOM + TOP) / 2
    base = {
        "roads": gpd.GeoDataFrame(geometry=[LineString([(LEFT, middle), (RIGHT, middle)])], crs=CRS),
        "waterways": gpd.GeoDataFrame(geometry=[LineString([(LEFT, middle + 500), (RIGHT, middle + 500)])], crs=CRS),
    }
    boundary = gpd.GeoDataFrame(geometry=[box(LEFT, BOTTOM, RIGHT, TOP)], crs=CRS)
    return FF.MapLayers(low, extent, None, boundary, base, tuple(places), priority=high)


def _figure(table, places=()):
    figure = FF.map_figure(_layers(table, places), _texts(table), table, _footer(), mark=None)
    figure.canvas.draw()
    return figure


def _rgb(figure, ax, x: float, y: float, rows: int = 0) -> np.ndarray:
    """The page's colour at data point (x, y); with ``rows`` the darkest of that many pixel rows around it."""
    pixels = np.asarray(figure.canvas.buffer_rgba())[..., :3].astype(int)
    px, py = ax.transData.transform((x, y))
    row, col = pixels.shape[0] - round(py), round(px)
    window = pixels[row - rows : row + rows + 1, col]
    return window[window.sum(axis=1).argmin()]


def _hex(colour: str) -> np.ndarray:
    return np.array([int(colour[i : i + 2], 16) for i in (1, 3, 5)])


# --------------------------------------------------------------------------- a. roads below the priority classes


def test_the_drawing_order_puts_roads_between_the_lower_fill_and_the_priority_classes():
    assert FF.CLASS_ZORDER < FF.BASE_ZORDER["waterways"] < FF.BASE_ZORDER["roads"] < FF.PRIORITY_ZORDER
    assert FF.PRIORITY_ZORDER < 3  # below the no-map-data hatch and the boundary
    assert FF.PRIORITY_LEVELS == (1, 2, 3) and FF.LOWER_LEVELS == (4,)


def test_roads_are_thinner_and_lighter_than_on_run_ks_first_real_map(table):
    rows = {row.key: row for row in table}
    assert FF.BASE_STYLE["roads"]["linewidth"] <= 0.6
    assert FF.BASE_STYLE["waterways"]["linewidth"] < FF.BASE_STYLE["roads"]["linewidth"]
    assert min(_hex(rows["base.roads"].colour)) >= 0x99  # was #737373; solid, so dense knots do not darken
    assert "alpha" not in FF.BASE_STYLE["roads"]


def test_the_class_image_can_hold_only_some_levels(table):
    lattice = _lattice()
    xs, ys = np.meshgrid(lattice.xs, lattice.ys)
    classes = (np.arange(xs.size) % 5).astype("uint8")
    xy = (xs.ravel(), ys.ravel())
    every, _ = FF.class_image(lattice, xy, classes, table)
    high, _ = FF.class_image(lattice, xy, classes, table, levels=FF.PRIORITY_LEVELS)
    low, _ = FF.class_image(lattice, xy, classes, table, levels=FF.LOWER_LEVELS)
    assert (high[..., 3] > 0).sum() + (low[..., 3] > 0).sum() == (every[..., 3] > 0).sum()
    assert not ((high[..., 3] > 0) & (low[..., 3] > 0)).any()
    assert np.array_equal(np.where(high[..., 3:] > 0, high, low), every)


def test_no_cell_of_a_priority_class_is_covered_by_a_line(table):
    figure = _figure(table)
    ax = figure.axes[0]
    rows = {row.key: row for row in table}
    middle = (BOTTOM + TOP) / 2
    for y in (middle, middle + 500):  # the road, the river
        assert np.abs(_rgb(figure, ax, LEFT + 2_000, y, rows=3) - _hex(rows["class.1.label"].colour)).max() <= 2


def test_roads_still_show_on_the_lower_priority_fill(table):
    figure = _figure(table)
    ax = figure.axes[0]
    middle = (BOTTOM + TOP) / 2
    on_road = _rgb(figure, ax, RIGHT - 2_000, middle, rows=3).sum()
    beside = _rgb(figure, ax, RIGHT - 2_000, middle - 1_500).sum()
    assert on_road < beside - 30


def test_the_priority_image_lies_above_every_line_and_the_lower_fill_below(table):
    from matplotlib.collections import LineCollection

    ax = _figure(table).axes[0]
    images = sorted(ax.get_images(), key=lambda image: image.get_zorder())
    assert [image.get_zorder() for image in images] == [FF.CLASS_ZORDER, FF.PRIORITY_ZORDER]
    rows = {row.key: row for row in table}
    base = {tuple(_hex(rows[f"base.{name}"].colour)) for name in ("roads", "waterways")}
    lines = [
        c.get_zorder()
        for c in ax.findobj(LineCollection)
        if tuple(np.round(c.get_colors()[0][:3] * 255).astype(int)) in base
    ]
    assert len(lines) == 2 and max(lines) < FF.PRIORITY_ZORDER and min(lines) > FF.CLASS_ZORDER


def test_without_a_priority_image_the_one_image_is_drawn_as_before(table):
    layers = _layers(table)
    lattice = _lattice()
    xs, ys = np.meshgrid(lattice.xs, lattice.ys)
    image, extent = FF.class_image(lattice, (xs.ravel(), ys.ravel()), np.ones(xs.size, dtype="uint8"), table)
    one = FF.MapLayers(image, extent, None, layers.boundary, layers.base)
    ax = FF.map_figure(one, _texts(table), table, _footer(), mark=None).axes[0]
    assert [image.get_zorder() for image in ax.get_images()] == [FF.CLASS_ZORDER]


# --------------------------------------------------------------------------- b. names near the frame's edge


def _name_box(figure, name: str):
    ax = figure.axes[0]
    found = [t for t in ax.texts if t.get_text() == name]
    assert len(found) == 1, f"{name!r} not drawn"
    return found[0].get_window_extent(figure.canvas.get_renderer())


def _inside(inner, outer) -> bool:
    return (
        inner.x0 >= outer.x0 - 0.5
        and inner.x1 <= outer.x1 + 0.5
        and inner.y0 >= outer.y0 - 0.5
        and inner.y1 <= outer.y1 + 0.5
    )


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (RIGHT - 100, (BOTTOM + TOP) / 2),  # right edge: the name goes left of its dot
        ((LEFT + RIGHT) / 2, TOP - 50),  # top edge: below its dot
        (RIGHT - 100, BOTTOM + 50),  # lower right corner
    ],
)
def test_a_name_near_the_frames_edge_is_drawn_inside_the_frame(table, x, y):
    place = FF.PlaceLabel("Edge Town With A Long Name", x, y, "place")
    figure = _figure(table, places=(place,))
    ax = figure.axes[0]
    assert _inside(_name_box(figure, place.text), ax.get_window_extent(figure.canvas.get_renderer()))


def test_a_name_beside_the_north_arrow_is_not_drawn_under_its_ground(table):
    from matplotlib.patches import Rectangle

    place = FF.PlaceLabel("Corner Town", RIGHT - 1_400, TOP - 300, "place")
    figure = _figure(table, places=(place,))
    ax = figure.axes[0]
    renderer = figure.canvas.get_renderer()
    ground = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_zorder() == 7]  # the arrow's ground
    assert len(ground) == 1
    found = _name_box(figure, place.text)
    assert not found.overlaps(ground[0].get_window_extent(renderer))
    assert found.x1 < ax.transData.transform((place.x, place.y))[0]  # moved to the left of its dot


def test_a_name_with_room_on_its_first_side_keeps_the_upper_right(table):
    place = FF.PlaceLabel("Town Alpha", (LEFT + RIGHT) / 2, (BOTTOM + TOP) / 2, "place")
    figure = _figure(table, places=(place,))
    ax = figure.axes[0]
    px, py = ax.transData.transform((place.x, place.y))
    found = _name_box(figure, place.text)
    assert found.x0 > px and found.y0 > py


def test_the_page_logs_how_many_names_it_drew_and_left_out(table, caplog):
    places = (
        FF.PlaceLabel("Town Alpha", 404_000.0, 4_004_000.0, "place"),
        FF.PlaceLabel("Town Beta", 404_050.0, 4_004_020.0, "place"),  # overlaps Alpha: left out, the first kept
        FF.PlaceLabel("Edge Town", RIGHT - 100, 4_002_000.0, "place"),
        FF.PlaceLabel("Hidden Town", 409_860.0, 4_007_520.0, "place"),  # its dot under the north arrow's ground
    )
    with caplog.at_level(logging.INFO, logger="landrelease.field_face"):
        figure = _figure(table, places=places)
    drawn = [t.get_text() for t in figure.axes[0].texts]
    assert "Town Alpha" in drawn and "Edge Town" in drawn
    assert "Town Beta" not in drawn and "Hidden Town" not in drawn
    assert "place names: 2 of 4 drawn, 2 left out for lack of room" in caplog.text
    assert "Beta" not in caplog.text and "Hidden" not in caplog.text  # counts only, no name

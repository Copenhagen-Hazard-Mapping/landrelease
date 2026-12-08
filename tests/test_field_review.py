# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map after the owner looked at run K's real map (2026-12-07, items 2a-2i). Synthetic only.

Written before the code. Pinned:

* a. the face says "Latest hazard data: <date>. Later changes are not shown."; the notes say the date is when the
  hazard records were last received and that the export date at source is to be confirmed;
* b, c. rivers thinner and below the roads, both above the classes (since step 20 above the lower-priority fill
  only, below classes 1 to 3: ``test_field_roads_labels``); ``field.base_filter`` keeps only named classes
  of a column of a base layer, off by default;
* d. base lines outside the boundary drawn faint and cut at the map's frame, inside at full strength;
* e. place labels ranked largest (or smallest) first, at most ``count``, none overlapping another;
* f. the boundary named in the base legend; the north arrow on the map;
* g. latitude and longitude ticks along the frame;
* i. a sources line at the foot of the face and a sources block in the notes, from ``field.sources``; one hazard
  line from ``--hazard-source``, off by default, refused when empty or multi-line. No credit line.
"""

from __future__ import annotations

import re
from datetime import date

import geopandas as gpd
import numpy as np
import pytest
from conftest import _small_config_dict
from pyproj import Transformer
from shapely.geometry import LineString, Point, box

from landrelease import field_face as FF
from landrelease import field_grid as FG
from landrelease import field_map as FM
from landrelease import field_render as FR
from landrelease import field_text as FT
from landrelease.config import Config
from landrelease.field_config import BaseFilter, FieldCfg, PlaceLayer, Sources
from landrelease.heatmap import Lattice

pytest.importorskip("matplotlib")

CRS = "EPSG:32638"
SOURCES = Sources(face="Synthetic base data: Source One, Source Two.", notes=("Roads: Source One.", "Rivers: Two."))
PLACE = FR.Place(date(2026, 6, 30), "Area A", None, "Synthetic hazard records")


@pytest.fixture(scope="module")
def table() -> list[FT.Label]:
    return FT.load_labels()


def _footer(place: FR.Place = PLACE, sources: Sources = SOURCES) -> FR.Footer:
    return FR.Footer("abc-20261207T000000Z", "2026-12-07", "random_forest", "positive", "zero excluded", place, sources)


def _texts(table) -> FM.FieldTexts:
    shares = [0.005 * i for i in range(1, 201)]
    ks = [FM.budget_count(s, 1000) for s in shares]
    curve = {"n_flagged": ks, "hazard_area_covered": {"targets": [min(1.0, 2 * s**0.5) for s in shares]}}
    table_rows = [{"n_flagged": 10, "flagged_area_km2": 0.625, "polygon_pod": {"n_polygons": 60}}]
    artefact = {"models": {"rf": {"curve": curve, "table": table_rows}}}
    return FM.field_texts(table, FM.class_plan(FM.read_curve(artefact, "rf"), FieldCfg()), (0.04,) * 4)


def _layers(table, places=(), context=None, crs=CRS) -> FF.MapLayers:
    lattice = Lattice(np.arange(40) * 250.0 + 400_125, np.arange(32) * 250.0 + 4_000_125, 250.0, CRS)
    xs, ys = np.meshgrid(lattice.xs, lattice.ys)
    image, extent = FF.class_image(lattice, (xs.ravel(), ys.ravel()), (np.arange(xs.size) % 5).astype("uint8"), table)
    base = {
        "roads": gpd.GeoDataFrame(geometry=[LineString([(400_000, 4_000_000), (410_000, 4_008_000)])], crs=CRS),
        "waterways": gpd.GeoDataFrame(geometry=[LineString([(400_000, 4_008_000), (410_000, 4_000_000)])], crs=CRS),
    }
    boundary = gpd.GeoDataFrame(geometry=[box(400_000, 4_000_000, 410_000, 4_008_000)], crs=CRS)
    return FF.MapLayers(image, extent, None, boundary, base, tuple(places), context or {}, crs)


def _figure(table, **kwargs):
    return FF.map_figure(_layers(table, **kwargs), _texts(table), table, _footer(), mark=None)


# --------------------------------------------------------------------------- a. the date line


def test_the_face_says_latest_hazard_data_and_that_later_changes_are_not_shown(table):
    assert FR.face_lines(_footer(), table)[1] == "Latest hazard data: 30 June 2026. Later changes are not shown."


def test_the_notes_say_the_date_is_when_the_records_were_last_received(table):
    lines = FR.sidecar_lines(_footer(), _texts(table))
    assert (
        "Latest hazard data: 2026-06-30, the date the hazard records were last received (given to field-map with "
        "--records-up-to); the export date at source is to be confirmed"
    ) in lines


# --------------------------------------------------------------------------- b, c. draw order, width, class filter


def test_rivers_are_drawn_below_and_thinner_than_roads_and_both_above_the_classes():
    assert FF.CLASS_ZORDER < FF.BASE_ZORDER["waterways"] < FF.BASE_ZORDER["roads"]
    assert FF.BASE_STYLE["waterways"]["linewidth"] < FF.BASE_STYLE["roads"]["linewidth"]
    assert FF.BASE_STYLE["waterways"]["linewidth"] <= 0.6


def test_the_drawn_lines_carry_their_layers_order(table):
    from matplotlib.collections import LineCollection

    figure = _figure(table)
    rows = {row.key: row for row in table}
    by_colour = {}
    for collection in figure.axes[0].findobj(LineCollection):
        colour = "#" + "".join(f"{round(v * 255):02x}" for v in collection.get_colors()[0][:3])
        by_colour[colour] = collection.get_zorder()
    assert by_colour[rows["base.roads"].colour] > by_colour[rows["base.waterways"].colour]


def test_a_base_filter_keeps_only_the_named_classes_and_names_a_missing_column():
    frame = gpd.GeoDataFrame(
        {"waterway": ["river", "canal", "stream", "river", None]},
        geometry=[LineString([(i, 0), (i, 1)]) for i in range(5)],
        crs=CRS,
    )
    kept = FF.filtered(frame, BaseFilter("waterway", ("river",)))
    assert kept["waterway"].tolist() == ["river", "river"]
    with pytest.raises(KeyError, match="kind"):
        FF.filtered(frame, BaseFilter("kind", ("river",)))


def test_the_base_filter_is_off_by_default_and_read_from_the_field_block(tmp_path):
    assert FieldCfg().base_filter == {}
    block = {"base_filter": {"waterways": {"column": "waterway", "keep": ["river", "canal"]}}}
    cfg = Config.from_dict(_small_config_dict() | {"field": block}, root=tmp_path)
    assert cfg.field_map.base_filter == {"waterways": BaseFilter("waterway", ("river", "canal"))}


@pytest.mark.parametrize(
    ("block", "words"),
    [
        ({"base_filter": {"railways": {"column": "c", "keep": ["a"]}}}, "base_filter"),
        ({"base_filter": {"waterways": {"column": "", "keep": ["a"]}}}, "column"),
        ({"base_filter": {"waterways": {"column": "c", "keep": []}}}, "keep"),
        ({"base_filter": {"waterways": {"column": "c", "keep": ["a"], "drop": ["b"]}}}, "drop"),
        ({"sources": {"face": "one\ntwo"}}, "sources"),
        ({"sources": {"notes": ["fine", ""]}}, "sources"),
        ({"sources": {"credit": "someone"}}, "credit"),
        ({"place_labels": [{"path": "t", "name_field": "n", "size_field": "r", "size_order": "up"}]}, "size_order"),
    ],
)
def test_a_bad_filter_sources_or_order_block_is_refused_at_load(tmp_path, block, words):
    with pytest.raises(ValueError, match=words):
        Config.from_dict(_small_config_dict() | {"field": block}, root=tmp_path)


# --------------------------------------------------------------------------- d. context outside the boundary


def test_lines_are_split_at_the_boundary_and_cut_at_the_frame():
    area = box(0, 0, 10, 10)
    view = box(-2, -2, 12, 12)
    frame = gpd.GeoDataFrame(geometry=[LineString([(-50, 5), (50, 5)])], crs=CRS)
    inside, outside = FF.split_context(frame, area, view)
    assert inside.geometry.length.sum() == pytest.approx(10.0)
    assert outside.geometry.length.sum() == pytest.approx(4.0)  # 2 on each side, cut at the frame
    assert inside.geometry.union_all().within(area.buffer(1e-9))


def test_the_context_is_drawn_fainter_than_the_lines_inside(table):
    from matplotlib.collections import LineCollection

    context = {"roads": gpd.GeoDataFrame(geometry=[LineString([(399_700, 3_999_700), (399_800, 4_008_000)])], crs=CRS)}
    figure = _figure(table, context=context)
    alphas = sorted((c.get_alpha() or 1.0) for c in figure.axes[0].findobj(LineCollection))
    assert alphas[0] == pytest.approx(FF.CONTEXT_ALPHA) and FF.CONTEXT_ALPHA <= 0.35
    assert alphas[-1] == pytest.approx(1.0)


# --------------------------------------------------------------------------- e. place names


def test_a_rank_field_can_name_the_smallest_value_first():
    towns = gpd.GeoDataFrame(
        {"name": ["A", "B", "C"], "rank": [3, 1, 2]}, geometry=[Point(0, 0), Point(1, 1), Point(2, 2)], crs=CRS
    )
    layer = PlaceLayer("towns", "name", "rank", 2, "smallest_first")
    assert [label.text for label in FF.largest(towns, layer)] == ["B", "C"]


def test_overlapping_place_names_are_left_out_the_first_kept(table):
    places = (
        FF.PlaceLabel("Town Alpha", 404_000.0, 4_004_000.0, "place"),
        FF.PlaceLabel("Town Beta", 404_050.0, 4_004_020.0, "place"),
        FF.PlaceLabel("Town Gamma", 401_000.0, 4_001_000.0, "place"),
    )
    drawn = FR.drawn_texts(_figure(table, places=places))
    assert "Town Alpha" in drawn and "Town Gamma" in drawn and "Town Beta" not in drawn


# --------------------------------------------------------------------------- f. legend and north arrow


def test_the_base_legend_names_the_boundary(table):
    assert "Area boundary" in FR.drawn_texts(_figure(table))


def test_the_north_arrow_sits_on_the_map(table):
    figure = _figure(table)
    ax = figure.axes[0]
    north = [t for t in ax.texts if t.get_text() == "N"]
    assert len(north) == 1 and north[0].get_transform() == ax.transAxes
    x, y = north[0].get_position()
    assert 0.0 < x < 1.0 and 0.0 < y < 1.0


# --------------------------------------------------------------------------- g. latitude and longitude ticks


def test_the_ticks_lie_where_their_meridian_or_parallel_crosses_the_frame():
    bounds = (400_000.0, 4_000_000.0, 480_000.0, 4_060_000.0)
    ticks = FG.ticks(CRS, bounds)
    to_geo = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    assert 2 <= len(ticks.top) <= 8 and 2 <= len(ticks.left) <= 8
    for x, label in ticks.top:
        lon, _ = to_geo.transform(x, bounds[3])
        assert FG.parse(label) == pytest.approx(lon, abs=1e-6)
        assert re.fullmatch(r"\d+°(\d\d′)?E", label)
    for y, label in ticks.left:
        _, lat = to_geo.transform(bounds[0], y)
        assert FG.parse(label) == pytest.approx(lat, abs=1e-6)
        assert re.fullmatch(r"\d+°(\d\d′)?N", label)


def test_the_map_carries_the_tick_labels(table):
    drawn = FR.drawn_texts(_figure(table))
    assert any(re.fullmatch(r"\d+°(\d\d′)?E", t) for t in drawn)
    assert any(re.fullmatch(r"\d+°(\d\d′)?N", t) for t in drawn)


# --------------------------------------------------------------------------- i. sources, no credit line


def test_the_face_carries_the_sources_line_and_the_hazard_line_at_its_foot(table):
    drawn = FR.drawn_texts(_figure(table))
    assert "Sources: Synthetic base data: Source One, Source Two." in drawn
    assert "Hazard data: Synthetic hazard records" in drawn


def test_without_sources_or_hazard_line_the_face_has_neither(table):
    footer = _footer(FR.Place(date(2026, 6, 30), "Area A"), Sources())
    figure = FF.map_figure(_layers(table), _texts(table), table, footer, mark=None)
    drawn = FR.drawn_texts(figure)
    assert not [t for t in drawn if t.startswith(("Sources:", "Hazard data:"))]
    lines = FR.sidecar_lines(footer, _texts(table))
    assert "Sources: (not given)" in lines and "Hazard data: (not given)" in lines


def test_the_notes_carry_the_full_sources_block_and_the_hazard_line(table):
    lines = FR.sidecar_lines(_footer(), _texts(table))
    start = lines.index("Sources:")
    assert lines[start + 1 : start + 3] == ["  Roads: Source One.", "  Rivers: Two."]
    assert "Hazard data: Synthetic hazard records (given to field-map with --hazard-source)" in lines


@pytest.mark.parametrize("text", ["", "  ", "one\ntwo"])
def test_an_empty_or_multi_line_hazard_source_is_refused(text):
    with pytest.raises(ValueError, match="hazard-source"):
        FR.Place(date(2026, 6, 30), "Area A", None, text)


def test_no_line_names_who_made_the_map(table):
    rows = {row.key for row in table}
    assert not [key for key in rows if "credit" in key or "author" in key or "made_by" in key]


def test_a_long_sources_line_is_wrapped_and_drawn_whole(table):
    words = " ".join(f"Source{i} (licence {i})" for i in range(40))
    footer = _footer(sources=Sources(face=words))
    figure = FF.map_figure(_layers(table), _texts(table), table, footer, mark=None)
    foot = [t for t in figure.texts if t.get_text().startswith("Sources:")]
    assert len(foot) == 1 and "\n" in foot[0].get_text()
    assert f"Sources: {words}" in FR.drawn_texts(figure)

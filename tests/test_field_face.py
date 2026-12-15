# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's face after the owner's review of the mock-ups (2026-12-04).

* a scale bar and a north arrow on the map;
* a short legend of the base layers in plain words, and only the configured base layers drawn;
* the technical small print (label policy, hazard filter) off the face, in a sidecar file and the PDF's metadata;
* the data cut-off ("Latest hazard data: ...", reworded 2026-12-07) and a place for the area's name; the cut-off is a
  required input of ``field-map``, because no run records it;
* the "does not mean safe" line in bold, "too few hazards" directly below the class list, the owner's wording of
  ``legend.optimistic``;
* the largest named places of a configured layer labelled, read at run time. Every name here is invented.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import geopandas as gpd
import numpy as np
import pytest
import yaml
from conftest import _small_config_dict
from shapely.geometry import LineString, Point, box

from landrelease import field_face as FF
from landrelease import field_map as FM
from landrelease import field_output as FO
from landrelease import field_render as FR
from landrelease import field_text as FT
from landrelease.config import Config
from landrelease.field_config import FieldCfg, PlaceLayer
from landrelease.heatmap import Lattice

pytest.importorskip("matplotlib")

PLACE = FR.Place(date(2026, 6, 30), "Area A")


@pytest.fixture(scope="module")
def table() -> list[FT.Label]:
    return FT.load_labels()


def _rows(table):
    return {row.key: row for row in table}


def _footer(place: FR.Place = PLACE) -> FR.Footer:
    return FR.Footer(
        run_id="abc123-20261204T000000Z",
        date="2026-12-04",
        model="random_forest",
        label_policy="positive, unknown",
        hazard_filter="zero excluded",
        place=place,
    )


def _plan(n_sites: int = 60) -> FM.ClassPlan:
    shares = [0.005 * i for i in range(1, 201)]
    ks = [FM.budget_count(s, 1000) for s in shares]
    artefact = {
        "models": {
            "rf": {
                "curve": {"n_flagged": ks, "hazard_area_covered": {"targets": [min(1.0, 2 * s**0.5) for s in shares]}},
                "table": [{"n_flagged": 10, "flagged_area_km2": 0.625, "polygon_pod": {"n_polygons": n_sites}}],
            }
        }
    }
    return FM.class_plan(FM.read_curve(artefact, "rf"), FieldCfg())


def _texts(table, n_sites: int = 60) -> FM.FieldTexts:
    return FM.field_texts(table, _plan(n_sites), (0.04,) * 4)


def _text_objects(figure):
    from matplotlib.text import Text

    return {" ".join(t.get_text().split("\n")): t for t in figure.findobj(Text) if t.get_text().strip()}


# --------------------------------------------------------------------------- the cut-off and the area's name


def test_the_area_and_the_records_cut_off_read_in_plain_words(table):
    expected = ["Area: Area A", "Latest hazard data: 30 June 2026. Later changes are not shown."]
    assert FR.face_lines(_footer(), table) == expected


def test_without_an_area_name_the_face_keeps_a_blank_to_write_it_in(table):
    lines = FR.face_lines(_footer(FR.Place(date(2026, 1, 5))), table)
    assert lines == ["Area: " + "_" * 24, "Latest hazard data: 5 January 2026. Later changes are not shown."]


def test_a_records_date_after_today_is_refused():
    tomorrow = datetime.now(UTC).date() + timedelta(days=1)
    with pytest.raises(ValueError, match="records-up-to"):
        FR.Place(tomorrow)


@pytest.mark.parametrize("name", ["", "   ", "Area\nA", "one two three four five six seven"])
def test_an_empty_multi_line_or_long_area_name_is_refused(name):
    with pytest.raises(ValueError, match="area-name"):
        FR.Place(date(2026, 6, 30), name)


def test_the_face_lines_pass_the_plain_language_check(table):
    rows = _rows(table)
    for key in ("face.area", "face.records", "face.north", "face.scale"):
        assert rows[key].kind == "face_line"
    assert FT.check(table, FT.load_banned()) == []
    bad = [
        FT.Label(**{**row.__dict__, "text": "Safe ground up to {records_date}"}) if row.key == "face.records" else row
        for row in table
    ]
    assert any("face.records" in p and "banned" in p for p in FT.check(bad, FT.load_banned()))


# --------------------------------------------------------------------------- the legend page


def test_the_legend_shows_the_area_and_the_cut_off_under_the_title(table):
    figure = FR.legend_figure(_texts(table), table, _footer(), synthetic=False)
    drawn = _text_objects(figure)
    title = drawn["Ranking Heatmap"].get_position()[1]
    area = drawn["Area: Area A"].get_position()[1]
    records = drawn["Latest hazard data: 30 June 2026. Later changes are not shown."].get_position()[1]
    first_class = drawn["Highest priority"].get_position()[1]
    assert title > area > records > first_class


def test_the_title_is_ranking_heatmap_on_the_legend_page_the_sheet_and_in_the_pdf_metadata(table):
    """The title decided with CHM (2026-12-15), from the label table's one title row."""
    texts = _texts(table)
    assert texts.title == _rows(table)["title"].text == "Ranking Heatmap"
    assert FR.drawn_texts(FR.legend_figure(texts, table, _footer(), synthetic=False)).count("Ranking Heatmap") == 1
    sheet = FF.map_figure(_layers(table), texts, table, _footer(), mark=None)
    assert FR.drawn_texts(sheet).count("Ranking Heatmap") == 1
    footer = _footer()
    expected = f"Ranking Heatmap, run {footer.run_id}, model {footer.model}"
    assert FR.pdf_metadata(footer, texts.title)["Title"] == expected
    assert not [line for line in FR.drawn_texts(sheet) if "survey first" in line.lower()]


def test_the_label_policy_and_the_hazard_filter_are_off_the_face_and_in_the_sidecar(table):
    texts = _texts(table)
    drawn = FR.drawn_texts(FR.legend_figure(texts, table, _footer(), synthetic=False))
    assert not [t for t in drawn if "Label policy" in t or "Hazard filter" in t]
    assert any(t.startswith("run abc123-20261204T000000Z") for t in drawn)
    assert texts.rule_line in drawn
    lines = FR.sidecar_lines(_footer(), texts)
    assert "Label policy: positive, unknown. Hazard filter: zero excluded." in lines
    assert any(line.startswith("Latest hazard data: 2026-06-30, the date the hazard records") for line in lines)
    assert "Area: Area A" in lines and texts.rule_line in lines


def test_the_not_safe_line_is_bold_and_the_other_fixed_lines_are_not(table):
    texts = _texts(table)
    drawn = _text_objects(FR.legend_figure(texts, table, _footer(), synthetic=False))
    lines = dict(texts.lines)
    assert drawn[lines["legend.not_safe"]].get_fontweight() == "bold"
    assert drawn[lines["legend.recorded_only"]].get_fontweight() == "normal"


def test_the_none_line_is_bold_too(table):
    plan = _plan()
    nothing = FM.ClassPlan(plan.rule, plan.edges, (*plan.classes[:3], FM.ClassNumbers(4, 0.9, 1.0, 0.0)), False, False)
    texts = FM.field_texts(table, nothing, (0.04,) * 4)
    drawn = _text_objects(FR.legend_figure(texts, table, _footer(), synthetic=False))
    assert drawn[dict(texts.lines)["legend.not_safe_none"]].get_fontweight() == "bold"


def test_too_few_hazards_sits_directly_below_the_class_list(table):
    texts = _texts(table, n_sites=8)
    drawn = _text_objects(FR.legend_figure(texts, table, _footer(), synthetic=False))
    lines = dict(texts.lines)
    few = drawn[lines["legend.few_hazards"]].get_position()[1]
    last_entry = drawn[texts.no_map_data[1]].get_position()[1]
    others = [drawn[text].get_position()[1] for key, text in texts.lines if key != "legend.few_hazards"]
    assert last_entry > few > max(others)
    assert texts.lines[0][0] == "legend.few_hazards"


def test_the_optimistic_line_is_the_owners_wording(table):
    assert _rows(table)["legend.optimistic"].text == (
        "The numbers come from testing on places where hazards were already known. "
        "In regions with no recorded hazards nearby, the map can miss hazard ground."
    )


# --------------------------------------------------------------------------- the map face


@pytest.mark.parametrize(
    ("width_m", "km"), [(60_000, 10), (1_000_000, 200), (7_000, 1), (3_000, 0.5), (25_000, 5), (240_000, 20)]
)
def test_the_scale_bar_is_one_two_or_five_times_a_power_of_ten_at_most_a_fifth_of_the_width(width_m, km):
    assert FF.scale_length_km(width_m) == km


def _layers(table, base: tuple[str, ...] = ("roads", "waterways"), places: tuple[FF.PlaceLabel, ...] = ()):
    lattice = Lattice(np.arange(10) * 250.0 + 125, np.arange(8) * 250.0 + 125, 250.0, "EPSG:32638")
    xs, ys = np.meshgrid(lattice.xs, lattice.ys)
    classes = (np.arange(xs.size) % 5).astype("uint8")
    image, extent = FF.class_image(lattice, (xs.ravel(), ys.ravel()), classes, table)
    lines = {
        "roads": gpd.GeoDataFrame(geometry=[LineString([(0, 0), (2500, 2000)])], crs="EPSG:32638"),
        "waterways": gpd.GeoDataFrame(geometry=[LineString([(0, 2000), (2500, 0)])], crs="EPSG:32638"),
        "buildings": gpd.GeoDataFrame(geometry=[Point(1000, 1000)], crs="EPSG:32638"),
    }
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 2500, 2000)], crs="EPSG:32638")
    return FF.MapLayers(image, extent, None, boundary, {name: lines[name] for name in base}, places)


def test_the_class_image_carries_each_class_colour_and_leaves_no_map_data_clear(table):
    lattice = Lattice(np.array([125.0, 375.0]), np.array([125.0]), 250.0, "EPSG:32638")
    image, extent = FF.class_image(
        lattice, (np.array([125.0, 375.0]), np.array([125.0, 125.0])), np.array([1, 0], dtype="uint8"), table
    )
    assert image.shape == (1, 2, 4) and image.dtype == np.uint8
    assert tuple(image[0, 0]) == (0x99, 0x00, 0x0D, 255) and image[0, 1, 3] == 0
    assert extent == (0.0, 500.0, 0.0, 250.0)


def test_the_map_face_has_a_scale_bar_a_north_arrow_a_base_legend_and_the_place_names(table):
    places = (FF.PlaceLabel("Town A", 600.0, 900.0, "place"), FF.PlaceLabel("River 1", 1200.0, 1100.0, "line"))
    figure = FF.map_figure(_layers(table, places=places), _texts(table), table, _footer(), mark=None)
    drawn = FR.drawn_texts(figure)
    assert "N" in drawn and "0" in drawn and "0.5 km" in drawn
    assert "Roads" in drawn and "Rivers" in drawn and "Buildings" not in drawn
    assert "Town A" in drawn and "River 1" in drawn
    assert _rows(table)["synthetic.mark"].text not in drawn  # a real run carries no mock-up mark


def test_the_base_legend_names_exactly_the_layers_drawn(table):
    drawn = FR.drawn_texts(FF.map_figure(_layers(table, ("buildings",)), _texts(table), table, _footer(), mark=None))
    assert "Buildings" in drawn and "Roads" not in drawn and "Rivers" not in drawn


def test_a_mock_up_face_carries_the_mark_across_the_map_and_in_the_footer(table):
    mark = _rows(table)["synthetic.mark"].text
    drawn = FR.drawn_texts(FF.map_figure(_layers(table), _texts(table), table, _footer(), mark=mark))
    assert drawn.count(mark) == 2


# --------------------------------------------------------------------------- which places are named


def _towns() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"name": ["Town A", "Town B", "Town C", None], "people": [500, 9000, 2000, 99999]},
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2), Point(3, 3)],
        crs="EPSG:32638",
    )


def test_the_largest_named_places_by_the_size_field_are_labelled():
    labels = FF.largest(_towns(), PlaceLayer(path="towns", name_field="name", size_field="people", count=2))
    assert [label.text for label in labels] == ["Town B", "Town C"]
    assert (labels[0].x, labels[0].y, labels[0].kind) == (1.0, 1.0, "place")


def test_lines_without_a_size_field_are_ranked_by_length_and_labelled_at_their_middle():
    rivers = gpd.GeoDataFrame(
        {"name": ["River 1", "River 2"]},
        geometry=[LineString([(0, 0), (10, 0)]), LineString([(0, 0), (0, 40)])],
        crs="EPSG:32638",
    )
    labels = FF.largest(rivers, PlaceLayer(path="rivers", name_field="name", count=5))
    assert [(label.text, label.x, label.y, label.kind) for label in labels] == [
        ("River 2", 0.0, 20.0, "line"),
        ("River 1", 5.0, 0.0, "line"),
    ]


def test_points_without_a_size_field_or_a_missing_field_are_refused_naming_the_fix():
    with pytest.raises(ValueError, match="size_field"):
        FF.largest(_towns(), PlaceLayer(path="towns", name_field="name"))
    with pytest.raises(KeyError, match="label"):
        FF.largest(_towns(), PlaceLayer(path="towns", name_field="label", size_field="people"))


# --------------------------------------------------------------------------- the config


def test_by_default_roads_and_rivers_are_drawn_and_nothing_is_named():
    cfg = FieldCfg()
    assert cfg.base_layers == ["roads", "waterways"] and cfg.place_labels == ()


def test_place_labels_are_read_from_the_field_block(tmp_path):
    d = _small_config_dict() | {
        "field": {"place_labels": [{"path": "data/raw/towns", "name_field": "name", "size_field": "people"}]}
    }
    cfg = Config.from_dict(d, root=tmp_path)
    assert cfg.field_map.place_labels == (PlaceLayer("data/raw/towns", "name", "people", 10),)


@pytest.mark.parametrize(
    ("block", "words"),
    [
        ({"base_layers": ["roads", "railways"]}, "field.base_layers"),
        ({"base_layers": ["roads", "roads"]}, "field.base_layers"),
        ({"place_labels": [{"path": "towns"}]}, "name_field"),
        ({"place_labels": [{"path": "towns", "name_field": "name", "count": -1}]}, "count"),
        ({"place_labels": [{"path": "towns", "name_field": "name", "count": 51}]}, "count"),
        ({"place_labels": [{"path": "", "name_field": "name"}]}, "path"),
        ({"place_labels": [{"path": "towns", "name_field": "name", "colour": "red"}]}, "colour"),
        ({"place_labels": {"path": "towns"}}, "field.place_labels"),
    ],
)
def test_a_bad_base_or_label_block_is_refused_at_load(tmp_path, block, words):
    with pytest.raises(ValueError, match=words):
        Config.from_dict(_small_config_dict() | {"field": block}, root=tmp_path)


# --------------------------------------------------------------------------- the command on a synthetic run


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    """A synthetic run through predict, with an invented layer of named places."""
    from landrelease import synthetic
    from landrelease.pipeline import Pipeline

    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest"]
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    d["field"] = {
        "min_sites": 3,
        "place_labels": [{"path": "data/raw/towns", "name_field": "name", "size_field": "people", "count": 2}],
    }
    cfg = Config.from_dict(d, root=tmp_path_factory.mktemp("field_face_run"))
    synthetic.generate(cfg)
    Pipeline(cfg).run_all()
    cells = gpd.read_file(cfg.path("predictions"), columns=["cell_id"])
    minx, miny, maxx, maxy = cells.total_bounds
    towns = gpd.GeoDataFrame(
        {"name": ["Town A", "Town B", "Town C"], "people": [300, 200, 100]},
        geometry=[Point(minx + f * (maxx - minx), miny + f * (maxy - miny)) for f in (0.3, 0.5, 0.7)],
        crs=cells.crs,
    )
    towns.to_file(cfg.root / "data" / "raw" / "towns.gpkg", driver="GPKG")
    band = cfg.root / "noise_band.json"
    band.write_text(json.dumps({"schema": FM.NOISE_SCHEMA, "models": {"random_forest": {"class_held_sd": [0.02] * 4}}}))
    (cfg.root / "configs").mkdir()
    (cfg.root / "configs" / "run.yaml").write_text(yaml.safe_dump(d))
    return cfg, band


def test_the_command_writes_the_map_page_and_the_sidecar(finished_run):
    cfg, band = finished_run
    written = {p.name for p in FO.run_field_map(cfg, "random_forest", band, PLACE)}
    assert {"map_random_forest.pdf", "priority_random_forest_notes.txt", "legend_random_forest.pdf"} <= written
    out = cfg.path("field_map")
    notes = (out / "priority_random_forest_notes.txt").read_text(encoding="utf-8")
    assert "Label policy: " in notes and "Hazard filter: " in notes
    assert "Latest hazard data: 2026-06-30" in notes and "Area: Area A" in notes
    for page in ("map_random_forest.pdf", "legend_random_forest.pdf"):
        assert b"Label policy" in (out / page).read_bytes()  # in the PDF's metadata, not on its face


def test_the_map_page_names_the_largest_configured_places(finished_run, table):
    cfg, band = finished_run
    drawn = FR.drawn_texts(FO.mockup_figure(cfg, "random_forest", band, PLACE))
    assert "Town A" in drawn and "Town B" in drawn and "Town C" not in drawn  # count 2
    assert "Area: Area A" in drawn and "Latest hazard data: 30 June 2026. Later changes are not shown." in drawn


def test_the_run_draws_the_priority_classes_above_the_base_lines_and_the_lower_fill_below(finished_run):
    """Step 20, item 2a: no cell of classes 1 to 3 is covered by a line; the two class images split the classes.
    Drawn, the lower fill also lies under the priority classes, which are opaque, so an edge between them blends two
    class colours in a PDF viewer (owner, 2026-12-13)."""
    cfg, band = finished_run
    layers = FO.map_layers(cfg, FO.read_run(cfg, "random_forest", band, PLACE), None)
    low, high = layers.image[..., 3] > 0, layers.priority[..., 3] > 0
    assert high.any() and low.any() and not (high & low).any()
    ax = FO.mockup_figure(cfg, "random_forest", band, PLACE).axes[0]
    images = sorted(ax.get_images(), key=lambda image: image.get_zorder())
    assert [image.get_zorder() for image in images] == [FF.CLASS_ZORDER, FF.PRIORITY_ZORDER]
    k = images[0].get_array().shape[1] // high.shape[1]  # each cell repeated to at least FF.IMAGE_PPI
    assert k >= 1 and images[0].get_array().shape[:2] == (k * high.shape[0], k * high.shape[1])
    drawn_low, drawn_high = (image.get_array()[::k, ::k, 3] > 0 for image in images)
    assert np.array_equal(drawn_high, high) and np.array_equal(drawn_low, low | high)
    assert (images[1].get_array()[::k, ::k, 3][drawn_high] == 255).all()


def test_a_place_inside_the_frame_is_named_though_outside_the_boundarys_bounding_box(finished_run):
    """Step 21, item 2 (owner, 2026-12-08): the places named are those inside the frame the page shows, not those
    inside the boundary's bounding box; a place beyond the frame is still left out."""
    cfg, band = finished_run
    crs = FO.read_run(cfg, "random_forest", band, PLACE).cells.crs
    minx, miny, maxx, maxy = gpd.read_file(cfg.path("boundary")).to_crs(crs).total_bounds
    bottom = FF.view_box((minx, miny, maxx, maxy))[1]
    middle, margin = (minx + maxx) / 2, miny - bottom
    towns = gpd.GeoDataFrame(
        {"name": ["Town South", "Town Beyond"], "rank": [1, 2]},
        geometry=[Point(middle, miny - margin / 4), Point(middle, bottom - margin)],  # inside the frame; beyond it
        crs=crs,
    )
    towns.to_file(cfg.root / "data" / "raw" / "edge_towns.gpkg", driver="GPKG")
    layer = {"path": "data/raw/edge_towns", "name_field": "name", "size_field": "rank", "count": 2}
    other = Config.from_dict(dict(cfg.raw) | {"field": {"min_sites": 3, "place_labels": [layer]}}, root=cfg.root)
    drawn = FR.drawn_texts(FO.mockup_figure(other, "random_forest", band, PLACE))
    assert "Town South" in drawn
    assert "Town Beyond" not in drawn


def test_a_missing_place_layer_is_refused_naming_it(finished_run):
    cfg, band = finished_run
    d = dict(cfg.raw) | {"field": {"place_labels": [{"path": "data/raw/absent", "name_field": "name", "count": 1}]}}
    other = Config.from_dict(d, root=cfg.root)
    with pytest.raises(FileNotFoundError, match="absent"):
        FO.mockup_figure(other, "random_forest", band, PLACE)


def test_the_cli_requires_the_records_cut_off_and_checks_it(finished_run):
    from landrelease import cli

    cfg, band = finished_run
    common = ["field-map", "--config", str(cfg.root / "configs" / "run.yaml"), "--model", "random_forest"]
    common += ["--noise", str(band)]
    for wrong in ([], ["--records-up-to", "30/06/2026"]):
        with pytest.raises(SystemExit) as stop:
            cli.main([*common, *wrong])
        assert stop.value.code == 2
    future = (datetime.now(UTC).date() + timedelta(days=2)).isoformat()
    assert cli.main([*common, "--records-up-to", future]) == 1
    assert cli.main([*common, "--records-up-to", "2026-06-30", "--area-name", "Area A"]) == 0
    assert "Area: Area A" in (cfg.path("field_map") / "priority_random_forest_notes.txt").read_text(encoding="utf-8")


def test_the_sidecar_says_capture_figures_of_another_area_are_not_comparable(table):
    """Owner, 2026-12-07, item 4g: a study region's budgets are shares of another area than the whole run's."""
    lines = FR.sidecar_lines(_footer(), _texts(table))
    assert (
        "Capture figures: each area budget is a share of this run's assessed area, so they are not comparable with "
        "the figures of a run over another area (a study region against the whole country, or the reverse)"
    ) in lines
    assert lines.index(FR.BUDGET_AREA_LINE) == lines.index(FR.NORTH_LINE) + 1


def test_the_sidecar_names_the_north_arrow_as_grid_north(table):
    """Owner, 2026-12-04: the arrow points to grid north, and the notes file says so."""
    lines = FR.sidecar_lines(_footer(), _texts(table))
    assert (
        "North arrow: grid north, the top of the page in the run's projected CRS; not true north "
        "(in a UTM zone the two differ by a few degrees at most)"
    ) in lines


# --------------------------------------------------------------------------- the boundary's source (owner, 2026-12-07)


SOURCE = "geoBoundaries gbOpen, first-level units; attribution required"


def test_the_notes_name_the_boundary_source_after_the_area(table):
    """Owner, 2026-12-07, item 5: the notes file names where the boundary comes from and what it requires."""
    lines = FR.sidecar_lines(_footer(FR.Place(date(2026, 6, 30), "Area A", SOURCE)), _texts(table))
    expected = f"Boundary source: {SOURCE} (given to field-map with --boundary-source)"
    assert expected in lines
    assert lines.index(expected) == lines.index("Area: Area A") + 1


def test_without_a_boundary_source_the_notes_say_it_was_not_given_and_the_face_is_unchanged(table):
    lines = FR.sidecar_lines(_footer(), _texts(table))
    assert "Boundary source: (not given)" in lines
    with_source = _footer(FR.Place(date(2026, 6, 30), "Area A", SOURCE))
    assert FR.face_lines(with_source, table) == FR.face_lines(_footer(), table)


@pytest.mark.parametrize("source", ["", "   ", "line one\nline two"])
def test_an_empty_or_multi_line_boundary_source_is_refused(source):
    with pytest.raises(ValueError, match="boundary-source"):
        FR.Place(date(2026, 6, 30), "Area A", source)


def test_the_cli_writes_the_boundary_source_into_the_notes(finished_run):
    from landrelease import cli

    cfg, band = finished_run
    argv = ["field-map", "--config", str(cfg.root / "configs" / "run.yaml"), "--model", "random_forest"]
    argv += ["--noise", str(band), "--records-up-to", "2026-06-30", "--boundary-source", SOURCE]
    assert cli.main(argv) == 0
    notes = (cfg.path("field_map") / "priority_random_forest_notes.txt").read_text(encoding="utf-8")
    assert f"Boundary source: {SOURCE} (given to field-map with --boundary-source)" in notes


def test_the_cli_writes_the_hazard_source_into_the_notes_and_onto_the_face(finished_run):
    """Owner, 2026-12-07, item 2i: one neutral hazard line, given with --hazard-source."""
    from landrelease import cli

    cfg, band = finished_run
    argv = ["field-map", "--config", str(cfg.root / "configs" / "run.yaml"), "--model", "random_forest"]
    argv += ["--noise", str(band), "--records-up-to", "2026-06-30", "--hazard-source", "Synthetic hazard records"]
    assert cli.main(argv) == 0
    notes = (cfg.path("field_map") / "priority_random_forest_notes.txt").read_text(encoding="utf-8")
    assert "Hazard data: Synthetic hazard records (given to field-map with --hazard-source)" in notes
    assert cli.main([*argv[:-1], "two\nlines"]) == 1

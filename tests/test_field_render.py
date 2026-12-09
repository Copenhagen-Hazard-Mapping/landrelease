# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's drawn outputs: the QGIS styles, the legend page, the mock-up map, and the command around them.

No word is typed into a style or the legend: each is generated from ``field/labels.csv``. The legend may show
nothing besides the table's texts (filled), the run_id, the date, the model and the rule; since 2026-12-04 the label
policy and hazard filter travel in the sidecar and the PDF metadata instead (``test_field_face.py``). The QGIS check
itself is the owner's (field plan, 3.11).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import yaml
from conftest import _small_config_dict

from landrelease import field_map as FM
from landrelease import field_output as FO
from landrelease import field_render as FR
from landrelease import field_text as FT
from landrelease import field_vectors as FV
from landrelease.config import Config
from landrelease.field_config import FieldCfg
from landrelease.heatmap import style_template

pytest.importorskip("matplotlib")


@pytest.fixture(scope="module")
def table() -> list[FT.Label]:
    return FT.load_labels()


def _rows(table):
    return {row.key: row for row in table}


def _rgb(hex_colour: str) -> str:
    return ",".join(str(int(hex_colour[i : i + 2], 16)) for i in (1, 3, 5))


# --------------------------------------------------------------------------- styles


def _shape(element: ET.Element) -> list[tuple[str, tuple[str, ...]]]:
    """Each element's tag and attribute names, in document order: the structure, not the values."""
    return [(e.tag, tuple(sorted(e.attrib))) for e in element.iter() if e.tag != "paletteEntry"]


def test_the_raster_style_has_the_packaged_structure_and_the_table_s_classes(table):
    generated = ET.fromstring(FR.raster_qml(table))
    packaged = ET.fromstring(style_template("class"))
    assert _shape(generated) == _shape(packaged)
    entries = generated.findall(".//paletteEntry")
    rows = _rows(table)
    assert [e.get("value") for e in entries] == ["1", "2", "3", "4"]
    for entry, n in zip(entries, (1, 2, 3, 4), strict=True):
        row = rows[f"class.{n}.label"]
        assert entry.get("color") == row.colour and entry.get("label") == row.text
        assert entry.get("alpha") == str(round(float(row.opacity) * 255))
    assert FR.raster_qml(table).startswith("<!DOCTYPE qgis")


def test_the_class_polygons_style_is_categorised_on_the_class_with_the_table_s_colours(table):
    root = ET.fromstring(FR.classes_qml(table))
    renderer = root.find("renderer-v2")
    assert renderer.get("type") == "categorizedSymbol" and renderer.get("attr") == "class"
    categories = renderer.findall("categories/category")
    rows = _rows(table)
    assert [c.get("value") for c in categories] == ["1", "2", "3", "4"]
    assert [c.get("label") for c in categories] == [rows[f"class.{n}.label"].text for n in (1, 2, 3, 4)]
    for category in categories:
        symbol = renderer.find(f"symbols/symbol[@name='{category.get('symbol')}']")
        row = rows[f"class.{category.get('value')}.label"]
        assert float(symbol.get("alpha")) == pytest.approx(float(row.opacity))
        colour = symbol.find("layer/Option/Option[@name='color']").get("value")
        assert colour == f"{_rgb(row.colour)},255"


def test_the_no_map_data_style_is_a_grey_45_degree_hatch_with_a_dashed_outline(table):
    root = ET.fromstring(FR.no_map_data_qml(table))
    category = root.find("renderer-v2/categories/category")
    assert category.get("value") == "0" and category.get("label") == "No map data"
    layers = root.findall("renderer-v2/symbols/symbol/layer")
    hatch = next(layer for layer in layers if layer.get("class") == "LinePatternFill")
    options = {o.get("name"): o.get("value") for o in hatch.findall("Option/Option")}
    assert options["lineangle"] == "45" and options["distance"] == "2.5" and options["distance_unit"] == "MM"
    line = hatch.find("symbol/layer/Option")
    line_options = {o.get("name"): o.get("value") for o in line.findall("Option")}
    assert line_options["line_color"] == f"{_rgb('#636363')},255" and line_options["line_width"] == "0.3"
    outline = next(layer for layer in layers if layer.get("class") == "SimpleFill")
    outline_options = {o.get("name"): o.get("value") for o in outline.findall("Option/Option")}
    assert outline_options["style"] == "no" and outline_options["outline_style"] == "dash"


def test_the_boundary_style_is_a_dashed_dark_grey_outline_without_fill():
    root = ET.fromstring(FR.boundary_qml())
    assert root.find("renderer-v2").get("type") == "singleSymbol"
    options = {o.get("name"): o.get("value") for o in root.findall("renderer-v2/symbols/symbol/layer/Option/Option")}
    assert options["style"] == "no" and options["outline_style"] == "dash"
    assert options["outline_color"] == f"{_rgb(FR.BOUNDARY_GREY)},255"
    assert not [e for e in root.iter() if e.get("label")]  # no word: the layer panel shows the layer's name


@pytest.mark.parametrize("make", [FR.raster_qml, FR.classes_qml, FR.no_map_data_qml])
def test_every_style_word_comes_from_the_table(table, make):
    texts = {row.text for row in table}
    root = ET.fromstring(make(table))
    labels = [e.get("label") for e in root.iter() if e.get("label")]
    assert labels and set(labels) <= texts


# --------------------------------------------------------------------------- legend


def _plan(n_sites: int = 60, rule: str = "area_share") -> FM.ClassPlan:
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
    return FM.class_plan(FM.read_curve(artefact, "rf"), FieldCfg(rule=rule))


FOOTER = FR.Footer(
    run_id="abc123-20261124T000000Z",
    date="2026-11-24",
    model="random_forest",
    label_policy="suspected, confirmed",
    hazard_filter="targets",
    place=FR.Place(date(2026, 6, 30), "Area A"),
)
PLACE = FOOTER.place


def _allowed(table, texts: FM.FieldTexts) -> set[str]:
    allowed = {row.text for row in table if row.kind in ("title", "class_label", "mockup_mark")}
    allowed |= {c.text for c in texts.classes} | {text for _, text in texts.lines} | set(texts.no_map_data)
    allowed |= set(FR.footer_lines(FOOTER, texts.rule_line)) | set(texts.notes) | set(FR.face_lines(FOOTER, table))
    return allowed


@pytest.mark.parametrize(("n_sites", "rule", "synthetic"), [(60, "area_share", False), (8, "hazard_share", True)])
def test_the_legend_shows_every_label_and_line_and_nothing_else(table, n_sites, rule, synthetic):
    texts = FM.field_texts(table, _plan(n_sites, rule), (0.04,) * 4)
    figure = FR.legend_figure(texts, table, FOOTER, synthetic=synthetic)
    drawn = FR.drawn_texts(figure)
    allowed = _allowed(table, texts)
    assert set(drawn) <= allowed, set(drawn) - allowed
    for c in texts.classes:
        assert c.label in drawn and c.text in drawn
    for _, line in texts.lines:
        assert line in drawn
    assert texts.no_map_data[0] in drawn and texts.title in drawn
    assert (_rows(table)["synthetic.mark"].text in drawn) is synthetic
    assert any(FOOTER.run_id in line for line in drawn) and any(texts.rule_line in line for line in drawn)


def test_the_legend_pdf_is_one_page(table, tmp_path):
    texts = FM.field_texts(table, _plan(), (0.04,) * 4)
    path = FR.save_pdf(FR.legend_figure(texts, table, FOOTER, synthetic=False), tmp_path / "legend.pdf")
    body = path.read_bytes()
    assert body.startswith(b"%PDF") and body.count(b"/Type /Page\n") + body.count(b"/Type /Page ") == 1


# --------------------------------------------------------------------------- the command on a synthetic run


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    """A synthetic run through predict, as `field-map` meets a real one."""
    from landrelease import synthetic
    from landrelease.pipeline import Pipeline

    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest"]
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    d["field"] = {"min_sites": 3}
    cfg = Config.from_dict(d, root=tmp_path_factory.mktemp("field_run"))
    synthetic.generate(cfg)
    pipe = Pipeline(cfg)
    pipe.run_all()
    band = cfg.root / "noise_band.json"
    band.write_text(json.dumps({"schema": FM.NOISE_SCHEMA, "models": {"random_forest": {"class_held_sd": [0.02] * 4}}}))
    (cfg.root / "configs").mkdir()
    (cfg.root / "configs" / "run.yaml").write_text(yaml.safe_dump(d))
    return cfg, band


def test_the_command_writes_every_output_and_the_classes_partition_the_scored_cells(finished_run):
    cfg, band = finished_run
    written = FO.run_field_map(cfg, "random_forest", band, PLACE)
    out = cfg.path("field_map")
    names = {p.name for p in written}
    assert {
        "priority_random_forest.tif",
        "priority_random_forest.qml",
        "priority_random_forest.gpkg",
        "priority_random_forest_lookup.csv",
        "priority_classes.qml",
        "no_map_data.qml",
        "boundary.qml",
        "legend_random_forest.pdf",
    } <= names
    import rasterio

    with rasterio.open(out / "priority_random_forest.tif") as src:
        pixels = src.read(1)
        assert src.nodata == 0 and src.tags()["run_id"]
    surface = pd.read_parquet(cfg.path("final_surface"))
    scored = int(np.isfinite(surface[surface["model"] == "random_forest"]["score"]).sum())
    assert int((pixels > 0).sum()) == scored
    assert set(np.unique(pixels)) <= {0, 1, 2, 3, 4}
    lookup = pd.read_csv(out / "priority_random_forest_lookup.csv")
    assert set(lookup["class"]) == {0, 1, 2, 3, 4}
    assert lookup["hazard_filter"].notna().all() and lookup["label_policy"].notna().all()
    layers = gpd.list_layers(out / "priority_random_forest.gpkg")["name"].tolist()
    assert {"priority_classes", "no_map_data", "lookup"} <= set(layers)
    classes = gpd.read_file(out / "priority_random_forest.gpkg", layer="priority_classes")
    assert sorted(classes["class"]) == [1, 2, 3, 4]
    assert shapely.union_all(classes.geometry.to_numpy()).is_valid
    for layer in ("priority_classes", "no_map_data"):  # owner, 2026-12-09: every record valid as written
        assert gpd.read_file(out / "priority_random_forest.gpkg", layer=layer).is_valid.all(), layer


def test_the_command_writes_the_class_polygons_as_geojson_with_its_style_and_names_it_in_the_notes(finished_run):
    """Owner, 2026-12-09: EPSG:4326, valid on reading back, the class areas kept, the style under its base name."""
    cfg, band = finished_run
    names = {p.name for p in FO.run_field_map(cfg, "random_forest", band, PLACE)}
    out = cfg.path("field_map")
    assert {"priority_random_forest_classes.geojson", "priority_random_forest_classes.qml"} <= names
    back = gpd.read_file(out / "priority_random_forest_classes.geojson")
    projected = gpd.read_file(out / "priority_random_forest.gpkg", layer="priority_classes")
    assert back.crs.to_epsg() == 4326 and back.is_valid.all() and list(back["class"]) == list(projected["class"])
    assert back["hazard_filter"].notna().all() and back["label_policy"].notna().all() and set(back["run_id"]) != {""}
    area, allowed = back.to_crs(projected.crs).area.to_numpy(), FV.snap_allowance_m2(projected)
    assert (np.abs(area - projected.area.to_numpy()) <= projected.area.to_numpy() / 1e6 + allowed).all()
    style = (out / "priority_random_forest_classes.qml").read_text(encoding="utf-8")
    assert style == FR.classes_qml(FT.load_labels())
    notes = (out / "priority_random_forest_notes.txt").read_text(encoding="utf-8").splitlines()
    assert FR.geojson_line("random_forest") in notes


def test_the_command_refuses_without_a_band_file(finished_run, tmp_path):
    cfg, _ = finished_run
    with pytest.raises(FileNotFoundError, match="noise band"):
        FO.run_field_map(cfg, "random_forest", tmp_path / "absent.json", PLACE)


def test_the_summary_holds_numbers_and_words_only(finished_run):
    cfg, band = finished_run
    lines = FO.summary_lines(cfg, "random_forest", band, PLACE)
    text = "\n".join(lines)
    assert "class 1:" in text and "km²" in text and "ladder" in text and "rule" in text
    assert str(cfg.root) not in text and ".gpkg" not in text and ".parquet" not in text


def test_the_mock_up_map_carries_the_synthetic_mark_on_its_face(finished_run, table):
    cfg, band = finished_run
    figure = FO.mockup_figure(cfg, "random_forest", band, PLACE)
    mark = _rows(table)["synthetic.mark"].text
    assert FR.drawn_texts(figure).count(mark) >= 2  # across the face and in the footer


def test_the_cli_writes_the_field_map_prints_the_summary_and_refuses_without_a_band(finished_run, capsys):
    from landrelease import cli

    cfg, band = finished_run
    config = str(cfg.root / "configs" / "run.yaml")
    common = ["field-map", "--config", config, "--model", "random_forest", "--records-up-to", "2026-06-30"]
    assert cli.main([*common, "--noise", str(band)]) == 0
    assert (cfg.path("field_map") / "legend_random_forest.pdf").exists()
    capsys.readouterr()
    assert cli.main([*common, "--noise", str(band), "--summary-only"]) == 0
    out = capsys.readouterr().out
    assert "class 4:" in out and str(cfg.root) not in out
    assert cli.main([*common, "--noise", str(cfg.root / "absent.json")]) == 1


# --------------------------------------------------------------------------- without a noise band (owner, 2026-11-24)


def test_without_a_band_the_command_writes_the_map_on_the_coarsest_ladder_with_the_note(finished_run, table):
    cfg, _ = finished_run
    FO.run_field_map(cfg, "random_forest", None, PLACE)
    lookup = pd.read_csv(cfg.path("field_map") / "priority_random_forest_lookup.csv")
    scored = lookup[lookup["class"] > 0]
    assert set(scored["ladder"]) == {FM.NO_BAND_LADDER} and scored["band"].isna().all()
    reading = FO.read_run(cfg, "random_forest", None, PLACE)
    drawn = FR.drawn_texts(FR.legend_figure(reading.texts, table, reading.footer, synthetic=False))
    assert _rows(table)["legend.no_band"].text in drawn


def test_without_a_band_the_summary_says_band_none(finished_run):
    cfg, _ = finished_run
    lines = FO.summary_lines(cfg, "random_forest", None, PLACE)
    assert all("band none" in line for line in lines if line.startswith("class "))


def test_the_cli_takes_exactly_one_of_a_band_file_and_no_noise_band(finished_run):
    from landrelease import cli

    cfg, band = finished_run
    common = ["field-map", "--config", str(cfg.root / "configs" / "run.yaml"), "--model", "random_forest"]
    common += ["--records-up-to", "2026-06-30"]
    assert cli.main([*common, "--no-noise-band"]) == 0
    for wrong in ([], ["--noise", str(band), "--no-noise-band"]):
        with pytest.raises(SystemExit) as stop:
            cli.main([*common, *wrong])
        assert stop.value.code == 2

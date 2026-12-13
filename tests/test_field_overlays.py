# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's three options, each off by default: a line from the test by time, ground with a hazard on
record, and ground distant from every recorded hazard (owner, 2026-12-11).

With every option off the outputs are those of the code without them; with any option on, the priority raster, the
class polygons, the lookup and the evaluation file the legend reads are unchanged; the overlays name exactly the
cells their rule names; their words pass the plain-language check; the legend still fits its page.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import shutil
import sqlite3
import textwrap
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import shapely
import yaml
from conftest import _small_config_dict
from matplotlib.colors import to_hex

from landrelease import field_map as FM
from landrelease import field_output as FO
from landrelease import field_overlays as OV
from landrelease import field_render as FR
from landrelease import field_text as FT
from landrelease import field_wrap as FW
from landrelease import time_metrics as TM
from landrelease import time_split as TS
from landrelease.config import Config

PLACE = FR.Place(date(2026, 6, 30), "Area A", "a boundary line", "a hazard line")
MODEL = "random_forest"
#: The files whose bytes hold the time they were written: the PDFs' CreationDate, the GeoPackage's timestamps.
STAMPED = {".pdf": re.compile(rb"/CreationDate \([^)]*\)"), ".gpkg": None}
ISO_STAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A synthetic run through predict, its hazards in three label states (released land among them), a band."""
    from landrelease import synthetic
    from landrelease.pipeline import Pipeline

    d = _small_config_dict()
    d["models"]["enabled"] = [MODEL]
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    d["field"] = {"min_sites": 3}
    root = tmp_path_factory.mktemp("overlay_run")
    cfg = Config.from_dict(d, root=root)
    synthetic.generate(cfg)
    hazards = gpd.read_file(cfg.path("hazards"))
    hazards["label_state"] = [("positive", "unknown", "zero")[i % 3] for i in range(len(hazards))]
    hazards.to_file(cfg.path("hazards"), driver="GPKG")
    Pipeline(cfg).run_all()
    band = root / "noise_band.json"
    band.write_text(json.dumps({"schema": FM.NOISE_SCHEMA, "models": {MODEL: {"class_held_sd": [0.02] * 4}}}))
    (root / "configs").mkdir()
    (root / "configs" / "run.yaml").write_text(yaml.safe_dump(d))
    return cfg, band


@pytest.fixture(scope="module")
def gapped(finished, tmp_path_factory):
    """The same run with ten cells of the final surface blanked: a map with cells without data."""
    cfg, _ = finished
    root = tmp_path_factory.mktemp("overlay_gap") / "run"
    shutil.copytree(cfg.root, root)
    gap = Config.from_dict(yaml.safe_load((root / "configs" / "run.yaml").read_text()), root=root)
    surface = pd.read_parquet(gap.path("final_surface"))
    blank = surface["cell_id"].isin(sorted(surface["cell_id"].unique())[:10])
    surface.loc[blank, "score"] = float("nan")
    surface.to_parquet(gap.path("final_surface"), index=False)
    return gap


def _artefact(cfg: Config) -> dict:
    return json.loads(cfg.path("oof_metrics").read_text())


def _later_set(folder: Path, cfg: Config, **change) -> Path:
    """A time-split set's document as ``time-split`` writes it, with stated captures (2 %, 5 %, 10 %: 0.115, 0.225,
    0.332, the owner's figures of 2026-12-11) and this run's label policy."""
    captures = change.pop("captures", (0.06, 0.115, 0.225, 0.332))
    model = change.pop("model", TM.FOREST)
    interval = change.pop("interval", None)
    n = FM.read_curve(_artefact(cfg), MODEL).n_assessed
    figures = zip(TM.PERCENTS, captures, strict=True)
    doc = {
        "schema": TS.SCHEMA,
        "cut_year": 2014,
        "seeds": [42, 1, 2],
        "negatives": {"variant": TS.AS_CONFIGURED, "strategy": "hybrid", "random_fraction": 0.5, "hard_buffers_m": []},
        "counts": {"ranked_cells": n - 5, "test_records": 7},
        "summary": {model: {f"capture_{p}": {"mean": c, "sd": 0.01} for p, c in figures}},
        "label_policy": list(_artefact(cfg).get("positive_label_states") or []),
    }
    if interval is not None:
        row = {"point": 0.33, "low": interval[0], "high": interval[1], "undefined_draws": 0}
        doc["bootstrap"] = {"seed": 42, "draws": 1000, "scores": {model: {"capture_10": row}}}
    doc |= change
    folder.mkdir(parents=True, exist_ok=True)
    (folder / TS.DOCUMENT).write_text(json.dumps(doc))
    return folder


def _normalised(path: Path) -> bytes:
    """A file's bytes with the time it was written taken out: the PDFs' CreationDate, the GeoPackage's
    timestamps (read as its SQL dump). Every other byte counts."""
    if path.suffix == ".pdf":
        return STAMPED[".pdf"].sub(b"", path.read_bytes())
    if path.suffix == ".gpkg":
        con = sqlite3.connect(path)
        try:
            return "\n".join(ISO_STAMP.sub("T", line) for line in con.iterdump()).encode()
        finally:
            con.close()
    return path.read_bytes()


def _write(cfg: Config, band: Path, out: Path, options: OV.Options | None = None) -> dict[str, bytes]:
    if options is None:
        written = FO.run_field_map(cfg, MODEL, band, PLACE, out=out)
    else:
        written = FO.run_field_map(cfg, MODEL, band, PLACE, options, out=out)
    return {p.name: _normalised(p) for p in written}


def _distant_km(cfg: Config) -> float:
    """A distance above the least the option takes, at which some cells of the synthetic scene are distant."""
    cells = FO._cells_with_scores(cfg, MODEL)
    far = OV.target_distances(cfg, cells)
    return max(OV.least_distant_km(cfg.predict.grid_resolution_m) + 0.01, float(np.quantile(far, 0.6)) / 1000)


# --------------------------------------------------------------------------- every option off


def test_with_every_option_off_the_twelve_files_are_those_of_the_code_without_options(finished, tmp_path):
    cfg, band = finished
    without = _write(cfg, band, tmp_path / "without")
    off = _write(cfg, band, tmp_path / "off", OV.Options())
    assert len(without) == 12 and off == without


def test_the_options_are_off_by_default():
    assert not OV.Options().on
    assert OV.Options().later_test is None and OV.Options().hazard_on_record is False
    assert OV.Options().distant_km is None


# --------------------------------------------------------------------------- what an option may not change

UNCHANGED = (
    "priority_random_forest.tif",
    "priority_random_forest_classes.geojson",
    "priority_random_forest_lookup.csv",
    "priority_random_forest.qml",
    "priority_classes.qml",
    "priority_random_forest_classes.qml",
    "no_map_data.qml",
    "boundary.qml",
)


def _options(cfg: Config, tmp_path: Path) -> dict[str, OV.Options]:
    later = _later_set(tmp_path / "set", cfg)
    km = _distant_km(cfg)
    return {
        "later": OV.Options(later_test=later),
        "recorded": OV.Options(hazard_on_record=True),
        "distant": OV.Options(distant_km=km),
        "all": OV.Options(later_test=later, hazard_on_record=True, distant_km=km),
    }


def _gpkg_layer(path: Path, layer: str) -> pd.DataFrame:
    frame = pyogrio.read_dataframe(path, layer=layer)
    if "geometry" not in frame:
        return pd.DataFrame(frame)
    return pd.DataFrame(frame.drop(columns="geometry")).assign(wkb=frame.geometry.to_wkb())


@pytest.mark.parametrize("which", ["later", "recorded", "distant", "all"])
def test_an_option_changes_no_class_value_no_lookup_and_not_the_evaluation_file(finished, tmp_path, which):
    cfg, band = finished
    evaluation = hashlib.sha256(cfg.path("oof_metrics").read_bytes()).hexdigest()
    base = _write(cfg, band, tmp_path / "base")
    on = _write(cfg, band, tmp_path / "on", _options(cfg, tmp_path)[which])
    for name in UNCHANGED:
        assert on[name] == base[name], name
    for layer in ("priority_classes", "no_map_data", "lookup"):
        pd.testing.assert_frame_equal(
            _gpkg_layer(tmp_path / "on" / "priority_random_forest.gpkg", layer),
            _gpkg_layer(tmp_path / "base" / "priority_random_forest.gpkg", layer),
        )
    assert hashlib.sha256(cfg.path("oof_metrics").read_bytes()).hexdigest() == evaluation


def test_each_overlay_is_a_layer_of_its_own_in_the_geopackage_and_a_geojson_with_its_style(finished, tmp_path):
    cfg, band = finished
    names = set(_write(cfg, band, tmp_path / "all", _options(cfg, tmp_path)["all"]))
    for layer in (OV.RECORDED, OV.DISTANT):
        assert {f"priority_random_forest_{layer}.geojson", f"priority_random_forest_{layer}.qml"} <= names
        assert f"{layer}.qml" in names
    layers = {name for name, _ in pyogrio.list_layers(tmp_path / "all" / "priority_random_forest.gpkg")}
    assert layers == {"priority_classes", "no_map_data", "lookup", OV.RECORDED, OV.DISTANT}
    assert len(names) == 12 + 6


# --------------------------------------------------------------------------- which cells


def _squares(cells: pd.DataFrame, step: float) -> np.ndarray:
    x, y, h = cells["x"].to_numpy(), cells["y"].to_numpy(), step / 2
    return shapely.box(x - h, y - h, x + h, y + h)


def _targets(cfg: Config, crs) -> np.ndarray:
    hazards = gpd.read_file(cfg.path("hazards")).to_crs(crs)
    return hazards.geometry[hazards["label_state"].astype(str) != "zero"].to_numpy()


def test_hazard_on_record_is_every_cell_whose_square_overlaps_the_target_ground(finished):
    cfg, _ = finished
    cells = FO._cells_with_scores(cfg, MODEL)
    union = shapely.union_all(_targets(cfg, cells.crs))
    expected = shapely.area(shapely.intersection(_squares(cells, cfg.predict.grid_resolution_m), union)) > 0
    got = OV.recorded_cells(cfg, cells)
    assert got.dtype == bool and np.array_equal(got, expected) and 0 < got.sum() < len(got)


def test_released_land_alone_does_not_make_a_cell_hazard_on_record(finished):
    cfg, _ = finished
    cells = FO._cells_with_scores(cfg, MODEL)
    hazards = gpd.read_file(cfg.path("hazards")).to_crs(cells.crs)
    zero = shapely.union_all(hazards.geometry[hazards["label_state"] == "zero"].to_numpy())
    under_zero = shapely.area(shapely.intersection(_squares(cells, cfg.predict.grid_resolution_m), zero)) > 0
    targets = shapely.union_all(_targets(cfg, cells.crs))
    squares = _squares(cells, cfg.predict.grid_resolution_m)
    only_zero = under_zero & ~(shapely.area(shapely.intersection(squares, targets)) > 0)
    assert not OV.recorded_cells(cfg, cells)[only_zero].any()


def test_distant_ground_is_every_cell_whose_centre_lies_beyond_the_distance_from_the_target_ground(finished):
    cfg, _ = finished
    cells = FO._cells_with_scores(cfg, MODEL)
    union = shapely.union_all(_targets(cfg, cells.crs))
    centre = shapely.points(cells["x"].to_numpy(), cells["y"].to_numpy())
    km = _distant_km(cfg)
    expected = shapely.distance(centre, union) > km * 1000
    got = OV.distant_cells(OV.target_distances(cfg, cells), km)
    assert np.array_equal(got, expected) and 0 < got.sum() < len(got)


def test_no_cell_is_under_both_overlays_and_a_distance_that_would_allow_it_is_refused(finished):
    """A cell over target ground has its centre at most half its diagonal from it; a distance at least that long
    therefore keeps the two overlays apart, and a shorter one is refused."""
    cfg, _ = finished
    cells = FO._cells_with_scores(cfg, MODEL)
    step = cfg.predict.grid_resolution_m
    assert OV.least_distant_km(step) == pytest.approx(step * np.sqrt(2) / 2 / 1000)
    recorded = OV.recorded_cells(cfg, cells)
    distant = OV.distant_cells(OV.target_distances(cfg, cells), OV.least_distant_km(step))
    assert not (recorded & distant).any()
    with pytest.raises(ValueError, match="half the cell's diagonal"):
        OV.Options(distant_km=OV.least_distant_km(step) * 0.9).check(step)
    with pytest.raises(ValueError, match="above 0"):
        OV.Options(distant_km=0).check(step)


def test_the_written_overlay_polygons_cover_exactly_their_cells(finished, tmp_path):
    cfg, band = finished
    _write(cfg, band, tmp_path / "all", _options(cfg, tmp_path)["all"])
    cells = FO._cells_with_scores(cfg, MODEL)
    step = cfg.predict.grid_resolution_m
    rules = {
        OV.RECORDED: OV.recorded_cells(cfg, cells),
        OV.DISTANT: OV.distant_cells(OV.target_distances(cfg, cells), _distant_km(cfg)),
    }
    for layer, mask in rules.items():
        written = gpd.read_file(tmp_path / "all" / "priority_random_forest.gpkg", layer=layer)
        expected = shapely.union_all(_squares(cells, step)[mask])
        assert shapely.area(shapely.symmetric_difference(written.geometry.union_all(), expected)) < 1e-6
        assert written.geometry.area.sum() == pytest.approx(mask.sum() * step * step)


# --------------------------------------------------------------------------- the later test


def test_the_later_shares_are_the_captures_cut_at_the_class_edges_and_sum_to_one():
    shares = OV.later_shares((0.115, 0.225, 0.332))
    assert shares == pytest.approx((0.115, 0.110, 0.107, 0.668))
    assert sum(shares) == pytest.approx(1.0)


def test_the_later_test_reads_the_forest_s_mean_capture_at_the_map_s_edges(finished, tmp_path):
    cfg, _ = finished
    plan = FM.class_plan(FM.read_curve(_artefact(cfg), MODEL), cfg.field_map)
    later = OV.read_later(_later_set(tmp_path / "set", cfg), MODEL, plan.edges, _artefact(cfg))
    assert later.name == "set" and later.cut_year == 2014 and later.seeds == (42, 1, 2)
    assert later.shares == pytest.approx((0.115, 0.110, 0.107, 0.668))


def test_a_set_without_a_budget_at_every_class_edge_is_refused(finished, tmp_path):
    cfg, _ = finished
    artefact = _artefact(cfg)
    with pytest.raises(ValueError, match="15 %"):
        OV.read_later(_later_set(tmp_path / "set", cfg), MODEL, (0.02, 0.05, 0.15), artefact)


def test_a_set_of_another_model_is_refused(finished, tmp_path):
    cfg, _ = finished
    folder = _later_set(tmp_path / "set", cfg, model="lightgbm")
    with pytest.raises(ValueError, match="random_forest"):
        OV.read_later(folder, MODEL, (0.02, 0.05, 0.10), _artefact(cfg))


def test_a_set_whose_ranked_cells_outnumber_this_run_s_assessed_cells_is_refused(finished, tmp_path):
    cfg, _ = finished
    n = FM.read_curve(_artefact(cfg), MODEL).n_assessed
    folder = _later_set(tmp_path / "set", cfg, counts={"ranked_cells": n + 1})
    with pytest.raises(ValueError, match="ranked cells"):
        OV.read_later(folder, MODEL, (0.02, 0.05, 0.10), _artefact(cfg))


def test_a_set_of_another_label_policy_or_schema_or_none_at_all_is_refused(finished, tmp_path):
    cfg, _ = finished
    edges = (0.02, 0.05, 0.10)
    with pytest.raises(ValueError, match="label policy"):
        OV.read_later(_later_set(tmp_path / "a", cfg, label_policy=["other"]), MODEL, edges, _artefact(cfg))
    with pytest.raises(ValueError, match="schema"):
        OV.read_later(_later_set(tmp_path / "b", cfg, schema="something/else"), MODEL, edges, _artefact(cfg))
    with pytest.raises(FileNotFoundError):
        OV.read_later(tmp_path / "none", MODEL, edges, _artefact(cfg))


# --------------------------------------------------------------------------- words


def test_the_new_words_pass_the_plain_language_check_and_name_no_banned_term():
    table = FT.load_labels()
    assert FT.check(table, FT.load_banned()) == []
    rows = {row.key: row for row in table}
    for key in OV.TEXT_KEYS:
        assert rows[key].kind in FT.SCREENED, key
        assert FT.banned_hits(FT.fill_longest(rows[key].text), FT.load_banned()) == [], key


def _texts(cfg: Config, band: Path, tmp_path: Path, which: str) -> tuple[FO.Reading, list[str]]:
    reading = FO.read_run(cfg, MODEL, band, PLACE, _options(cfg, tmp_path)[which])
    figure = FR.legend_figure(reading.texts, reading.table, reading.footer, synthetic=False)
    return reading, FR.drawn_texts(figure)


def test_the_later_line_stands_directly_under_the_not_safe_line(finished, tmp_path):
    cfg, band = finished
    reading, drawn = _texts(cfg, band, tmp_path, "later")
    keys = [key for key, _ in reading.texts.lines]
    assert keys[keys.index("legend.not_safe") + 1] == OV.LATER_LINE
    line = dict(reading.texts.lines)[OV.LATER_LINE]
    assert "recorded up to 2014" in line and "Of the later hazard ground, about half fell" in line
    assert line in drawn
    plain = FO.read_run(cfg, MODEL, band, PLACE)
    assert [c.text for c in reading.texts.classes] == [c.text for c in plain.texts.classes]


def test_without_a_bootstrap_the_later_share_is_worded_on_the_coarsest_ladder():
    assert OV.later_words(0.668) == FM.in_words(0.668, float("inf")) == "about half"
    assert OV.later_words(0.75) == "most" and OV.later_words(0.2) == "a small part"


def test_with_the_set_s_bootstrap_the_band_is_its_half_width_and_picks_the_ladder(finished, tmp_path):
    """0.668 at a band of 0.074: the coarse ladder (bands up to 0.10), between "about half" and "about three
    quarters", nearest "about two thirds" (owner, 2026-12-11)."""
    cfg, band = finished
    later = _later_set(tmp_path / "set", cfg, interval=(0.258, 0.406))
    read = OV.read_later(later, MODEL, (0.02, 0.05, 0.10), _artefact(cfg))
    assert read.interval == (0.258, 0.406) and read.bootstrap_seed == 42
    assert read.band == pytest.approx(0.074)
    assert FM.ladder_for(read.band)[0] == "coarse"
    assert OV.later_words(0.668, 0.074) == "about two thirds"
    reading = FO.read_run(cfg, MODEL, band, PLACE, OV.Options(later_test=later))
    assert "Of the later hazard ground, about two thirds fell" in dict(reading.texts.lines)[OV.LATER_LINE]
    notes = "\n".join(OV.note_lines(reading.overlays, reading.classes, reading.table))
    assert "0.258 to 0.406" in notes and "seed 42" in notes and "ladder coarse" in notes


def test_the_overlay_rows_and_the_fixed_line_are_drawn_only_when_their_option_is_on(finished, tmp_path):
    cfg, band = finished
    rows = {row.key: row.text for row in FT.load_labels()}
    _, off = _texts(cfg, band, tmp_path, "later")
    reading, on = _texts(cfg, band, tmp_path, "all")
    for key in (OV.RECORDED_LABEL, OV.DISTANT_LABEL):
        assert rows[key] in on and rows[key] not in off
    assert rows[OV.RECORDED_LINE] not in on  # in the notes file, not on the sheet (owner, 2026-12-11)
    sentences = {label: sentence for _, label, sentence in reading.texts.overlays}
    # No area: the cells touching a record cover several times the recorded ground (owner, 2026-12-11).
    assert sentences[rows[OV.RECORDED_LABEL]] == "A hazard was recorded here. It may have been removed since."
    assert "km²" not in rows[OV.RECORDED_TEXT] and "{" not in rows[OV.RECORDED_TEXT]
    assert f"More than {OV.km_text(_distant_km(cfg))} km from any recorded hazard" in sentences[rows[OV.DISTANT_LABEL]]


def _text_width(text: str, *, bold: bool = False) -> float:
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    font = FontProperties(size=FW.LINE_SIZE, weight="bold" if bold else "normal")
    return TextToPath().get_text_width_height_descent(text, font, ismath=False)[0]


#: Fixed lines kept off the legend's lines: the band and no-band notes go into the small print (7 pt, its own wrap)
#: and the hazard-on-record line into the notes file, so the measured wrap does not apply to them.
NOT_IN_THE_LINES = {"legend.no_band", *FM.BAND_NOTES.values(), FM.BAND_MIXED, OV.RECORDED_LINE}


def _every_fixed_line() -> list[tuple[str, str]]:
    """Every fixed line drawn among the legend's lines, with every value its placeholders can take: each word of
    the share ladders, each class label, a cut year."""
    words = sorted({w for _, _, low, ladder, high in FM.LADDERS for w in (low[0], *ladder, *(high or ())[:1])})
    table = FT.load_labels()
    labels = [row.text for row in table if row.key.startswith("class.") and row.key.endswith(".label")]
    lines = []
    for row in table:
        if row.kind not in ("fixed_line", "overlay_line") or row.key in NOT_IN_THE_LINES:
            continue
        fills = labels if "{lowest_label}" in row.text else words
        values = {"held_lowest", "later_lowest", "lowest_label"}
        if not values & set(FT._PLACEHOLDER.findall(row.text)):
            lines.append((row.key, row.text))
            continue
        for value in fills:
            text = row.text.replace("{cut_year}", "2014")
            lines += [(row.key, re.sub(r"\{(held_lowest|later_lowest|lowest_label)\}", value, text))]
    return lines


def test_every_fixed_line_fits_the_measure_in_its_own_weight_and_takes_no_more_rows_than_at_78_characters():
    """The measured width for every fixed line (owner, 2026-12-12): no row wider than the measure, the bold lines
    measured in bold, no line on more rows than the 78 characters gave, and no single word left on a last row."""
    lines = _every_fixed_line()
    assert len(lines) >= 35 and {key for key, _ in lines} >= set(FT.REQUIRED_LINES) - NOT_IN_THE_LINES
    for key, line in lines:
        rows = FW.line_rows(key, line)
        bold = key in FW.BOLD_LINES
        assert "{" not in line and " ".join(rows) == line
        assert all(_text_width(row, bold=bold) <= FW.LINE_WIDTH_PT for row in rows), (key, rows)
        assert len(rows) <= len(textwrap.wrap(line, FW.WRAP)), (key, rows)
        assert len(rows) == 1 or len(rows[-1].split()) > 1, (key, rows)


def test_the_fixed_lines_the_owner_reviewed_wrap_as_measured():
    """The rows as reviewed (owner, 2026-12-12): the fixed line on two rows, the bold line now breaking before
    "known"; the no-band note is in the small print, one row at its own wrap, untouched."""
    table = {row.key: row.text for row in FT.load_labels()}
    assert FW.line_rows("legend.recorded_only", table["legend.recorded_only"]) == [
        "The priorities are calculated from the hazards recorded so far and from the land",
        "around them. Ground that nobody has surveyed can rank low for that reason alone.",
    ]
    assert textwrap.wrap(table["legend.no_band"], FW.WRAP + 14) == [table["legend.no_band"]]
    not_safe = table["legend.not_safe"].replace("{held_lowest}", "about two thirds")
    assert FW.line_rows("legend.not_safe", not_safe) == [
        "Lower priority does not mean safe. In testing, about two thirds of the",
        "known hazard ground fell in the lower-priority class.",
    ]


def test_a_single_word_on_the_last_row_takes_the_last_word_of_the_row_above():
    """Rule 2 (owner, 2026-12-12): only if the row above keeps at least three words; otherwise as wrapped."""
    assert FW.no_lone_last_word(["one two three four", "five."]) == ["one two three", "four five."]
    assert FW.no_lone_last_word(["a", "b c d e", "f."]) == ["a", "b c d", "e f."]
    assert FW.no_lone_last_word(["one two three", "four."]) == ["one two three", "four."]  # would keep two
    assert FW.no_lone_last_word(["one two three four", "five six."]) == ["one two three four", "five six."]
    assert FW.no_lone_last_word(["alone."]) == ["alone."]
    assert FW.no_lone_last_word([]) == []


def test_the_class_sentences_keep_their_wrap_and_never_end_on_a_single_word():
    """The third class's sentence ended on a row with "here." alone (owner, 2026-12-13, real sheet of step 31): the
    single-word rule for the class sentences too, at their 70 characters; never more rows than before."""
    table = {row.key: row.text for row in FT.load_labels()}
    words = sorted({w for _, _, low, ladder, high in FM.LADDERS for w in (low[0], *ladder, *(high or ())[:1])})
    for n, share, km, held in itertools.product((1, 2, 3, 4), ("2 %", "5 %", "10 %"), ("72", "2,200", "33,000"), words):
        text = table[f"class.{n}.text"]
        sentence = text.replace("{area_share}", share).replace("{area_km2}", km).replace("{held}", held)
        before, rows = textwrap.wrap(sentence, FW.WRAP - 8), FW.sentence_rows(sentence)
        assert " ".join(rows) == sentence and len(rows) == len(before)
        assert all(len(row) <= FW.WRAP - 8 for row in rows)
        assert len(rows) == 1 or len(rows[-1].split()) > 1, rows
    third = table["class.3.text"].replace("{area_share}", "5 %").replace("{area_km2}", "2,200")
    assert FW.sentence_rows(third.replace("{held}", "about a sixth"))[-1] == "fell here."


def test_the_later_line_fills_each_row_before_it_wraps(finished, tmp_path):
    """Measured, not counted in characters: a row ends only where the next word would pass the width of the other
    lines; "about two thirds" no longer ends a row short of it (owner, 2026-12-11)."""
    cfg, band = finished
    later = _later_set(tmp_path / "set", cfg, interval=(0.258, 0.406))
    reading = FO.read_run(cfg, MODEL, band, PLACE, OV.Options(later_test=later))
    line = dict(reading.texts.lines)[OV.LATER_LINE]
    from matplotlib.text import Text

    figure = FR.legend_figure(reading.texts, reading.table, reading.footer, synthetic=False)
    drawn = next(t.get_text() for t in figure.findobj(Text) if " ".join(t.get_text().split("\n")) == line)
    rows = drawn.split("\n")
    assert len(rows) > 1 and " ".join(rows) == line
    for row, following in itertools.pairwise(rows):
        assert _text_width(row) <= FW.LINE_WIDTH_PT < _text_width(f"{row} {following.split()[0]}")
    assert any("two thirds fell" in row for row in rows)
    shown = {t.get_text() for t in figure.findobj(Text)}
    for key, other in reading.texts.lines:  # every fixed line is drawn as measured (owner, 2026-12-12)
        assert "\n".join(FW.line_rows(key, other)) in shown, key


def _dot_diameter(style: dict) -> float:
    """The median diameter (px at 300 dpi) of the dots a swatch of ``style`` draws, drawn in black and counted at
    half ink, so the size is the shape's whatever its grey."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from scipy import ndimage

    figure = plt.figure(figsize=(2, 2), dpi=300)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, **(style | {"edgecolor": "#000000"})))
    figure.canvas.draw()
    ink = np.asarray(figure.canvas.buffer_rgba())[..., 0] < 128
    plt.close(figure)
    labels, n = ndimage.label(ink)
    return float(2 * np.sqrt(np.median(ndimage.sum(ink, labels, range(1, n + 1))) / np.pi))


def test_the_distant_dots_are_a_dark_grey_at_about_half_their_former_size(finished, tmp_path):
    """Smaller, at the same spacing, so the classes and the names are what one sees first where most of the sheet
    carries them (owner, 2026-12-11): the former dots were #404040 at the hatch's default line. Dark grey, not mid
    grey: a laser printer screens a mid grey, and dots of this size then break up (owner, 2026-12-12)."""
    rows = {row.key: row for row in FT.load_labels()}
    distant = rows[OV.DISTANT_LABEL]
    assert distant.colour == "#505050" and distant.pattern == "dots"
    former = {"facecolor": "none", "edgecolor": "#404040", "hatch": FR.DOTS, "linewidth": 0.0, "hatch_linewidth": 1.0}
    ratio = _dot_diameter(FR.dots_style(distant)) / _dot_diameter(former)
    assert 0.4 <= ratio <= 0.6, ratio
    cfg, band = finished
    page = FO.mockup_figure(cfg, MODEL, band, PLACE, _options(cfg, tmp_path)["distant"])
    hatched = [a for a in page.findobj() if hasattr(a, "get_hatch") and a.get_hatch() == FR.DOTS]
    assert len(hatched) >= 2  # the map's overlay and the legend's swatch
    for artist in hatched:
        assert artist.get_hatch_linewidth() == FR.DOTS_LINEWIDTH
        assert to_hex(np.atleast_2d(artist.get_edgecolor())[0]) == "#505050"
    assert '<Option name="color" value="80,80,80,255" type="QString" />' in FR.overlay_qml(distant)


def test_hazard_on_record_is_blue_green_on_the_sheet_the_swatch_the_pdf_and_the_qgis_style(finished, tmp_path):
    """Grey means no information or background only (owner, 2026-12-13): the hazard on record was #969696, like the
    roads and the dots of "No record nearby"; it is #1a9988, solid."""
    rows = {row.key: row for row in FT.load_labels()}
    recorded = rows[OV.RECORDED_LABEL]
    assert recorded.colour == "#1a9988" and recorded.pattern == "solid" and float(recorded.opacity) == 1.0
    cfg, band = finished
    page = FO.mockup_figure(cfg, MODEL, band, PLACE, _options(cfg, tmp_path)["recorded"])
    filled = [
        a
        for a in page.findobj()
        if hasattr(a, "get_facecolor")
        and len(np.atleast_2d(a.get_facecolor()))
        and to_hex(np.atleast_2d(a.get_facecolor())[0]) == "#1a9988"
    ]
    assert len(filled) >= 2  # the map's overlay and the legend's swatch
    FR.save_pdf(page, tmp_path / "sheet.pdf")
    import zlib

    pdf = (tmp_path / "sheet.pdf").read_bytes()
    streams = b"".join(
        zlib.decompress(m.group(1))
        for m in re.finditer(rb"/FlateDecode.*?stream\n(.*?)\nendstream", pdf, re.DOTALL)
        if not m.group(0).count(b"/Subtype /Image")
    )
    assert re.search(rb"0\.10196\d* 0\.6 0\.53333\d* rg", streams)  # #1a9988 as a fill
    assert '<Option name="color" value="26,153,136,255" type="QString" />' in FR.overlay_qml(recorded)


def _room(figure) -> float:
    """The room (inches) between the lowest text of the drawn legend and the top of its small print."""
    from matplotlib.text import Text

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    texts = [t for t in figure.axes[-1].findobj(Text) if t.get_text().strip()]
    small = [t.get_window_extent(renderer).y1 for t in texts if t.get_fontsize() == FR.SMALL_SIZE]
    upper = [t.get_window_extent(renderer).y0 for t in texts if t.get_fontsize() != FR.SMALL_SIZE]
    return (min(upper) - max(small)) / figure.dpi


def test_with_every_option_on_the_legend_leaves_a_third_of_an_inch_on_the_a4_page_and_the_a3_sheet(finished, tmp_path):
    """A map with no cell without data (as run KN's), the band line in the small print (owner, 2026-12-11: at least
    0.3 in free on both pages)."""
    cfg, band = finished
    reading = FO.read_run(cfg, MODEL, band, PLACE, _options(cfg, tmp_path)["all"])
    assert any(text.startswith("The shares are rounded") for text in reading.texts.notes)
    assert not reading.texts.show_no_map_data
    legend = FR.legend_figure(reading.texts, reading.table, reading.footer, synthetic=True)
    assert _room(legend) >= 0.3
    page = FO.mockup_figure(cfg, MODEL, band, PLACE, _options(cfg, tmp_path)["all"])
    assert _room(page) >= 0.3
    assert tuple(round(v, 6) for v in page.axes[0].get_position(original=True).bounds) == (0.05, 0.1, 0.54, 0.82)
    plain = FO.mockup_figure(cfg, MODEL, band, PLACE)
    plain.canvas.draw()
    assert page.axes[0].get_position().bounds == pytest.approx(plain.axes[0].get_position().bounds)  # frame unmoved
    room = FR.legend_room(reading.texts, reading.table, reading.footer)
    assert room["A4"] == pytest.approx(_room(legend), abs=0.02) and room["A3"] == pytest.approx(_room(page), abs=0.02)


def test_the_no_map_data_row_is_left_out_only_with_an_option_on_and_no_cell_without_data(finished, tmp_path, gapped):
    cfg, band = finished
    off = FO.read_run(cfg, MODEL, band, PLACE)
    assert off.texts.show_no_map_data
    on = FO.read_run(cfg, MODEL, band, PLACE, OV.Options(hazard_on_record=True))
    assert not on.texts.show_no_map_data and on.texts.no_map_data == off.texts.no_map_data
    with_gap = FO.read_run(gapped, MODEL, band, PLACE, OV.Options(hazard_on_record=True))
    assert with_gap.texts.show_no_map_data
    drawn = FR.drawn_texts(FR.legend_figure(on.texts, on.table, on.footer, synthetic=False))
    assert off.texts.no_map_data[0] not in drawn


def test_a_map_with_cells_without_data_and_every_option_on_fits_now_the_lines_are_measured(gapped, finished, tmp_path):
    """Refused while the fixed lines wrapped at 78 characters; measured, they take one row fewer and the legend
    fits on both pages, if only just (owner, 2026-12-12)."""
    _, band = finished
    reading = FO.read_run(gapped, MODEL, band, PLACE, _options(gapped, tmp_path)["all"])
    assert reading.texts.show_no_map_data
    room = FR.legend_room(reading.texts, reading.table, reading.footer)
    assert all(0 <= inches < 0.25 for inches in room.values()), room


def test_options_whose_legend_would_run_into_its_small_print_are_refused_and_never_drawn(
    gapped, finished, tmp_path, monkeypatch
):
    """Never draw an overlap (owner, 2026-12-11). The legend's axes cut to 0.8 of their height on both pages, so
    the same legend runs into its small print."""
    _, band = finished
    options = _options(gapped, tmp_path)["all"]
    short = {page: (size, (x, y, w, 0.8 * h)) for page, (size, (x, y, w, h)) in FR.LEGEND_AXES.items()}
    monkeypatch.setattr(FR, "LEGEND_AXES", short)
    with pytest.raises(ValueError, match=r"would run into its small print \(A4 by .*A3 by"):
        FO.read_run(gapped, MODEL, band, PLACE, options)
    with pytest.raises(ValueError, match="would run into its small print"):
        FO.run_field_map(gapped, MODEL, band, PLACE, options, out=tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


# --------------------------------------------------------------------------- notes, summary, command


def test_the_notes_carry_the_later_set_and_the_overlay_counts_per_class(finished, tmp_path):
    cfg, band = finished
    _write(cfg, band, tmp_path / "all", _options(cfg, tmp_path)["all"])
    notes = (tmp_path / "all" / "priority_random_forest_notes.txt").read_text()
    assert "Second test: set set, cut year 2014, seeds 42, 1, 2, negatives as-configured" in notes
    assert "class 1 0.115, class 2 0.110, class 3 0.107, class 4 0.668" in notes
    assert "trained on fewer records" in notes and "from the first test" in notes
    assert "Hazard on record, cells per class" in notes and "No record nearby" in notes
    assert (  # the sheet gives no area for them
        "They are whole cells that touch any record except released land, so they cover more ground than the "
        "records do." in notes
    )
    assert "The class areas include ground where a hazard is on record." in notes
    assert "measured to the records known at a cut year" in notes


def test_the_summary_prints_the_options_counts(finished, tmp_path):
    cfg, band = finished
    lines = FO.summary_lines(cfg, MODEL, band, PLACE, _options(cfg, tmp_path)["all"])
    assert any(line.startswith("later test set: cut year 2014; shares") for line in lines)
    assert any(line.startswith(f"{OV.RECORDED}: ") for line in lines)
    assert any(line.startswith(f"{OV.DISTANT}: ") for line in lines)
    assert str(cfg.root) not in "\n".join(lines)


def test_the_command_takes_the_options_and_writes_beside_an_existing_map_never_over_it(finished, tmp_path, capsys):
    from landrelease import cli

    cfg, band = finished
    later = _later_set(tmp_path / "set", cfg)
    out = tmp_path / "new_map"
    config = str(cfg.root / "configs" / "run.yaml")
    common = ["field-map", "--config", config, "--model", MODEL, "--records-up-to", "2026-06-30", "--noise", str(band)]
    options = ["--later-test", str(later), "--hazard-on-record", "--distant-km", str(_distant_km(cfg))]
    assert cli.main([*common, *options, "--summary-only"]) == 0
    assert "later test set" in capsys.readouterr().out and not out.exists()
    assert cli.main([*common, *options, "--out-dir", str(out)]) == 0
    assert (out / f"priority_{MODEL}_{OV.RECORDED}.geojson").exists()
    assert cli.main([*common, *options, "--out-dir", str(out)]) == 1  # an existing folder is refused
    assert cli.main([*common, "--distant-km", "0.1", "--out-dir", str(tmp_path / "short")]) == 1

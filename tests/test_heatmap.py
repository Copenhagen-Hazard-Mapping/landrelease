# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Out-of-fold evaluation, group 5: heat-map rasters and their styles.

Every test runs on the synthetic scene after a full ``train`` and ``predict`` with two tabular models
enabled, so ``final_surface.parquet`` holds a model besides the one in ``predictions.gpkg``. The
expected ranking is computed here, not taken from the code under test: assessed cells by score,
highest first, ties by cell id, cut at ``floor(share * n + 0.5)`` cells.
"""

from __future__ import annotations

import dataclasses
import json
import tomllib
import xml.etree.ElementTree as ET
from importlib import resources
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import rasterio
from rasterio.crs import CRS

from landrelease import heatmap
from landrelease.pipeline import Pipeline

MODELS = ["random_forest", "logistic_regression"]
SURFACES = ("final", "oof")
BUDGETS = (0.01, 0.02, 0.05, 0.10)
LABELS = ["top 1 % of area by model rank", "1-2 %", "2-5 %", "5-10 %", "rest"]
DESCRIPTION = "model score (relative, not a calibrated probability)"
FORBIDDEN = ("probability of contamination", "cleared", "cancelled")


@pytest.fixture
def predicted(scene):
    cfg = dataclasses.replace(scene, models=dataclasses.replace(scene.models, enabled=MODELS))
    pipe = Pipeline(cfg)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    pipe.run_predict()
    return cfg


def _tif(cfg, surface: str, model: str, kind: str) -> Path:
    return cfg.path("heatmap") / f"{surface}_{model}_{kind}.tif"


def _scores(cfg, surface: str, model: str) -> pd.Series:
    """The surface's score per cell id, NaN where unscored."""
    frame = pd.read_parquet(cfg.path(f"{surface}_surface"))
    rows = frame[frame["model"] == model]
    return rows.set_index("cell_id")["score"].sort_index()


def _cells(cfg) -> gpd.GeoDataFrame:
    return gpd.read_file(cfg.path("predictions")).sort_values("cell_id").reset_index(drop=True)


def _pixels(src, cells: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = rasterio.transform.rowcol(src.transform, cells.geometry.x, cells.geometry.y)
    return np.asarray(rows), np.asarray(cols)


def _expected_classes(score: pd.Series) -> pd.Series:
    """1-4 by budget, 5 for the rest, 0 where unscored - computed here, independently."""
    assessed = score.dropna()
    order = np.lexsort((assessed.index.to_numpy(), -assessed.to_numpy()))
    ks = [int(np.floor(share * len(assessed) + 0.5)) for share in BUDGETS]
    classes = pd.Series(0, index=score.index, dtype="uint8")
    position = np.empty(len(order), dtype=np.int64)
    position[order] = np.arange(len(order))
    classes[assessed.index] = (np.searchsorted(ks, position, side="right") + 1).astype("uint8")
    return classes


def _every_raster(cfg):
    for surface in SURFACES:
        for model in MODELS:
            yield surface, model


def test_the_pixels_that_are_cells_valid_plus_unscored_equal_the_cell_count(predicted):
    n_cells = len(_cells(predicted))
    for surface, model in _every_raster(predicted):
        n_unscored = int(_scores(predicted, surface, model).isna().sum())
        for kind in ("score", "class"):
            with rasterio.open(_tif(predicted, surface, model, kind)) as src:
                valid = int((src.read(1) != src.nodata).sum())
                assert int(src.tags()["unscored_cells"]) == n_unscored
            assert valid + n_unscored == n_cells, (surface, model, kind)


def test_every_pixel_centre_lies_on_its_cell_point(predicted):
    cells = _cells(predicted)
    with rasterio.open(_tif(predicted, "oof", MODELS[0], "score")) as src:
        rows, cols = _pixels(src, cells)
        assert len(set(zip(rows.tolist(), cols.tolist(), strict=True))) == len(cells), "one pixel per cell"
        x, y = rasterio.transform.xy(src.transform, rows, cols, offset="center")
    assert np.max(np.abs(np.asarray(x) - cells.geometry.x.to_numpy())) <= 1e-6
    assert np.max(np.abs(np.asarray(y) - cells.geometry.y.to_numpy())) <= 1e-6


def test_every_score_pixel_is_its_cells_score_as_float32(predicted):
    cells = _cells(predicted)
    mapped = str(cells["model"].iloc[0])
    for surface, model in _every_raster(predicted):
        score = _scores(predicted, surface, model)
        assert score.index.tolist() == cells["cell_id"].tolist()
        with rasterio.open(_tif(predicted, surface, model, "score")) as src:
            rows, cols = _pixels(src, cells)
            pixels = src.read(1)[rows, cols]
        expected = np.where(score.isna(), -1.0, score.to_numpy()).astype("float32")
        np.testing.assert_array_equal(pixels, expected)
        if surface == "final" and model == mapped:
            np.testing.assert_array_equal(pixels, np.where(cells["risk"].isna(), -1.0, cells["risk"]).astype("float32"))


def test_class_c_or_better_is_the_budgets_flagged_set_and_holds_its_share(predicted):
    cells = _cells(predicted)
    oof_table = json.loads(predicted.path("oof_metrics").read_text())["models"]
    for surface, model in _every_raster(predicted):
        score = _scores(predicted, surface, model)
        with rasterio.open(_tif(predicted, surface, model, "class")) as src:
            rows, cols = _pixels(src, cells)
            classes = src.read(1)[rows, cols]
        np.testing.assert_array_equal(classes, _expected_classes(score).to_numpy())
        n = int(score.notna().sum())
        for c, share in enumerate(BUDGETS, start=1):
            assert abs(int(((classes >= 1) & (classes <= c)).sum()) - share * n) <= 1
            if surface == "oof":
                assert int(((classes >= 1) & (classes <= c)).sum()) == oof_table[model]["table"][c - 1]["n_flagged"]


def _vector_crs(path: Path) -> CRS:
    return CRS.from_user_input(pyogrio.read_info(path)["crs"])


def test_score_and_class_files_have_their_types_nodata_and_the_predictions_crs(predicted):
    expected = _vector_crs(predicted.path("predictions"))
    for surface, model in _every_raster(predicted):
        with rasterio.open(_tif(predicted, surface, model, "score")) as src:
            assert (src.dtypes[0], src.nodata, src.crs) == ("float32", -1.0, expected)
        with rasterio.open(_tif(predicted, surface, model, "class")) as src:
            assert (src.dtypes[0], src.nodata, src.crs) == ("uint8", 0.0, expected)


def test_rasters_are_tiled_compressed_with_overviews_and_carry_their_tags(predicted):
    run_id = json.loads(predicted.path("oof_metrics").read_text())["run_id"]
    for surface, model in _every_raster(predicted):
        for kind in ("score", "class"):
            with rasterio.open(_tif(predicted, surface, model, kind)) as src:
                assert src.profile["tiled"] and src.block_shapes == [(256, 256)]
                assert src.compression is not None and src.compression.name.lower() == "deflate"
                assert src.overviews(1), "internal overviews"
                tags = src.tags()
                description = src.descriptions[0]
            assert tags["run_id"] == run_id
            assert tags["settings_fingerprint"] == run_id.rsplit("-", 1)[0]
            assert (tags["model"], tags["surface"]) == (model, surface)
            assert ("caveat" in tags) == (surface == "final")
            if kind == "score":
                assert description == DESCRIPTION
    assert not list(predicted.path("heatmap").glob("*.tif.ovr")), "overviews are internal"


def _templates() -> dict[str, bytes]:
    root = resources.files("landrelease").joinpath("styles")
    return {kind: root.joinpath(f"{kind}.qml").read_bytes() for kind in ("class", "score")}


def test_each_style_parses_names_its_renderer_and_labels_nothing_it_must_not(predicted):
    templates = _templates()
    for surface, model in _every_raster(predicted):
        for kind in ("class", "score"):
            assert _tif(predicted, surface, model, kind).with_suffix(".qml").read_bytes() == templates[kind]

    paletted = ET.fromstring(templates["class"]).find(".//rasterrenderer")
    assert paletted is not None and paletted.get("type") == "paletted"
    entries = paletted.findall(".//paletteEntry")
    assert [e.get("value") for e in entries] == ["1", "2", "3", "4", "5"]
    assert [e.get("label") for e in entries] == LABELS
    assert entries[-1].get("alpha") == "0" and all(e.get("alpha") == "255" for e in entries[:-1])

    pseudo = ET.fromstring(templates["score"]).find(".//rasterrenderer")
    assert pseudo is not None and pseudo.get("type") == "singlebandpseudocolor"
    shader = pseudo.find(".//colorrampshader")
    assert (float(shader.get("minimumValue")), float(shader.get("maximumValue"))) == (0.0, 1.0)

    for text in templates.values():
        labels = [e.get("label", "") for e in ET.fromstring(text).iter()]
        assert not [label for label in labels if any(word in label.lower() for word in FORBIDDEN)]


def test_the_templates_are_package_data_found_through_importlib_resources():
    templates = _templates()
    assert set(templates) == {"class", "score"} and all(templates.values())
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert "styles/*.qml" in pyproject["tool"]["setuptools"]["package-data"]["landrelease"]


# --------------------------------------------------------------------------- grid_axes bounds and cap (0.1, L-06)

CAP = 100_000_000
NAN = float("nan")


@pytest.mark.parametrize(
    ("bounds", "step"),
    [
        ((NAN, 0.0, 1000.0, 1000.0), 250.0),
        ((0.0, 0.0, float("inf"), 1000.0), 250.0),
        ((1000.0, 0.0, 0.0, 1000.0), 250.0),
        ((0.0, 1000.0, 1000.0, 0.0), 250.0),
        ((0.0, 0.0, 0.0, 1000.0), 250.0),
        ((0.0, 0.0, 1000.0, 1000.0), 0.0),
        ((0.0, 0.0, 1000.0, 1000.0), -250.0),
        ((0.0, 0.0, 1000.0, 1000.0), NAN),
    ],
    ids=["nan-bound", "inf-bound", "reversed-x", "reversed-y", "zero-width", "step-0", "step-negative", "step-nan"],
)
def test_grid_axes_refuses_bad_bounds_or_step_naming_both(bounds, step):
    with pytest.raises(ValueError, match=r"bounds .* step"):
        heatmap.grid_axes(bounds, step, max_cells=CAP)


def test_grid_axes_refuses_a_grid_above_the_cap_before_allocating_naming_count_and_setting(monkeypatch):
    def no_allocation(*args, **kwargs):
        raise AssertionError("np.arange must not run above the cap")

    monkeypatch.setattr(heatmap.np, "arange", no_allocation)
    with pytest.raises(ValueError, match=r"16 cells, above predict\.max_grid_cells = 15.*at least 16"):
        heatmap.grid_axes((0.0, 0.0, 1000.0, 1000.0), 250.0, max_cells=15)
    with pytest.raises(ValueError, match=r"have 10,000,000,000,000,000,000,000 cells.*predict\.max_grid_cells"):
        heatmap.grid_axes((0.0, 0.0, 1e11, 1e11), 1.0, max_cells=CAP)


ORDINARY = [
    ((0.0, 0.0, 1000.0, 1000.0), 250.0),
    ((0.0, 0.0, 1001.3, 507.0), 250.0),
    ((400000.0, 3700000.0, 420000.0, 3720000.0), 2000.0),
    ((412345.678, 3701234.5, 419876.54, 3719999.99), 333.3),
    ((-73.21, -10.5, 1.0e-3, 4.75), 0.37),
    ((0.0, 0.0, 100.0, 100.0), 250.0),
]


@pytest.mark.parametrize(("bounds", "step"), ORDINARY)
def test_grid_axes_on_ordinary_bounds_is_exactly_the_previous_arange_and_its_count_matches(bounds, step):
    minx, miny, maxx, maxy = bounds
    xs, ys = heatmap.grid_axes(bounds, step, max_cells=CAP)
    np.testing.assert_array_equal(xs, np.arange(minx + step / 2, maxx, step))
    np.testing.assert_array_equal(ys, np.arange(miny + step / 2, maxy, step))
    assert heatmap.grid_cell_count(bounds, step, max_cells=CAP) == len(xs) * len(ys)


def test_the_cell_count_matches_arange_on_many_random_boxes():
    rng = np.random.default_rng(11)
    for _ in range(2000):
        minx, miny = rng.uniform(-1e6, 1e6, 2)
        maxx, maxy = minx + rng.uniform(1e-3, 5e4), miny + rng.uniform(1e-3, 5e4)
        step = float(rng.choice([10.0, 25.0, 100.0, 250.0, 333.3, 2000.0]))
        xs, ys = heatmap.grid_axes((minx, miny, maxx, maxy), step, max_cells=CAP)
        assert heatmap.grid_cell_count((minx, miny, maxx, maxy), step, max_cells=CAP) == len(xs) * len(ys)


def test_a_grid_exactly_at_the_cap_is_accepted():
    xs, ys = heatmap.grid_axes((0.0, 0.0, 1000.0, 1000.0), 250.0, max_cells=16)
    assert len(xs) * len(ys) == 16

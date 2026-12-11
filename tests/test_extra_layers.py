# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Layers added to a run by config alone (owner, 2026-12-10, the stage of new layers for run KN). Synthetic data only.

Pinned here: a point, line or polygon file named under ``paths.rasters`` and ``features.layers`` gives one distance
column, ``dist_<name>``, and nothing else; a polygon's distance is zero inside it; the files may be in EPSG:4326 and
the distance is measured in the run's metric CRS; a config that extends a run and only adds layers keeps the run's
every other setting, its samples and its folds, and gets a cell-feature cache of its own.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import yaml
from conftest import _small_config_dict

from landrelease import cell_features as CF
from landrelease import features as F
from landrelease import sampling, synthetic
from landrelease.config import load_config
from landrelease.folds import split_indices
from landrelease.pipeline import Pipeline

METRIC = "EPSG:32638"
#: A point of the metric CRS near the middle of its zone, and the same place in degrees.
ORIGIN = (500_000.0, 3_700_000.0)


def _write(root, name: str, geoms: list, crs: str = "EPSG:4326") -> str:
    """``geoms`` (metric) written as a GeoPackage in ``crs``, as the owner's files are; returns its relative path."""
    rel = f"data/raw/extra/{name}.gpkg"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({"n": np.arange(len(geoms))}, geometry=geoms, crs=METRIC).to_crs(crs).to_file(path)
    return rel


def _layers_config(root, layers: dict[str, str]) -> object:
    """A config holding only the added layers, as the stage's configs add them: path under ``paths.rasters``."""
    d = {
        "project": {"name": "t", "seed": 7, "crs_metric": METRIC},
        "paths": {"rasters": dict(layers)},
        "features": {
            "compute_slope": False,
            "layers": {name: {"base": False, "optional": False} for name in layers},
            "rasters": {},
        },
    }
    path = root / "configs" / "layers.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    return load_config(path)


def _points(*xy: tuple[float, float]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[shapely.Point(ORIGIN[0] + x, ORIGIN[1] + y) for x, y in xy], crs=METRIC)


def test_a_polygon_line_or_point_file_gives_one_distance_column_and_a_polygon_is_zero_inside(tmp_path):
    x0, y0 = ORIGIN
    polygon = shapely.box(x0 - 1000, y0 - 1000, x0 + 1000, y0 + 1000)
    line = shapely.LineString([(x0 - 5000, y0 + 3000), (x0 + 5000, y0 + 3000)])
    point = shapely.Point(x0 + 4000, y0)
    cfg = _layers_config(
        tmp_path,
        {
            "area_layer": _write(tmp_path, "area_layer", [polygon]),
            "line_layer": _write(tmp_path, "line_layer", [line]),
            "point_layer": _write(tmp_path, "point_layer", [point]),
        },
    )
    assert F.all_feature_columns(cfg) == ["dist_area_layer", "dist_line_layer", "dist_point_layer"]
    # inside the polygon, 500 m outside its east edge, and 2,000 m below the line
    feats = F.FeatureBuilder(cfg, crs=METRIC).transform(_points((0, 0), (900, -900), (1500, 0), (0, 1000)))
    assert feats["dist_area_layer"].tolist()[:2] == [0.0, 0.0]  # inside: zero, wherever inside
    assert feats["dist_area_layer"].iloc[2] == pytest.approx(500.0, abs=2.0)  # read from degrees: a metre or so
    assert feats["dist_line_layer"].iloc[3] == pytest.approx(2000.0, abs=2.0)
    assert feats["dist_point_layer"].iloc[0] == pytest.approx(4000.0, abs=2.0)


def test_there_is_no_limit_to_the_number_of_layers(tmp_path):
    rel = _write(tmp_path, "one", [shapely.Point(*ORIGIN)])
    names = [f"layer_{i:02d}" for i in range(60)]
    cfg = _layers_config(tmp_path, dict.fromkeys(names, rel))
    assert F.all_feature_columns(cfg) == [f"dist_{n}" for n in names]
    feats = F.FeatureBuilder(cfg, crs=METRIC).transform(_points((300, 400)))
    assert feats.shape == (1, 60) and np.allclose(feats.to_numpy(), 500.0, atol=2.0)


# --------------------------------------------------------------------------- a config extending a run


def _run_configs(root) -> tuple[object, object, list[str]]:
    """The run (``run.yaml``) and a config extending it that only adds three layers, with outputs of its own."""
    base = _small_config_dict()
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "run.yaml").write_text(yaml.safe_dump(base))
    added = ["extra_a", "extra_b", "area_layer"]
    child = {
        "extends": "run.yaml",
        "paths": {
            "samples": "data/processed/samples_more.parquet",
            "features": "data/processed/features_more.parquet",
            "models": "data/outputs/models_more",
            "metrics": "data/outputs/metrics_more.json",
            "rasters": dict.fromkeys(added, "data/raw/roads.gpkg"),  # any vector file: sampling never reads it
        },
        "features": {"layers": {name: {"base": False, "optional": False} for name in added}},
    }
    (root / "configs" / "run_more.yaml").write_text(yaml.safe_dump(child, sort_keys=False))
    return load_config(root / "configs" / "run.yaml"), load_config(root / "configs" / "run_more.yaml"), added


def test_a_config_that_only_adds_layers_keeps_every_other_setting_of_the_run(tmp_path):
    run, more, added = _run_configs(tmp_path)
    assert [layer.name for layer in more.features.layers] == [layer.name for layer in run.features.layers] + added
    assert more.features.layers[: len(run.features.layers)] == run.features.layers  # the run's layers as they were
    for section in ("project", "sampling", "models", "graph", "evaluation", "predict"):
        assert getattr(more, section) == getattr(run, section), section
    new = [f"dist_{n}" for n in added]
    numeric = F.feature_spec(more).numeric  # after the run's layers' columns, before the rasters'
    assert [c for c in numeric if c not in new] == F.feature_spec(run).numeric
    assert [c for c in numeric if c in new] == new
    assert F.feature_spec(more).categorical == F.feature_spec(run).categorical
    assert more.path("cell_features") == run.path("cell_features")  # shared folder, keyed inside


def test_the_cell_feature_cache_is_keyed_by_the_feature_set_so_more_layers_cannot_read_the_run_s(tmp_path):
    run, more, _ = _run_configs(tmp_path)
    synthetic.generate(run)
    assert CF.cache_key(more)["features"] != CF.cache_key(run)["features"]
    assert set(CF.cache_key(more)["inputs"]) - set(CF.cache_key(run)["inputs"]) == {
        "extra_b",
        "area_layer",
        "extra_a",
    }
    assert CF.cache_dir(more) != CF.cache_dir(run)
    # the run's cache present, the extended config's absent: it is told to build one, never handed the run's
    CF.cache_dir(run).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no cell-feature cache"):
        CF.require(more)


def test_a_config_that_only_adds_layers_draws_the_run_s_samples_and_folds(tmp_path):
    run, more, _ = _run_configs(tmp_path)
    synthetic.generate(run)
    drawn = [Pipeline(cfg).run_sampling() for cfg in (run, more)]
    columns = ["sample_id", "x", "y", sampling.LABEL_COL, sampling.SOURCE_COL, sampling.GROUP_COL, sampling.FOLD_COL]
    pd.testing.assert_frame_equal(pd.DataFrame(drawn[0][columns]), pd.DataFrame(drawn[1][columns]))
    assert run.path("samples") != more.path("samples")  # each wrote its own file
    # the training rows and each seed's folds as a repeat makes them: the same rows, the same folds
    rows = []
    for cfg in (run, more):
        pipe = Pipeline(cfg)
        features = pipe.run_features()
        clean = pipe._usable_rows(features, F.feature_spec(cfg))
        rows.append((clean, pipe._block_groups(clean)))
    assert rows[0][0]["sample_id"].tolist() == rows[1][0]["sample_id"].tolist()
    for seed in (42, 1, 2):
        folds = [
            list(split_indices(groups, clean[sampling.LABEL_COL].to_numpy(), run.evaluation.n_splits, seed))
            for clean, groups in rows
        ]
        assert all(np.array_equal(a[1], b[1]) for a, b in zip(*folds, strict=True))

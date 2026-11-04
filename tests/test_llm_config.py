# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The LLM-feature method configs, and what they must leave as it was.

The context layer from the record extraction reaches the model as one more vector layer under
``features.layers``: the distance to the nearest town with a reported mine-action-relevant incident,
and that town's class. Its file is handed over by landrelease-llm as a GeoJSON point layer and named
under ``paths.rasters``, which ``Config.path`` falls back to. The points are town centroids, never
incident locations. A control config does the same with every reported incident's town.

No source changes: these tests pin that the existing configs keep their fingerprints and bytes, that
an arm reads the same samples and builds the same 29 columns as the RS run it is compared with, and
that ``check`` and the input record treat the layer like any other.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
import yaml

from landrelease import io
from landrelease.check import ERROR, WARN, check_config
from landrelease.config import INPUT_KEYS, Config, load_config
from landrelease.features import feature_spec
from landrelease.paths import shown
from landrelease.pipeline import Pipeline, _development_fingerprint

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

#: Measured before any change of this phase (specs, V0.2).
FINGERPRINTS = {
    "default.yaml": "80ab9b2da6cf5528",
    "ml_phase.yaml": "1eb09313c00c8f5b",
    "ml_phase_rs_lulc.yaml": "edd92ed22672bee5",
    "ml_phase_rs.yaml": "2f771dcbc41b3787",
}
SHA256 = {
    "default.yaml": "65e90c53c2597b9f2a02a14ee9bc4d3926f0a41df66125a2ed341a9e60a0886c",
    "ml_phase.yaml": "1ec246c346cdd0a8be94b8d2e302df7afc58f6a4643fc4230f030086a1c5ca9e",
    "ml_phase_rs_lulc.yaml": "260d2dd2e3d3dc63df90c1690eeadf5aab3eb5432bee7f97e6ef999f2528ff0e",
    "ml_phase_rs.yaml": "44013b7ad87bdc424e349da8cbfd4853d31ac9d208086ad878111219af989a41",
}

#: Each arm's method config and the one layer it adds.
ARMS = {"ml_phase_rs_llm.yaml": "aoav_mine", "ml_phase_rs_aoav_any.yaml": "aoav_any"}
LULC = [
    f"lulc2018_{slug}"
    for slug in ("water", "trees", "flooded_vegetation", "crops", "built_area", "bare_ground", "snow_ice", "rangeland")
]
RS_RASTERS = LULC + ["ndvi2020_p10", "ndvi2020_p50", "ndvi2020_p90"]
CLASSES = ["landmine", "erw", "victim_operated_ied", "victim_activated", "legacy_ordnance"]


def _flatten(tree: dict, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def _with_shipped(cfg: Config, arm: str, **paths: str) -> Config:
    """``cfg`` with the RS rasters and any added layer of a shipped method config, and ``paths`` overridden."""
    shipped = load_config(CONFIGS / arm, root=cfg.root).raw
    known = set(cfg.raw["features"]["layers"])
    layers = {name: spec for name, spec in shipped["features"]["layers"].items() if name not in known}
    rasters = {n: s for n, s in shipped["features"]["rasters"].items() if n not in ("elevation", "population")}
    data = dict(cfg.raw)
    data["features"] = {
        **data["features"],
        "layers": {**data["features"]["layers"], **layers},
        "rasters": {**data["features"]["rasters"], **rasters},
    }
    data["paths"] = {**data["paths"], "rasters": dict(shipped["paths"]["rasters"]), **paths}
    return Config.from_dict(data, root=cfg.root)


def _write_rs_rasters(cfg: Config) -> None:
    """A distinct synthetic field per RS raster on the prediction lattice, as the fetch writes them."""
    lattice = Pipeline(cfg).prediction_lattice()
    rng = np.random.default_rng(11)
    for name in RS_RASTERS:
        path = cfg.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = rng.random((len(lattice.ys), len(lattice.xs))).astype("float32")
        height, width = data.shape
        profile = {"driver": "GTiff", "dtype": "float32", "count": 1, "nodata": -9999.0, "crs": lattice.crs}
        with rasterio.open(path, "w", height=height, width=width, transform=lattice.transform, **profile) as dst:
            dst.write(data, 1)


def _write_incident_layer(cfg: Config, name: str, *, with_class: bool = True) -> gpd.GeoDataFrame:
    """Invented town points in the handover's file schema: GeoJSON, CRS84, ``mine_class`` and counts."""
    xmin, ymin, xmax, ymax = cfg.raw["synthetic"]["bounds"]
    rng = np.random.default_rng(23)
    xs, ys = rng.uniform(xmin, xmax, 7), rng.uniform(ymin, ymax, 7)
    points = gpd.GeoDataFrame(
        {
            "mine_class": [CLASSES[i % len(CLASSES)] for i in range(7)],
            "n_incidents": list(range(1, 8)),
            "first_date": ["2015-01-01"] * 7,
            "last_date": ["2020-01-01"] * 7,
        },
        geometry=gpd.points_from_xy(xs, ys),
        crs=cfg.raw["synthetic"]["crs"],
    ).to_crs("OGC:CRS84")
    if not with_class:
        points = points.drop(columns="mine_class")
    path = cfg.path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    points.to_file(path, driver="GeoJSON")
    return points


# --------------------------------------------------------------- 1, 2: what must not change


@pytest.mark.parametrize("name", sorted(FINGERPRINTS))
def test_existing_configs_keep_their_fingerprint(tmp_path, name):
    assert _development_fingerprint(load_config(CONFIGS / name, root=tmp_path)) == FINGERPRINTS[name]


@pytest.mark.parametrize("name", sorted(SHA256))
def test_existing_method_configs_are_byte_identical(name):
    assert hashlib.sha256((CONFIGS / name).read_bytes()).hexdigest() == SHA256[name]


# --------------------------------------------------------------- 3: the new configs add only their layer


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_llm_config_adds_only_its_layer_to_the_expanded_set(tmp_path, arm):
    rs = load_config(CONFIGS / "ml_phase_rs.yaml", root=tmp_path)
    llm = load_config(CONFIGS / arm, root=tmp_path)
    layer = ARMS[arm]
    expanded, extended = feature_spec(rs, "expanded"), feature_spec(llm, "expanded")
    assert len(expanded.columns) == 29
    assert [c for c in extended.columns if c in expanded.columns] == expanded.columns
    assert [c for c in extended.numeric if c not in expanded.numeric] == [f"dist_{layer}"]
    assert [c for c in extended.categorical if c not in expanded.categorical] == [f"cat_{layer}"]
    assert feature_spec(llm, "base").columns == feature_spec(rs, "base").columns
    assert len(feature_spec(llm, "base").columns) == 7
    added = next(lc for lc in llm.features.layers if lc.name == layer)
    assert (added.path_key, added.type_field, added.base, added.optional) == (layer, "mine_class", False, False)
    assert llm.paths.get(layer) == Path(f"data/raw/llm/{layer}.geojson")


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_llm_config_equals_ml_phase_rs_except_its_layer(tmp_path, arm):
    rs = load_config(CONFIGS / "ml_phase_rs.yaml", root=tmp_path)
    llm = load_config(CONFIGS / arm, root=tmp_path)
    layer = ARMS[arm]
    flat_rs, flat_llm = _flatten(rs.raw), _flatten(llm.raw)
    differing = {key for key in set(flat_rs) | set(flat_llm) if flat_rs.get(key) != flat_llm.get(key)}
    assert differing == {f"features.layers.{layer}.{f}" for f in ("type_field", "base", "optional")} | {
        f"paths.rasters.{layer}"
    }
    stripped = dataclasses.replace(
        llm,
        features=dataclasses.replace(llm.features, layers=rs.features.layers),
        paths=dataclasses.replace(llm.paths, rasters=rs.paths.rasters),
        raw=rs.raw,
    )
    assert stripped == rs


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_llm_configs_extend_the_rs_config_and_name_the_feature_town_level(arm):
    text = (CONFIGS / arm).read_text()
    assert yaml.safe_load(text)["extends"] == "ml_phase_rs.yaml"
    assert "nearest town with a reported" in text


# --------------------------------------------------------------- 4: samples untouched, columns identical


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_llm_features_leave_samples_and_the_rs_columns_unchanged(scene, arm):
    layer = ARMS[arm]
    rs = _with_shipped(scene, "ml_phase_rs.yaml", features="data/processed/features_rs.parquet")
    _write_rs_rasters(rs)
    pipe = Pipeline(rs)
    pipe.run_sampling()
    rs_table = pipe.run_features()
    samples = rs.path("samples").read_bytes()

    llm = _with_shipped(scene, arm, features="data/processed/features_llm.parquet")
    points = _write_incident_layer(llm, layer)
    extended = Pipeline(llm).run_features()

    assert rs.path("samples").read_bytes() == samples
    assert len(extended) == len(rs_table)
    pd.testing.assert_frame_equal(extended[list(rs_table.columns)], rs_table, check_exact=True)

    sample_points = gpd.points_from_xy(extended["x"], extended["y"])
    towns = io.read_vec(llm.path(layer), crs=llm.raw["synthetic"]["crs"])
    distances = shapely.distance(np.asarray(sample_points)[:, None], towns.geometry.to_numpy()[None, :])
    np.testing.assert_allclose(extended[f"dist_{layer}"], distances.min(axis=1), rtol=0, atol=1e-6)
    nearest = distances.argmin(axis=1)
    assert extended[f"cat_{layer}"].tolist() == points["mine_class"].to_numpy()[nearest].tolist()


# --------------------------------------------------------------- 5: check


def test_check_reports_a_missing_llm_layer_as_a_missing_layer(scene):
    llm = _with_shipped(scene, "ml_phase_rs_llm.yaml")
    _write_rs_rasters(llm)
    errors = [f for f in check_config(llm).of(ERROR) if f.scope == "aoav_mine"]
    assert len(errors) == 1
    assert errors[0].message.startswith(f"layer not found: {llm.path('aoav_mine')}")
    assert "feature 'aoav_mine'" in errors[0].message


def test_check_reports_an_llm_layer_without_its_class_field(scene):
    llm = _with_shipped(scene, "ml_phase_rs_llm.yaml")
    _write_rs_rasters(llm)
    _write_incident_layer(llm, "aoav_mine", with_class=False)
    report = check_config(llm)
    assert not [f for f in report.of(ERROR) if f.scope == "aoav_mine"]
    warnings = [f.message for f in report.of(WARN) if f.scope == "aoav_mine"]
    assert "declared type_field 'mine_class' is absent; the category becomes 'unknown'" in warnings


# --------------------------------------------------------------- 6: the input record


def test_input_record_names_the_llm_layer_only_in_its_arm(scene):
    llm = _with_shipped(scene, "ml_phase_rs_llm.yaml")
    _write_incident_layer(llm, "aoav_mine")
    resolved, _ = Pipeline(llm)._input_provenance()
    assert resolved["aoav_mine"] == shown(llm.path("aoav_mine"), llm.root)  # relative to the root (L-14)
    assert set(resolved) == set(INPUT_KEYS) | set(RS_RASTERS) | {"aoav_mine"}

    rs = _with_shipped(scene, "ml_phase_rs.yaml")
    resolved, _ = Pipeline(rs)._input_provenance()
    assert "aoav_mine" not in resolved

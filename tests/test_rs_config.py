# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The remote-sensing method configs, and what they must leave as it was.

Land-cover shares and NDVI percentiles reach the model as extra rasters declared under
``features.rasters``, their files under ``paths.rasters``. ``paths`` is not part of the settings
fingerprint, so the existing configs keep theirs; these tests pin that, and that an RS run reads the
same samples and builds the same 18 columns as the expanded run it is compared with.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml

from landrelease.check import ERROR, check_config
from landrelease.config import FEATURE_SETS, INPUT_KEYS, Config, PathsCfg, load_config
from landrelease.features import feature_spec
from landrelease.paths import shown
from landrelease.pipeline import Pipeline, _development_fingerprint

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

#: Measured before any change of this phase (specs, V0.3).
FINGERPRINTS = {"default.yaml": "80ab9b2da6cf5528", "ml_phase.yaml": "1eb09313c00c8f5b"}
SHA256 = {
    "default.yaml": "f3dc6c98ea8b1c1270958c4dd8d0cfe868d5bd434feaa4e2d051362492de2d8e",
    "ml_phase.yaml": "6cf9ac5d2fe179218d1eac9a7afca5fb38f95ab8fa79e2a01245fc4e58fe34f9",
}

LULC = [
    f"lulc2018_{slug}"
    for slug in ("water", "trees", "flooded_vegetation", "crops", "built_area", "bare_ground", "snow_ice", "rangeland")
]
NDVI = ["ndvi2020_p10", "ndvi2020_p50", "ndvi2020_p90"]
ARMS = {"ml_phase_rs_lulc.yaml": LULC, "ml_phase_rs.yaml": LULC + NDVI}


def _flatten(tree: dict, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in tree.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def _rs_config(cfg: Config, arm: str = "ml_phase_rs.yaml", **paths: str) -> Config:
    """``cfg`` with the RS rasters of a shipped method config added, and ``paths`` overridden."""
    shipped = load_config(CONFIGS / arm, root=cfg.root).raw
    data = dict(cfg.raw)
    data["features"] = {**data["features"], "rasters": {**data["features"]["rasters"], **_rs_rasters(shipped)}}
    data["paths"] = {**data["paths"], "rasters": dict(shipped["paths"]["rasters"]), **paths}
    return Config.from_dict(data, root=cfg.root)


def _rs_rasters(raw: dict) -> dict:
    return {name: spec for name, spec in raw["features"]["rasters"].items() if name not in ("elevation", "population")}


def _write_rs_rasters(cfg: Config, names: list[str]) -> None:
    """A distinct synthetic field per raster on the prediction lattice, as the fetch writes them."""
    lattice = Pipeline(cfg).prediction_lattice()
    rng = np.random.default_rng(11)
    for name in names:
        path = cfg.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = rng.random((len(lattice.ys), len(lattice.xs))).astype("float32")
        height, width = data.shape
        profile = {"driver": "GTiff", "dtype": "float32", "count": 1, "nodata": -9999.0, "crs": lattice.crs}
        with rasterio.open(path, "w", height=height, width=width, transform=lattice.transform, **profile) as dst:
            dst.write(data, 1)


# --------------------------------------------------------------- 16, 17: what must not change


@pytest.mark.parametrize("name", sorted(FINGERPRINTS))
def test_existing_configs_keep_their_fingerprint(tmp_path, name):
    assert _development_fingerprint(load_config(CONFIGS / name, root=tmp_path)) == FINGERPRINTS[name]


@pytest.mark.parametrize("name", sorted(SHA256))
def test_existing_method_configs_are_byte_identical(name):
    assert hashlib.sha256((CONFIGS / name).read_bytes()).hexdigest() == SHA256[name]


def test_feature_sets_are_unchanged():
    assert FEATURE_SETS == ("base", "expanded")


# --------------------------------------------------------------- the path map


def test_paths_get_falls_back_to_the_raster_map():
    paths = PathsCfg(rasters={"lulc2018_crops": Path("data/raw/rs/lulc2018_crops.tif")})
    assert paths.get("lulc2018_crops") == Path("data/raw/rs/lulc2018_crops.tif")
    assert paths.has("lulc2018_crops")
    assert paths.get("elevation") == Path("data/raw/elevation")


def test_the_raster_map_is_not_itself_a_path_key():
    paths = PathsCfg()
    assert not paths.has("rasters")
    with pytest.raises(KeyError):
        paths.get("rasters")


def test_a_raster_map_entry_may_not_shadow_a_declared_path():
    with pytest.raises(ValueError, match="elevation"):
        PathsCfg(rasters={"elevation": Path("data/raw/rs/elevation.tif")})


def test_a_config_parses_the_raster_map_relative_to_its_root(cfg):
    rs = _rs_config(cfg)
    assert rs.path("lulc2018_crops") == cfg.root / "data/raw/rs/lulc2018_crops.tif"
    assert rs.path("ndvi2020_p50") == cfg.root / "data/raw/rs/ndvi2020_p50.tif"


# --------------------------------------------------------------- 18: the RS method configs


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_rs_config_adds_only_its_rasters_to_the_expanded_set(tmp_path, arm):
    ml = load_config(CONFIGS / "ml_phase.yaml", root=tmp_path)
    rs = load_config(CONFIGS / arm, root=tmp_path)
    expanded, extended = feature_spec(ml, "expanded").columns, feature_spec(rs, "expanded").columns
    assert len(expanded) == 18
    assert [c for c in extended if c in expanded] == expanded
    assert [c for c in extended if c not in expanded] == ARMS[arm]
    assert feature_spec(rs, "base").columns == feature_spec(ml, "base").columns
    assert len(feature_spec(rs, "base").columns) == 7
    added = {r.name: r for r in rs.features.rasters if r.name in ARMS[arm]}
    assert all(not r.base and not r.optional and r.path_key == r.name for r in added.values())
    assert {name: rs.paths.get(name) for name in added} == {name: Path(f"data/raw/rs/{name}.tif") for name in added}


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_rs_config_equals_ml_phase_except_its_rasters(tmp_path, arm):
    ml = load_config(CONFIGS / "ml_phase.yaml", root=tmp_path)
    rs = load_config(CONFIGS / arm, root=tmp_path)
    differing = {
        key
        for key in set(_flatten(ml.raw)) | set(_flatten(rs.raw))
        if _flatten(ml.raw).get(key) != _flatten(rs.raw).get(key)
    }
    assert differing == {f"features.rasters.{n}.{f}" for n in ARMS[arm] for f in ("base", "optional")} | {
        f"paths.rasters.{n}" for n in ARMS[arm]
    }
    stripped = dataclasses.replace(
        rs,
        features=dataclasses.replace(rs.features, rasters=ml.features.rasters),
        paths=dataclasses.replace(rs.paths, rasters={}),
        raw=ml.raw,
    )
    assert stripped == ml


# --------------------------------------------------------------- 19: samples untouched, columns identical


def test_rs_features_leave_samples_and_the_existing_columns_unchanged(scene):
    pipe = Pipeline(scene)
    pipe.run_sampling()
    expanded = pipe.run_features()
    samples = scene.path("samples").read_bytes()

    rs = _rs_config(scene, features="data/processed/features_rs.parquet")
    _write_rs_rasters(rs, LULC + NDVI)
    extended = Pipeline(rs).run_features()

    assert scene.path("samples").read_bytes() == samples
    assert scene.path("features").exists() and rs.path("features").exists()
    assert len(extended) == len(expanded)
    pd.testing.assert_frame_equal(extended[list(expanded.columns)], expanded, check_exact=True)
    assert extended[LULC + NDVI].notna().all().all()


# --------------------------------------------------------------- 20: the input record


def test_input_record_is_unchanged_without_rs_rasters(scene):
    resolved, _ = Pipeline(scene)._input_provenance()
    assert set(resolved) == set(INPUT_KEYS)


def test_input_record_names_the_declared_rs_rasters(scene):
    rs = _rs_config(scene)
    _write_rs_rasters(rs, LULC)
    resolved, digests = Pipeline(rs)._input_provenance()
    assert set(resolved) == set(INPUT_KEYS) | set(LULC + NDVI)
    assert all(resolved[name] == shown(rs.path(name), rs.root) for name in LULC)  # relative to the root (L-14)
    assert all(resolved[name] is None for name in NDVI)  # declared, not there: recorded as absent
    assert set(digests) == {"hazards", "boundary"}


# --------------------------------------------------------------- 21: check


def test_check_reports_a_missing_rs_raster_as_a_missing_raster(scene):
    rs = _rs_config(scene)
    _write_rs_rasters(rs, LULC + NDVI[:2])
    errors = [f for f in check_config(rs).of(ERROR) if f.scope == NDVI[2]]
    assert len(errors) == 1
    assert errors[0].message.startswith(f"raster not found: {rs.path(NDVI[2])}")
    assert not [f for f in check_config(rs).of(ERROR) if f.scope in LULC + NDVI[:2]]


def test_rs_method_configs_are_valid_yaml_extending_the_method():
    assert yaml.safe_load((CONFIGS / "ml_phase_rs_lulc.yaml").read_text())["extends"] == "ml_phase.yaml"
    assert yaml.safe_load((CONFIGS / "ml_phase_rs.yaml").read_text())["extends"] == "ml_phase_rs_lulc.yaml"

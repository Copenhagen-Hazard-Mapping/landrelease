# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from landrelease import io

LAYERS = [
    "boundary",
    "hazards",
    "roads",
    "waterways",
    "buildings",
    "financial",
    "education",
    "airports",
    "health",
    "control_areas",
    "conflicts",
    "elevation",
    "population",
]


def test_every_layer_of_the_feature_table_exists(scene):
    for key in LAYERS:
        assert scene.path(key).exists(), f"missing layer: {key}"


def test_hazard_polygons_are_valid_and_counted(scene):
    hazards = io.read_vec(scene.path("hazards"))
    assert len(hazards) == scene.synthetic.n_hazards
    assert (hazards.geometry.area > 0).all()
    assert hazards.geometry.is_valid.all(), "invalid hazard polygons would break the union"
    assert hazards.geometry.union_all().area > 0


def test_categorical_layers_carry_their_type_field(scene):
    for key, field in [
        ("education", "amenity"),
        ("airports", "aeroway"),
        ("health", "amenity"),
        ("control_areas", "authority"),
    ]:
        layer = io.read_vec(scene.path(key))
        assert field in layer.columns, f"{key} has no {field} column"
        assert layer[field].notna().all()
        assert layer[field].nunique() > 1


def test_conflicts_carry_an_estimated_death_toll(scene):
    conflicts = io.read_vec(scene.path("conflicts"))
    assert "best" in conflicts.columns
    assert (conflicts["best"] > 0).all()


def test_scene_is_written_in_the_configured_metric_crs(scene):
    from landrelease import crs as crs_mod

    hazards = io.read_vec(scene.path("hazards"))
    assert str(hazards.crs) == scene.synthetic.crs
    # `crs_metric: auto` must resolve back to the same zone, so nothing gets reprojected
    assert crs_mod.resolve("auto", hazards) == scene.synthetic.crs


def test_rasters_are_readable_and_finite(scene):
    for key in ["elevation", "population"]:
        arr, _transform, crs = io.read_raster(scene.path(key))
        assert arr.shape == (scene.synthetic.raster_size, scene.synthetic.raster_size)
        assert np.isfinite(arr).all()
        assert crs is not None


def test_generation_is_deterministic(cfg):
    from landrelease import synthetic

    synthetic.generate(cfg)
    a, _, _ = io.read_raster(cfg.path("elevation"))
    hazards_a = io.read_vec(cfg.path("hazards")).geometry.area.to_numpy()
    synthetic.generate(cfg)
    b, _, _ = io.read_raster(cfg.path("elevation"))
    hazards_b = io.read_vec(cfg.path("hazards")).geometry.area.to_numpy()
    assert np.allclose(a, b)
    assert np.allclose(hazards_a, hazards_b)


# --------------------------------------------------------------- overwrite guard


def test_every_generated_vector_layer_declares_synthetic_provenance(scene):
    """The generator must obey the convention it enforces.

    The overwrite guard probes each vector target for a declared provenance before consulting
    the manifest, so unlabelled output left that convention inapplicable to the generator's own
    data - and `landrelease check` warned about a missing column on a scene it had just made.
    Rasters carry no attribute table and are excluded.
    """
    from landrelease import synthetic
    from landrelease.provenance import PROVENANCE_FIELD, SYNTHETIC, declares_real

    checked = 0
    for key, path in synthetic.scene_targets(scene).items():
        if path.suffix.lower() not in io.VECTOR_SUFFIXES:
            continue
        layer = io.read_vec(path)
        assert PROVENANCE_FIELD in layer.columns, f"{key} carries no {PROVENANCE_FIELD}"
        values = set(layer[PROVENANCE_FIELD])
        assert values == {SYNTHETIC}, f"{key} declares {values}, expected {{{SYNTHETIC!r}}}"
        # and the stamp must never itself trip the guard it feeds
        assert not declares_real(layer[PROVENANCE_FIELD].tolist())
        checked += 1
    assert checked == 11, f"expected 11 vector layers in the scene, stamped {checked}"


def test_scene_layers_matches_what_generate_actually_writes(scene):
    """``SCENE_LAYERS`` drives the guard, so it must not drift from the real output."""
    from landrelease import synthetic

    assert set(synthetic.SCENE_LAYERS) == set(LAYERS)
    for path in synthetic.scene_targets(scene).values():
        assert path.exists(), path


def test_regenerating_its_own_scene_is_allowed(scene):
    """``synth`` has to stay re-runnable; only foreign data is protected."""
    from landrelease import synthetic

    synthetic.generate(scene)  # must not raise


def test_a_real_hazard_layer_is_never_overwritten(scene):
    """The accident this guards: importing the real corpus, then re-running ``synth``."""
    import geopandas as gpd
    import pytest

    from landrelease import synthetic
    from landrelease.provenance import PROVENANCE_FIELD, REAL, RealDataOverwriteError

    hazards = io.read_vec(scene.path("hazards"))
    hazards[PROVENANCE_FIELD] = REAL
    io.write_vec(hazards, scene.path("hazards"))
    before = scene.path("hazards").read_bytes()

    with pytest.raises(RealDataOverwriteError, match=PROVENANCE_FIELD):
        synthetic.generate(scene)
    assert scene.path("hazards").read_bytes() == before, "guard raised but the file changed"
    assert (gpd.read_file(scene.path("hazards"))[PROVENANCE_FIELD] == REAL).all()


def test_a_declared_layer_outranks_the_manifest(scene):
    """A real layer copied onto a path a previous run claimed must still be protected."""
    import pytest

    from landrelease import synthetic
    from landrelease.provenance import PROVENANCE_FIELD, REAL, RealDataOverwriteError

    assert synthetic._manifest_path(scene).exists(), "the scene fixture should have written one"
    assert scene.path("hazards").resolve() in synthetic._previously_generated(scene)

    hazards = io.read_vec(scene.path("hazards"))
    hazards[PROVENANCE_FIELD] = REAL
    io.write_vec(hazards, scene.path("hazards"))
    with pytest.raises(RealDataOverwriteError):
        synthetic.generate(scene)


def test_foreign_layers_without_provenance_are_caught_by_the_manifest(scene):
    """Real roads or an elevation raster carry no provenance field of their own."""
    import pytest

    from landrelease import synthetic
    from landrelease.provenance import RealDataOverwriteError

    synthetic._manifest_path(scene).unlink()
    with pytest.raises(RealDataOverwriteError, match="not written by this generator"):
        synthetic.generate(scene)


def _replace_without_provenance(scene, key: str) -> None:
    """Different content at a path the manifest lists, carrying no `dataProvenance` (OSM roads, any raster)."""
    import rasterio

    path = scene.path(key)
    if key in ("elevation", "population"):
        with rasterio.open(path, "r+") as dst:
            dst.write(dst.read(1) + 1.0, 1)
        return
    from landrelease.provenance import PROVENANCE_FIELD

    layer = io.read_vec(path).drop(columns=PROVENANCE_FIELD).iloc[1:]
    io.write_vec(layer, path)


@pytest.mark.parametrize("key", ["roads", "elevation"])
def test_a_listed_layer_replaced_by_other_content_is_refused_and_left_unchanged(scene, key):
    """The manifest lists a path; only the file it recorded counts as the generator's own (L-04)."""
    from landrelease import synthetic
    from landrelease.provenance import RealDataOverwriteError

    _replace_without_provenance(scene, key)
    before = scene.path(key).read_bytes()
    with pytest.raises(RealDataOverwriteError, match="not written by this generator") as excinfo:
        synthetic.generate(scene)
    assert key in str(excinfo.value)
    assert sum("not written by this generator" in line for line in str(excinfo.value).splitlines()) == 1
    assert scene.path(key).read_bytes() == before, "guard raised but the file changed"


def test_the_manifest_records_each_layer_relative_to_itself_with_its_digest(scene):
    import hashlib
    import json

    from landrelease import synthetic

    manifest = synthetic._manifest_path(scene)
    text = manifest.read_text()
    assert str(scene.root) not in text and str(scene.root.resolve()) not in text, "no absolute path (L-14)"
    layers = json.loads(text)["layers"]
    assert set(layers) == set(synthetic.SCENE_LAYERS)
    for key, entry in layers.items():
        target = synthetic.scene_target(scene, key)
        assert set(entry) == {"path", "sha256"}
        assert (manifest.parent / entry["path"]).resolve() == target
        assert entry["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert layers["roads"]["path"] == "roads.gpkg"


def test_a_moved_workspace_still_recognises_its_own_scene(scene, tmp_path_factory):
    import shutil

    from landrelease import synthetic
    from landrelease.config import Config

    moved = tmp_path_factory.mktemp("moved") / "workspace"
    shutil.copytree(scene.root, moved)
    synthetic.generate(Config.from_dict(scene.raw, root=moved))  # must not raise


def test_a_manifest_without_digests_is_refused_naming_the_file_to_delete(scene):
    """D6: a manifest from before this change recognises no layer."""
    import json

    from landrelease import synthetic
    from landrelease.provenance import RealDataOverwriteError

    manifest = synthetic._manifest_path(scene)
    old = {"layers": {key: str(path) for key, path in synthetic.scene_targets(scene).items()}}
    manifest.write_text(json.dumps(old))
    before = scene.path("roads").read_bytes()

    with pytest.raises(RealDataOverwriteError) as excinfo:
        synthetic.generate(scene)
    message = str(excinfo.value)
    assert f"{manifest} records no digests" in message, message
    first = "first, regenerate into a new, empty directory"
    second = f"second, only if every layer listed above is confirmed synthetic, delete {manifest} together with"
    assert first in message and second in message, message
    assert message.index(first) < message.index(second), "the safe path comes first"
    assert message.count("not written by this generator") == len(synthetic.SCENE_LAYERS)
    assert scene.path("roads").read_bytes() == before


def test_the_override_is_keyword_only_and_works(scene):
    import inspect

    from landrelease import synthetic
    from landrelease.provenance import PROVENANCE_FIELD, REAL, SYNTHETIC

    parameter = inspect.signature(synthetic.generate).parameters["overwrite_real"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY

    hazards = io.read_vec(scene.path("hazards"))
    hazards[PROVENANCE_FIELD] = REAL
    io.write_vec(hazards, scene.path("hazards"))
    synthetic.generate(scene, overwrite_real=True)
    # The override rewrote the layer, so the `real` stamp is replaced by the generator's own.
    assert (io.read_vec(scene.path("hazards"))[PROVENANCE_FIELD] == SYNTHETIC).all()


def test_the_override_has_no_config_or_cli_channel():
    """Rule 3's reasoning applies here too: the decision has to be visible in code."""
    import argparse
    from pathlib import Path

    from landrelease.cli import build_parser

    # Anchored to the repo, not the working directory: pytest may be invoked from anywhere.
    repo = Path(__file__).resolve().parents[1]
    source = (repo / "src" / "landrelease" / "config.py").read_text()
    assert "overwrite_real" not in source, "no config key may carry this override"

    actions = {a.dest for a in build_parser()._subparsers._group_actions[0].choices["synth"]._actions}
    assert "overwrite_real" not in actions, "no CLI flag may carry this override"
    assert isinstance(build_parser(), argparse.ArgumentParser)


# --------------------------------------------------------------- stem-declared workspaces


def test_synth_invents_gpkg_and_tif_when_nothing_exists(stem_cfg):
    """A stem with no file behind it: the generator picks the extension, and picks these."""
    from landrelease import synthetic

    synthetic.generate(stem_cfg)
    for key in LAYERS:
        resolved = stem_cfg.path(key)
        assert resolved.exists(), f"{key} was not written"
        expected = ".tif" if key in synthetic.SCENE_RASTERS else ".gpkg"
        assert resolved.suffix == expected, f"{key} written as {resolved.suffix}"


def test_scene_rasters_are_scene_layers():
    from landrelease import synthetic

    assert synthetic.SCENE_RASTERS <= set(synthetic.SCENE_LAYERS)


def test_a_real_geojson_under_a_stem_is_never_written_beside(stem_cfg):
    """The pollution test. `synth` must refuse, and must leave no `.gpkg` behind.

    A guard that raises *after* writing has already contaminated the workspace: the directory
    would hold a real `hazards.geojson` and a fabricated `hazards.gpkg` under one stem, and
    every later resolution would be ambiguous. Asserting on the file that must not exist is
    what distinguishes "refused" from "refused too late".
    """
    import geopandas as gpd
    import pytest
    from shapely.geometry import Point

    from landrelease import synthetic
    from landrelease.provenance import PROVENANCE_FIELD, REAL, RealDataOverwriteError

    raw = stem_cfg.path("hazards").parent
    raw.mkdir(parents=True, exist_ok=True)
    real = gpd.GeoDataFrame({PROVENANCE_FIELD: [REAL]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    io.write_vec(real, raw / "hazards.geojson")

    with pytest.raises(RealDataOverwriteError):
        synthetic.generate(stem_cfg)

    assert not (raw / "hazards.gpkg").exists(), "a synthetic layer was written beside the real one"
    assert (raw / "hazards.geojson").exists(), "the real layer was destroyed"


def test_a_real_geojson_arriving_after_synth_makes_the_stem_ambiguous(stem_cfg):
    """The reverse order: the generator went first, and a real layer arrives beside its output."""
    import geopandas as gpd
    import pytest
    from shapely.geometry import Point

    from landrelease import synthetic
    from landrelease.config import AmbiguousLayerPathError
    from landrelease.provenance import PROVENANCE_FIELD, REAL, RealDataOverwriteError

    synthetic.generate(stem_cfg)
    raw = stem_cfg.path("hazards").parent
    assert (raw / "hazards.gpkg").exists()

    real = gpd.GeoDataFrame({PROVENANCE_FIELD: [REAL]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    io.write_vec(real, raw / "hazards.geojson")

    fresh = dataclasses.replace(stem_cfg)  # a new process would not carry the cache
    with pytest.raises(AmbiguousLayerPathError) as excinfo:
        fresh.path("hazards")
    assert "hazards.gpkg" in str(excinfo.value) and "hazards.geojson" in str(excinfo.value)

    with pytest.raises((AmbiguousLayerPathError, RealDataOverwriteError)):
        synthetic.generate(fresh)


def test_the_overwrite_guard_still_refuses_a_real_layer_under_a_stem(stem_cfg):
    """The guard's provenance arm must survive resolution: it now sees a `.geojson`, not a `.gpkg`."""
    import geopandas as gpd
    from shapely.geometry import Point

    from landrelease import synthetic
    from landrelease.provenance import PROVENANCE_FIELD, REAL

    raw = stem_cfg.path("roads").parent
    raw.mkdir(parents=True, exist_ok=True)
    real = gpd.GeoDataFrame({PROVENANCE_FIELD: [REAL]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    written = io.write_vec(real, raw / "roads.geojson")

    assert synthetic._declares_real_provenance(written) is True
    assert synthetic.scene_target(stem_cfg, "roads") == written.resolve()


def test_generate_then_run_all_on_one_instance_reads_what_synth_wrote(stem_cfg):
    """The README's Python API flow, on a stem-declared workspace.

    Every stem resolves to nothing when `generate_synthetic()` starts. A cache that remembered
    those misses would leave `run_all()` reading files that do not exist.
    """
    from landrelease.pipeline import Pipeline

    pipe = Pipeline(stem_cfg)
    pipe.generate_synthetic()
    result = pipe.run_all()

    assert stem_cfg.path("hazards").suffix == ".gpkg"
    assert result.predictions_path is not None and result.predictions_path.exists()
    assert result.metrics, "training produced no metrics"

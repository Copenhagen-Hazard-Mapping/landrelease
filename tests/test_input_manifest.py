# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``Config.input_keys`` and ``scripts/input_manifest.py``: one list of inputs, and a digest of each.

The end-to-end tests run on the synthetic scene. No test reads real data.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from landrelease.config import INPUT_KEYS, Config
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "input_manifest.py"


@pytest.fixture(scope="module")
def input_manifest():
    if not SCRIPT.exists():
        raise ModuleNotFoundError(f"No module named 'input_manifest': {SCRIPT} does not exist yet")
    spec = importlib.util.spec_from_file_location("input_manifest", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["input_manifest"] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def scene_config(cfg):
    """The synthetic scene on disk with its config as YAML, a provenance record beside the hazards and
    one raster declared under ``paths.rasters``: ``(config path, cfg)``."""
    raw = dict(cfg.raw)
    raw["paths"] = {**raw["paths"], "rasters": {"extra_raster": "data/raw/extra_raster.tif"}}
    config = cfg.root / "configs" / "run.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(raw))
    loaded = Config.from_dict(raw, root=cfg.root)
    Pipeline(loaded).generate_synthetic()
    (cfg.root / "data" / "raw" / "extra_raster.tif").write_bytes(b"not really a raster")
    (cfg.root / "data" / "raw" / "hazards.provenance.json").write_text('{"note": "invented"}\n')
    return config, loaded


def _manifest(cfg: Config, config: Path) -> dict:
    return json.loads((cfg.path("metrics").parent / f"input_manifest_{config.stem}.json").read_text())


def _strings(value: object) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [value] if isinstance(value, str) else []


# --------------------------------------------------------------------------- the key list


def test_input_keys_are_the_input_layers_sorted_then_the_rasters_sorted():
    cfg = Config.from_dict({"paths": {"rasters": {"zeta": "z.tif", "alpha": "a.tif"}}}, root=Path("/nowhere"))
    assert cfg.input_keys() == [*sorted(INPUT_KEYS), "alpha", "zeta"]


def test_the_run_record_lists_exactly_the_input_keys_in_their_order(scene_config):
    _, cfg = scene_config
    resolved, _ = Pipeline(cfg)._input_provenance()
    assert list(resolved) == cfg.input_keys()


# --------------------------------------------------------------------------- the manifest


def test_every_present_input_is_listed_with_its_relative_path_size_and_digest(input_manifest, scene_config):
    config, cfg = scene_config
    assert input_manifest.main(["--config", str(config)]) == 0
    record = _manifest(cfg, config)
    assert [item["key"] for item in record["inputs"]] == cfg.input_keys()
    for item in record["inputs"]:
        if item["exists"]:
            path = cfg.root / item["path"]
            assert (item["size_bytes"], item["sha256"]) == (path.stat().st_size, _sha256(path))
    extra = next(item for item in record["inputs"] if item["key"] == "extra_raster")
    assert extra["path"] == "data/raw/extra_raster.tif"
    assert extra["sha256"] == hashlib.sha256(b"not really a raster").hexdigest()


def test_a_missing_input_is_recorded_as_absent_and_the_run_still_succeeds(input_manifest, scene_config):
    config, cfg = scene_config
    cfg.path("control_areas").unlink()
    cfg.forget_resolved()
    assert input_manifest.main(["--config", str(config)]) == 0
    control = next(item for item in _manifest(cfg, config)["inputs"] if item["key"] == "control_areas")
    assert control["exists"] is False
    assert "sha256" not in control


def test_provenance_records_beside_inputs_are_digested(input_manifest, scene_config):
    config, cfg = scene_config
    assert input_manifest.main(["--config", str(config)]) == 0
    records = _manifest(cfg, config)["provenance_records"]
    sidecar = cfg.root / "data" / "raw" / "hazards.provenance.json"
    assert {"path": "data/raw/hazards.provenance.json", "sha256": _sha256(sidecar)} in records


def test_the_config_chain_and_the_lock_are_digested(input_manifest, scene_config):
    config, cfg = scene_config
    assert input_manifest.main(["--config", str(config)]) == 0
    record = _manifest(cfg, config)
    assert record["config_chain"][0]["sha256"] == _sha256(config)
    assert len(record["config_chain"]) == 1
    assert record["uv_lock_sha256"] == _sha256(REPO / "uv.lock")


def test_installed_packages_are_recorded_by_name_and_version(input_manifest, scene_config):
    config, cfg = scene_config
    assert input_manifest.main(["--config", str(config)]) == 0
    packages = {p["name"]: p["version"] for p in _manifest(cfg, config)["packages"]}
    assert packages["numpy"] == __import__("numpy").__version__
    assert packages["pandas"] == __import__("pandas").__version__
    assert list(packages) == sorted(packages)


def test_no_path_in_the_manifest_is_absolute(input_manifest, scene_config):
    config, cfg = scene_config
    assert input_manifest.main(["--config", str(config)]) == 0
    strings = _strings(_manifest(cfg, config))
    assert not [s for s in strings if s.startswith("/") or ".." in s.split("/")]
    assert not [s for s in strings if str(cfg.root.resolve()) in s or str(Path.home()) in s]


def test_an_input_outside_workspace_and_repository_is_shown_by_name_only(input_manifest, cfg, tmp_path_factory):
    elsewhere = tmp_path_factory.mktemp("elsewhere") / "far_raster.tif"
    elsewhere.write_bytes(b"far")
    raw = dict(cfg.raw)
    raw["paths"] = {**raw["paths"], "rasters": {"far_raster": str(elsewhere)}}
    config = cfg.root / "configs" / "run.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(raw))
    assert input_manifest.main(["--config", str(config)]) == 0
    loaded = Config.from_dict(raw, root=cfg.root)
    far = next(item for item in _manifest(loaded, config)["inputs"] if item["key"] == "far_raster")
    assert (far["path"], far["sha256"]) == ("<outside>/far_raster.tif", hashlib.sha256(b"far").hexdigest())


def test_the_script_revision_is_recorded_as_given_and_null_when_absent(input_manifest, scene_config):
    config, cfg = scene_config
    assert input_manifest.main(["--config", str(config), "--script-revision", "abc1234"]) == 0
    assert _manifest(cfg, config)["script_revision"] == "abc1234"
    assert input_manifest.main(["--config", str(config)]) == 0
    assert _manifest(cfg, config)["script_revision"] is None


def test_the_run_revision_is_recorded_apart_from_the_script_revision(input_manifest, scene_config):
    config, cfg = scene_config
    argv = ["--config", str(config), "--run-revision", "aaa1111", "--script-revision", "bbb2222"]
    assert input_manifest.main(argv) == 0
    record = _manifest(cfg, config)
    assert (record["run_revision"], record["script_revision"]) == ("aaa1111", "bbb2222")
    assert "revision" not in record
    assert input_manifest.main(["--config", str(config), "--script-revision", "bbb2222"]) == 0
    assert _manifest(cfg, config)["run_revision"] is None
    with pytest.raises(SystemExit):
        input_manifest.main(["--config", str(config), "--revision", "aaa1111"])


def test_an_unreadable_config_exits_1_and_writes_nothing(input_manifest, tmp_path):
    missing = tmp_path / "configs" / "run.yaml"
    assert input_manifest.main(["--config", str(missing)]) == 1
    assert not list(tmp_path.rglob("input_manifest_*"))


def test_two_runs_differ_only_in_the_time(input_manifest, scene_config):
    config, cfg = scene_config
    assert input_manifest.main(["--config", str(config)]) == 0
    first = _manifest(cfg, config)
    assert input_manifest.main(["--config", str(config)]) == 0
    second = _manifest(cfg, config)
    first.pop("created_utc"), second.pop("created_utc")
    assert first == second
    assert not list(cfg.path("metrics").parent.glob("*.partial"))


def test_the_config_chain_of_a_two_file_chain_names_both_nearest_first(input_manifest, tmp_path):
    """Pinned before `config_chain` moved onto `config.config_files` (L-05): the entries must not change."""
    from landrelease.config import load_config

    base = tmp_path / "configs" / "method.yaml"
    base.parent.mkdir()
    base.write_text("project: {seed: 3}\n")
    run = tmp_path / "workspaces" / "org" / "configs" / "run.yaml"
    run.parent.mkdir(parents=True)
    run.write_text("extends: ../../../configs/method.yaml\n")
    cfg = load_config(run)
    assert input_manifest.config_chain(cfg, run) == [
        {"path": "configs/run.yaml", "sha256": _sha256(run)},
        {"path": "<outside>/method.yaml", "sha256": _sha256(base)},
    ]

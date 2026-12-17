# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The incident layers of the test by time: the built-in names and ``time_split.incident_layers``.

forest_static leaves out the columns of the layers that record incidents. Three names are built in; a config adds
further ones under ``time_split.incident_layers``. Pinned here: an added layer's columns are left out exactly as a
built-in layer's are; left unset, the key changes nothing, the shipped configs' settings fingerprints included; a
layer of recorded incidents that is neither built in nor named counts as static.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from conftest import _small_config_dict

from landrelease import time_split as TS
from landrelease.config import Config, load_config
from landrelease.pipeline import _development_fingerprint

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

#: Every shipped method config's settings fingerprint, measured before ``time_split.incident_layers`` existed.
FINGERPRINTS = {
    "default.yaml": "80ab9b2da6cf5528",
    "ml_phase.yaml": "1eb09313c00c8f5b",
    "ml_phase_rs.yaml": "2f771dcbc41b3787",
    "ml_phase_rs_aoav_any.yaml": "04a7ff5c34b79dc8",
    "ml_phase_rs_llm.yaml": "75b4ed9fb2158d28",
    "ml_phase_rs_lulc.yaml": "edd92ed22672bee5",
}
SHA256 = {
    "ml_phase_rs_llm.yaml": "48198dd8f0093c34e6d30f19beee8a8b5aeedce0db551b5f5d90571a7cf6438a",
    "ml_phase_rs_aoav_any.yaml": "eaf9ae315151c55016ea440f2d9a14063af2ed57f76ddc90b20c9c013eb2a35c",
}
#: The built-in incident layer of the small config and its columns.
BUILT_IN = ["dist_conflicts", "conflict_deaths"]


def _config(tmp_path: Path, block: dict | None = None, rename: str | None = None) -> Config:
    """The small config; ``rename`` gives its conflicts layer another name, ``block`` is its ``time_split``."""
    d = _small_config_dict()
    if rename:
        layers = d["features"]["layers"]
        layers[rename] = {"path_key": "conflicts", **layers.pop("conflicts")}
    if block is not None:
        d["time_split"] = block
    return Config.from_dict(d, root=tmp_path)


# --------------------------------------------------------------------------- unset: nothing changes


def test_every_shipped_config_is_pinned():
    assert sorted(p.name for p in CONFIGS.glob("*.yaml")) == sorted(FINGERPRINTS)


@pytest.mark.parametrize("name", sorted(FINGERPRINTS))
def test_shipped_configs_keep_their_fingerprint(tmp_path, name):
    assert _development_fingerprint(load_config(CONFIGS / name, root=tmp_path)) == FINGERPRINTS[name]


@pytest.mark.parametrize("name", sorted(SHA256))
def test_llm_method_configs_are_byte_identical(name):
    assert hashlib.sha256((CONFIGS / name).read_bytes()).hexdigest() == SHA256[name]


def test_the_key_never_enters_the_fingerprint(tmp_path):
    plain = _development_fingerprint(_config(tmp_path))
    assert _development_fingerprint(_config(tmp_path, {"incident_layers": ["roads"]})) == plain
    assert _development_fingerprint(_config(tmp_path, {"cut_year": 2014, "incident_layers": ["roads"]})) == plain


def test_unset_the_built_in_layers_are_left_out_as_before(tmp_path):
    cfg = _config(tmp_path)
    assert TS.incident_layers(cfg) == frozenset(TS.INCIDENT_LAYERS) == {"conflicts", "aoav_mine", "aoav_any"}
    kept, dropped = TS.static_columns(cfg)
    assert dropped == BUILT_IN
    assert not set(kept) & set(BUILT_IN)


# --------------------------------------------------------------------------- a named layer


def test_a_named_layer_is_left_out_exactly_as_a_built_in_one(tmp_path):
    kept_built_in, dropped_built_in = TS.static_columns(_config(tmp_path))
    kept, dropped = TS.static_columns(_config(tmp_path, {"incident_layers": ["events_x"]}, rename="events_x"))
    assert dropped == ["dist_events_x", "conflict_deaths"]
    assert [c.replace("dist_events_x", "dist_conflicts") for c in dropped] == dropped_built_in
    assert kept == kept_built_in


def test_a_layer_of_incidents_neither_built_in_nor_named_counts_as_static(tmp_path):
    kept, dropped = TS.static_columns(_config(tmp_path, rename="events_x"))
    assert dropped == []
    assert {"dist_events_x", "conflict_deaths"} <= set(kept)


def test_a_named_layer_with_a_type_field_loses_its_distance_and_its_type(tmp_path):
    _, dropped = TS.static_columns(_config(tmp_path, {"incident_layers": ["health"]}))
    assert set(dropped) == {*BUILT_IN, "dist_health", "cat_health"}
    assert len(dropped) == 4


def test_the_key_and_a_cut_year_go_together(tmp_path):
    cfg = _config(tmp_path, {"cut_year": 2014, "incident_layers": ["roads"]})
    assert TS.configured_cut_year(cfg) == 2014
    assert "roads" in TS.incident_layers(cfg)
    assert TS.configured_cut_year(_config(tmp_path, {"incident_layers": ["roads"]})) is None


@pytest.mark.parametrize(
    ("block", "match"),
    [
        ({"incident_layers": "roads"}, "list of layer names"),
        ({"incident_layers": ["roads", ""]}, "list of layer names"),
        ({"incident_layers": [3]}, "list of layer names"),
        ({"incident_layers": ["roadz"]}, "names no layer of this config: roadz"),
        ({"incident_layers": ["roads"], "other": 1}, "time_split"),
        ({}, "time_split"),
    ],
)
def test_a_malformed_key_is_refused(tmp_path, block, match):
    with pytest.raises(ValueError, match=match):
        TS.incident_layers(_config(tmp_path, block))

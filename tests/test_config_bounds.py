# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What ``load_config`` refuses before any stage runs: YAML aliases (L-07), numeric settings outside their bounds
(L-06, D1) and a ``path_key`` naming no path (L-02 hardening).

Kept apart from ``test_config.py``, which is near the test-module length limit. Every case writes a config file and
loads it, because the refusal belongs to loading, not to a stage.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from landrelease.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "configs" / "run.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip())
    return path


def _block(tmp_path: Path, section: str, values: dict) -> Path:
    return _config(tmp_path, yaml.safe_dump({section: values}))


# --------------------------------------------------------------------------- 4a. YAML aliases (L-07)

#: Each level doubles the one below; ``dataclasses.asdict`` and ``json.dumps`` expand every alias.
_ALIAS_CHAIN = """
models:
  enabled: [random_forest]
  random_forest:
    a: &a [1, 1]
    b: &b [*a, *a]
    c: &c [*b, *b]
    d: [*c, *c]
"""


def test_a_nested_alias_chain_is_refused_by_load_config(tmp_path):
    with pytest.raises(yaml.YAMLError, match="YAML aliases are not allowed"):
        load_config(_config(tmp_path, _ALIAS_CHAIN))


def test_the_same_config_without_aliases_loads(tmp_path):
    written_out = """
    models:
      enabled: [random_forest]
      random_forest:
        a: [1, 1]
        b: [[1, 1], [1, 1]]
        c: [[[1, 1], [1, 1]], [[1, 1], [1, 1]]]
    """
    cfg = load_config(_config(tmp_path, written_out))
    assert cfg.models.params["random_forest"]["b"] == [[1, 1], [1, 1]]


def test_a_merge_key_is_refused_and_a_lone_anchor_loads(tmp_path):
    merge = """
    models:
      enabled: [random_forest]
      base: &b {n_estimators: 10}
      random_forest:
        <<: *b
    """
    with pytest.raises(yaml.YAMLError, match="YAML aliases are not allowed"):
        load_config(_config(tmp_path, merge))
    assert load_config(_config(tmp_path, "graph: &g {k: 7}\n")).graph.k == 7


# --------------------------------------------------------------------------- 4b. numeric bounds (L-06, D1)

NAN, INF = float("nan"), float("inf")

#: ``(section, key, value)`` that must be refused, the message naming ``section.key``.
OUT_OF_RANGE = [
    ("sampling", "ring_spacing_m", 4.9),
    ("sampling", "ring_spacing_m", NAN),
    ("sampling", "ring_spacing_m", INF),
    ("sampling", "hard_buffers_m", [50, NAN]),
    ("sampling", "hard_buffers_m", [50, INF]),
    ("sampling", "hard_buffers_m", [0]),
    ("predict", "grid_resolution_m", 9.9),
    ("predict", "grid_resolution_m", 0),
    ("predict", "grid_resolution_m", NAN),
    ("predict", "grid_resolution_m", INF),
    ("predict", "chunk_size", 0),
    ("predict", "chunk_size", 2.5),
    ("predict", "chunk_size", True),
    ("synthetic", "raster_size", 9),
    ("synthetic", "raster_size", 2001),
    ("synthetic", "raster_size", 100.0),
    ("synthetic", "n_hazards", 0),
    ("synthetic", "n_hazards", 10_001),
    ("synthetic", "n_roads", -1),
    ("synthetic", "n_waterways", 10_001),
    ("synthetic", "n_buildings", NAN),
    ("synthetic", "n_pois", -1),
    ("synthetic", "n_conflicts", 10_001),
    ("synthetic", "n_control_areas", -1),
    ("synthetic", "bounds", [0, 0, 0, 1]),
    ("synthetic", "bounds", [0, 1, 1, 0]),
    ("synthetic", "bounds", [0, 0, NAN, 1]),
    ("synthetic", "bounds", [0, 0, INF, 1]),
    ("synthetic", "bounds", [0, 0, 1]),
    ("graph", "k", 0),
    ("graph", "k", 51),
    ("graph", "k", NAN),
    ("graph", "weight_scale_m", 0),
    ("graph", "weight_scale_m", NAN),
    ("graph", "weight_scale_m", INF),
]


@pytest.mark.parametrize(("section", "key", "value"), OUT_OF_RANGE, ids=lambda v: repr(v))
def test_an_out_of_range_value_is_refused_by_load_config_naming_the_key(tmp_path, section, key, value):
    with pytest.raises(ValueError, match=rf"{section}\.{key}"):
        load_config(_block(tmp_path, section, {key: value}))


def test_nan_written_as_yaml_is_refused(tmp_path):
    """YAML's own spelling: ``.nan`` loads as a float, and ``nan <= 0`` is false."""
    with pytest.raises(ValueError, match=r"sampling\.ring_spacing_m"):
        load_config(_config(tmp_path, "sampling: {ring_spacing_m: .nan}\n"))
    with pytest.raises(ValueError, match=r"graph\.weight_scale_m"):
        load_config(_config(tmp_path, "graph: {weight_scale_m: .inf}\n"))


def test_every_bound_itself_is_accepted_and_ints_pass_for_float_keys(tmp_path):
    text = """
    sampling: {ring_spacing_m: 5, hard_buffers_m: [1, 2.5]}
    predict: {grid_resolution_m: 10, chunk_size: 1}
    synthetic: {raster_size: 2000, n_hazards: 1, n_roads: 0, n_conflicts: 10000, bounds: [0, 0, 1, 1]}
    graph: {k: 50, weight_scale_m: 1}
    """
    cfg = load_config(_config(tmp_path, text))
    assert cfg.sampling.ring_spacing_m == 5 and isinstance(cfg.sampling.ring_spacing_m, int)  # stored as written
    assert (cfg.predict.grid_resolution_m, cfg.synthetic.raster_size, cfg.graph.k) == (10, 2000, 50)
    assert load_config(_config(tmp_path, "synthetic: {raster_size: 10, n_hazards: 10000}\n")).synthetic.n_hazards


SHIPPED = sorted((ROOT / "configs").glob("*.yaml")) + [ROOT / "workspaces" / "_template" / "configs" / "run.yaml"]


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_shipped_config_still_loads(path):
    assert load_config(path).predict.grid_resolution_m >= 10


# --------------------------------------------------------------------------- D15: the remaining numeric settings

#: ``(section, key path, value)`` refused under D15: NaN, infinity, below the bound, and a bool for an int key.
D15_REFUSED = [
    *[("sampling", "positives_per_polygon", v) for v in (NAN, INF, 0, True, 1.5)],
    *[("sampling", "negatives_per_positive", v) for v in (NAN, INF, 0, True, 1.5)],
    *[("sampling", "exclusion_buffer_m", v) for v in (NAN, INF, -1)],
    *[("evaluation", "n_splits", v) for v in (NAN, INF, 1, True)],
    *[("evaluation", "block_size_m", v) for v in (NAN, INF, 0)],
    *[("evaluation", "block_buffer_m", v) for v in (NAN, INF, -1)],
    *[("evaluation", "permutation_importance.n_repeats", v) for v in (NAN, INF, 0, True)],
]


def _nested(key: str, value: object) -> dict:
    """``{"a": {"b": value}}`` for the key path ``a.b``."""
    head, _, rest = key.partition(".")
    return {head: _nested(rest, value) if rest else value}


@pytest.mark.parametrize(("section", "key", "value"), D15_REFUSED, ids=lambda v: repr(v))
def test_d15_refuses_nan_inf_below_the_bound_and_a_bool_for_an_int(tmp_path, section, key, value):
    with pytest.raises(ValueError, match=rf"{section}\.{key}"):
        load_config(_block(tmp_path, section, _nested(key, value)))


def test_d15_accepts_each_bound_itself(tmp_path):
    text = """
    sampling: {positives_per_polygon: 1, negatives_per_positive: 1, exclusion_buffer_m: 0}
    evaluation:
      n_splits: 2
      block_size_m: 1
      block_buffer_m: 0
      permutation_importance: {n_repeats: 1}
    """
    cfg = load_config(_config(tmp_path, text))
    sampling, evaluation = cfg.sampling, cfg.evaluation
    assert (sampling.positives_per_polygon, sampling.negatives_per_positive, sampling.exclusion_buffer_m) == (1, 1, 0)
    assert (evaluation.n_splits, evaluation.block_size_m, evaluation.block_buffer_m) == (2, 1, 0)
    assert evaluation.permutation_importance.n_repeats == 1


# --------------------------------------------------------------------------- 0.1: predict.max_grid_cells (D3)


@pytest.mark.parametrize("value", [0, -1, 1.5, True], ids=repr)
def test_max_grid_cells_refuses_below_one_a_float_and_a_bool(tmp_path, value):
    with pytest.raises(ValueError, match=r"predict\.max_grid_cells"):
        load_config(_block(tmp_path, "predict", {"max_grid_cells": value}))


def test_max_grid_cells_defaults_to_one_hundred_million_and_accepts_one(tmp_path):
    assert load_config(_config(tmp_path, "project: {seed: 1}\n")).predict.max_grid_cells == 100_000_000
    assert load_config(_block(tmp_path, "predict", {"max_grid_cells": 1})).predict.max_grid_cells == 1


# --------------------------------------------------------------------------- 4d. path keys (L-02 hardening)


def test_an_unknown_path_key_is_refused_by_load_config_naming_it(tmp_path):
    text = """
    features:
      layers:
        roads: {path_key: raods}
    """
    with pytest.raises(ValueError, match=r"features\.layers\.roads.*'raods'"):
        load_config(_config(tmp_path, text))


def test_an_unknown_raster_path_key_is_refused_and_a_paths_rasters_name_is_accepted(tmp_path):
    text = """
    paths:
      rasters: {ndvi_2024: data/raw/ndvi_2024.tif}
    features:
      rasters:
        ndvi: {path_key: ndvi_2025}
    """
    with pytest.raises(ValueError, match=r"features\.rasters\.ndvi.*'ndvi_2025'"):
        load_config(_config(tmp_path, text))
    cfg = load_config(_config(tmp_path, text.replace("ndvi_2025", "ndvi_2024")))
    assert [r.path_key for r in cfg.features.rasters] == ["ndvi_2024"]

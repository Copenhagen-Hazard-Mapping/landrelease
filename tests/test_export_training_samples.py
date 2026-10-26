# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/export_training_samples.py``: the samples as QGIS points, with label and kind and no IDs.

Every test runs on the synthetic scene after ``sample``. The expected counts are read from the samples
file with pandas here, not from the code under test.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import yaml

from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "export_training_samples.py"


@pytest.fixture(scope="module")
def export_samples():
    if not SCRIPT.exists():
        raise ModuleNotFoundError(f"No module named 'export_training_samples': {SCRIPT} does not exist yet")
    spec = importlib.util.spec_from_file_location("export_training_samples", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["export_training_samples"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sampled(scene) -> Path:
    """The synthetic scene sampled, with its config written as YAML; returns the config path."""
    config = scene.root / "configs" / "run.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(dict(scene.raw)))
    Pipeline(scene).run_sampling()
    return config


def _samples(config: Path) -> pd.DataFrame:
    return pd.read_parquet(config.parents[1] / "data" / "processed" / "samples.parquet")


def test_every_sample_is_one_point_with_label_kind_and_ring_only(export_samples, sampled, tmp_path):
    out = tmp_path / "qgis" / "samples.gpkg"
    assert export_samples.main(["--config", str(sampled), "--out", str(out)]) == 0
    layer = gpd.read_file(out)
    assert list(layer.columns) == ["label", "kind", "ring_m", "geometry"]
    assert len(layer) == len(_samples(sampled))
    assert set(layer.geometry.geom_type) == {"Point"}
    assert [name for name, _ in pyogrio.list_layers(out)] == ["training_samples"]


def test_the_points_keep_the_samples_crs_and_coordinates(export_samples, sampled, tmp_path):
    out = tmp_path / "samples.gpkg"
    assert export_samples.main(["--config", str(sampled), "--out", str(out)]) == 0
    layer = gpd.read_file(out)
    samples = _samples(sampled)
    assert layer.crs.to_epsg() == 32642
    assert np.allclose(layer.geometry.x, samples["x"]) and np.allclose(layer.geometry.y, samples["y"])


def test_kinds_are_named_and_counted_as_in_the_samples(export_samples, sampled, tmp_path):
    out = tmp_path / "samples.gpkg"
    assert export_samples.main(["--config", str(sampled), "--out", str(out)]) == 0
    layer = gpd.read_file(out)
    samples = _samples(sampled)
    expected = {
        "positive": int((samples["kind"] == "positive").sum()),
        "hard negative": int((samples["kind"] == "hard").sum()),
        "random negative": int((samples["kind"] == "random").sum()),
    }
    assert layer["kind"].value_counts().to_dict() == {k: v for k, v in expected.items() if v}
    assert (layer.loc[layer["kind"] == "positive", "label"] == 1).all()
    assert (layer.loc[layer["kind"] != "positive", "label"] == 0).all()


def test_ring_m_is_the_hard_negatives_ring_and_null_elsewhere(export_samples, sampled, tmp_path):
    out = tmp_path / "samples.gpkg"
    assert export_samples.main(["--config", str(sampled), "--out", str(out)]) == 0
    layer = gpd.read_file(out)
    hard = layer["kind"] == "hard negative"
    assert set(layer.loc[hard, "ring_m"]) <= {100.0, 500.0, 2000.0}
    assert layer.loc[~hard, "ring_m"].isna().all()


def test_a_second_export_replaces_the_first(export_samples, sampled, tmp_path):
    out = tmp_path / "samples.gpkg"
    out.write_bytes(b"an older file")
    assert export_samples.main(["--config", str(sampled), "--out", str(out)]) == 0
    assert len(gpd.read_file(out)) == len(_samples(sampled))
    assert list(tmp_path.glob("*partial*")) == []


def test_an_output_inside_data_is_refused_and_nothing_written(export_samples, sampled):
    out = sampled.parents[1] / "data" / "outputs" / "samples.gpkg"
    assert export_samples.main(["--config", str(sampled), "--out", str(out)]) == 1
    assert not out.exists()


def test_an_unknown_kind_is_refused_by_name(export_samples, sampled):
    samples = gpd.GeoDataFrame({"kind": ["positive", "mystery"], "label": [1, 0], "buffer_m": [np.nan, np.nan]})
    with pytest.raises(export_samples.Refused, match="mystery"):
        export_samples.export_frame(samples)

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Out-of-fold evaluation, group 4: the audit recomputes every number from the artefacts alone.

The audit is an independent implementation: it imports none of the code whose numbers it checks,
opens no model and no input layer, and refits nothing. Every test below runs it on the synthetic
scene after a full ``train`` and ``predict``.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml

from landrelease import audit
from landrelease.cli import main
from landrelease.pipeline import Pipeline


@pytest.fixture
def predicted(scene):
    pipe = Pipeline(scene)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    pipe.run_predict()
    return scene


def _numeric_leaves(payload, prefix=""):
    """Every number in a JSON payload, as ``path`` strings the audit reports."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            yield from _numeric_leaves(value, f"{prefix}.{key}" if prefix else key)
    elif isinstance(payload, list):
        for i, value in enumerate(payload):
            yield from _numeric_leaves(value, f"{prefix}[{i}]")
    elif isinstance(payload, (int, float)) and not isinstance(payload, bool):
        yield prefix


def test_the_audit_passes_on_a_run_and_checks_every_number_in_the_file(predicted):
    result = audit.run(predicted)
    assert result.differences == []

    payload = json.loads(predicted.path("oof_metrics").read_text())
    body = {k: v for k, v in payload.items() if k not in audit.HEADER_KEYS}
    expected = set(_numeric_leaves(body))
    assert expected, "the file holds numbers to check"
    assert not expected - set(result.checked), sorted(expected - set(result.checked))[:10]


def _first_model(payload):
    return next(iter(payload["models"].values()))


@pytest.mark.parametrize(
    "where",
    [
        lambda p: (_first_model(p)["table"][0], "pod"),
        lambda p: (_first_model(p)["table"][2], "far_per_km2"),
        lambda p: (_first_model(p)["table"][1]["mixed_excluded"], "positive_area_covered_share"),
        lambda p: (_first_model(p)["threshold_free"], "roc_auc"),
        lambda p: (_first_model(p)["curve"]["points_captured"], 3),
        lambda p: (p["rule_counts"]["nearest"], "cells"),
    ],
    ids=["table-pod", "table-far_per_km2", "mixed-excluded", "threshold-free", "curve", "rule-counts"],
)
def test_one_changed_number_in_the_metrics_file_fails_naming_it(predicted, where):
    path = predicted.path("oof_metrics")
    payload = json.loads(path.read_text())
    container, key = where(payload)
    original = container[key]
    container[key] = (original or 0) + 0.25
    path.write_text(json.dumps(payload))

    result = audit.run(predicted)
    assert len(result.differences) == 1
    assert str(original) in result.differences[0] and str(container[key]) in result.differences[0]


def test_one_changed_score_in_the_surface_fails(predicted):
    path = predicted.path("oof_surface")
    surface = pd.read_parquet(path)
    flagged = surface["score"].idxmax()
    surface.loc[flagged, "score"] = 0.0  # the top cell of one model drops out of every budget
    surface.to_parquet(path, index=False)
    assert audit.run(predicted).differences


def test_one_changed_probability_in_the_samples_fails(predicted):
    path = predicted.path("oof_predictions")
    samples = pd.read_parquet(path)
    samples.loc[samples["label"] == 1, "probability"] = 0.0
    samples.to_parquet(path, index=False)
    assert audit.run(predicted).differences


def test_a_virtual_predictions_path_is_refused_before_gdal(predicted, monkeypatch):
    """`paths.predictions` comes from the config: a `/vsi` URL there must not reach `pyogrio.read_info`."""
    import dataclasses

    import pyogrio

    from landrelease.io import InputPathError

    calls = []
    monkeypatch.setattr(pyogrio, "read_info", lambda path, *a, **k: calls.append(str(path)) or {})
    virtual = Path("/vsicurl/http://127.0.0.1:9/predictions.gpkg")
    cfg = dataclasses.replace(predicted, paths=dataclasses.replace(predicted.paths, predictions=virtual))
    with pytest.raises(InputPathError, match="not accepted as inputs"):
        audit.run(cfg)
    assert calls == []


def test_a_heat_map_raster_holding_vrt_xml_is_a_difference_not_followed(predicted, tmp_path, disguised_vrt):
    """The audit opens heat-map rasters with the readers' rules (D10/D11): a `.tif` that is VRT XML is refused."""
    model = predicted.models.enabled[0]
    raster = predicted.path("heatmap") / f"final_{model}_score.tif"
    source = tmp_path / "elsewhere.tif"
    shutil.copyfile(raster, source)
    disguised_vrt(raster, source)

    differences = audit.run(predicted).differences
    assert len(differences) == 1, differences
    assert differences[0].startswith(f"heatmap/final_{model}_score.tif: unreadable as a GeoTIFF ("), differences
    assert "not recognized as being in a supported file format" in differences[0], differences


def test_the_audit_imports_none_of_the_code_it_checks():
    source = (Path(audit.__file__)).read_text()
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported |= {f"{node.module}.{alias.name}" for alias in node.names}
    forbidden = {"areal", "evaluation", "oof", "oof_metrics", "oof_io", "pipeline", "models", "heatmap"}
    hits = sorted(
        name for name in imported if any(name.split(".")[-1] == f or f"landrelease.{f}" in name for f in forbidden)
    )
    assert not hits, f"audit.py imports {hits}"
    assert not {name for name in imported if name.startswith(("sklearn", "scipy"))}


def test_the_audit_needs_no_model_and_no_input_layer(predicted):
    shutil.rmtree(predicted.path("models"))
    for raw in predicted.path("hazards").parent.iterdir():
        raw.unlink()
    assert audit.run(predicted).differences == []


def test_the_cli_exits_non_zero_on_a_difference(predicted):
    cfg_path = predicted.root / "configs" / "test.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(predicted.raw))
    assert main(["audit", "--config", str(cfg_path)]) == 0

    path = predicted.path("oof_metrics")
    payload = json.loads(path.read_text())
    payload["n_cells"] += 1
    path.write_text(json.dumps(payload))
    assert main(["audit", "--config", str(cfg_path)]) == 1


def test_the_audit_agrees_on_a_layer_declaring_label_states_released_land_included(scene):
    """The synthetic layer declares no states; this one does, so the per-state and `zero` branches run."""
    import geopandas as gpd

    path = scene.path("hazards")
    hazards = gpd.read_file(path)
    hazards["label_state"] = [("positive", "unknown", "zero")[i % 3] for i in range(len(hazards))]
    hazards.to_file(path, driver="GPKG")

    pipe = Pipeline(scene)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    pipe.run_predict()

    payload = json.loads(scene.path("oof_metrics").read_text())
    row = _first_model(payload)["table"][3]
    assert set(row["polygon_pod"]["by_label_state"]) == {"positive", "unknown"}
    assert row["zero_polygons_flagged"] is not None
    assert {"positive", "unknown", "zero", "targets"} <= set(_first_model(payload)["curve"]["hazard_area_covered"])
    assert audit.run(scene).differences == []


#: Every artefact the audit reads a run id from. Names carry none, so a stale file must be caught inside.
STAMPED = ("oof_metrics", "oof_surface", "oof_predictions", "hazard_cells", "final_surface", "predictions")


def test_the_audit_refuses_an_artefact_of_another_run_naming_the_file(predicted, tmp_path_factory, monkeypatch):
    earlier = tmp_path_factory.mktemp("earlier")
    for key in STAMPED:
        shutil.copy2(predicted.path(key), earlier / predicted.path(key).name)
    stale = json.loads(predicted.path("oof_metrics").read_text())["run_id"]

    monkeypatch.setattr("landrelease.pipeline._run_stamp", lambda: "20991231T235959Z")
    pipe = Pipeline(predicted)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    pipe.run_predict()
    assert json.loads(predicted.path("oof_metrics").read_text())["run_id"] != stale
    assert audit.run(predicted).differences == []

    current = tmp_path_factory.mktemp("current")
    for key in STAMPED:
        path = predicted.path(key)
        shutil.copy2(path, current / path.name)
        shutil.copy2(earlier / path.name, path)
        differences = audit.run(predicted).differences
        shutil.copy2(current / path.name, path)
        assert len(differences) == 1, (key, differences)
        assert f"{stale}: {path.name}" in differences[0], (key, differences)


def test_a_changed_class_pixel_or_a_raster_of_another_run_fails_naming_the_file(predicted):
    result = audit.run(predicted)
    assert result.differences == []
    assert any("_class.tif" in path for path in result.checked)

    folder = predicted.path("heatmap")
    model = predicted.models.enabled[0]
    with rasterio.open(folder / f"oof_{model}_class.tif", "r+") as dst:
        band = dst.read(1)
        row, col = np.argwhere(band == 1)[0]
        band[row, col] = 5
        dst.write(band, 1)
    with rasterio.open(folder / f"final_{model}_class.tif", "r+") as dst:
        dst.update_tags(run_id="stale")

    differences = sorted(audit.run(predicted).differences)
    assert len(differences) == 2, differences
    assert f"final_{model}_class.tif" in differences[0] and "stale" in differences[0]
    assert f"oof_{model}_class.tif" in differences[1] and "class 1" in differences[1]


def test_the_cli_prints_a_difference_with_control_characters_escaped(monkeypatch, capsys, tmp_path):
    """A difference names files and values read from the artefacts; it must not drive the terminal (L-16)."""
    from landrelease.cli import _run_audit

    esc = chr(0x1B)
    found = audit.AuditResult(differences=["heatmap" + esc + "[2J/x.tif: missing"])
    monkeypatch.setattr(audit, "run", lambda cfg: found)
    assert _run_audit(None) == 1
    out = capsys.readouterr().out
    assert esc not in out and "heatmap\\x1b[2J/x.tif: missing" in out

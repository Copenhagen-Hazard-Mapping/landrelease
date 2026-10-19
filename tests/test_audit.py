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

import pandas as pd
import pytest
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


def test_the_audit_imports_none_of_the_code_it_checks():
    source = (Path(audit.__file__)).read_text()
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported |= {f"{node.module}.{alias.name}" for alias in node.names}
    forbidden = {"areal", "evaluation", "oof", "oof_metrics", "oof_io", "pipeline", "models"}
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

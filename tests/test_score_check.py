# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The score check of ``scripts/compare_metrics.py --config-a --config-b`` (owner, 2026-11-24).

Two runs' per-row scores - ``oof_predictions``, ``final_surface``, ``oof_surface`` - are compared one model at a time,
rows matched by their key: the random forest within 1e-12, every other model bit-identical. Where a JSON artefact's
score files all hold, the forest-derived differences in it are listed and counted whatever their size; where one is
missing, the output says so and that artefact falls back to the bounds. A failed score check fails the comparison.
Nothing printed names a key or a coordinate.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import _small_config_dict

from landrelease import score_check as SC
from landrelease.config import load_config

REPO = Path(__file__).resolve().parents[1]
CELLS = np.arange(987_654_300, 987_654_350)  # keys that must never be printed
SAMPLES = np.arange(555_000, 555_030)
MODELS = ("random_forest", "lightgbm")


@pytest.fixture(scope="module")
def compare():
    spec = importlib.util.spec_from_file_location("compare_metrics", REPO / "scripts" / "compare_metrics.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_metrics"] = module
    spec.loader.exec_module(module)
    return module


def _scores(keys: np.ndarray) -> np.ndarray:
    return np.random.default_rng(len(keys)).uniform(0, 1, len(keys))


def _frames() -> dict[str, pd.DataFrame]:
    final = pd.concat([pd.DataFrame({"cell_id": CELLS, "model": m, "score": _scores(CELLS)}) for m in MODELS])
    oof = final.assign(rule="block", fold=1)[["cell_id", "model", "rule", "fold", "score"]]
    rows = {"sample_id": SAMPLES, "x": 1.5, "y": 2.5, "probability": _scores(SAMPLES)}
    samples = pd.concat([pd.DataFrame(rows | {"model": m}) for m in MODELS])
    return {"final_surface": final, "oof_surface": oof, "oof_predictions": samples}


def _docs() -> dict[str, dict]:
    areal = {"schema": "landrelease/areal_metrics/2", "model": "random_forest", "n_flagged": 12_000, "n_cells": 50}
    areal |= {"far_per_km2": 1.25, "hazard_area_km2": 20.0}
    return {
        "metrics": {"models": {"random_forest": {"cv": {"roc_auc": 0.8}, "params": {"ccp_alpha": 0.0}}}},
        "oof_metrics": {"models": {"random_forest": {"threshold_free": {"roc_auc": 0.7}}}},
        "areal_metrics": areal,
    }


def _workspace(root: Path, frames: dict[str, pd.DataFrame | None], docs: dict[str, dict]) -> Path:
    run = root / "configs" / "run.yaml"
    run.parent.mkdir(parents=True)
    run.write_text(yaml.safe_dump(_small_config_dict()))
    cfg = load_config(run)
    for name, frame in frames.items():
        if frame is not None:
            cfg.path(name).parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(cfg.path(name), index=False)
    for name, doc in docs.items():
        cfg.path(name).parent.mkdir(parents=True, exist_ok=True)
        cfg.path(name).write_text(json.dumps(doc))
    assignment = cfg.path("models") / "folds" / "assignment.json"
    assignment.parent.mkdir(parents=True, exist_ok=True)
    assignment.write_text(json.dumps({"folds": [0, 1]}))
    return run


def _pair(tmp_path: Path, frames_b=None, docs_b=None, frames_a=None) -> list[str]:
    a = _workspace(tmp_path / "a", frames_a or _frames(), _docs())
    b = _workspace(tmp_path / "b", frames_b or _frames(), docs_b or _docs())
    return ["--config-a", str(a), "--config-b", str(b)]


def _nudge(frame: pd.DataFrame, model: str, by: float, column: str = "score", rows: int = 1) -> pd.DataFrame:
    frame = frame.reset_index(drop=True).copy()
    index = frame.index[frame["model"] == model][:rows]
    frame.loc[index, column] = frame.loc[index, column] + by
    return frame


def _lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


def _score_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("score check ")]


# --------------------------------------------------------------------------- the check itself


def test_equal_scores_hold_for_every_file_and_model(compare, tmp_path, capsys):
    assert compare.main(_pair(tmp_path)) == 0
    lines = _score_lines(_lines(capsys))
    assert len(lines) == 6  # three files, two models
    assert all("differing rows 0" in line and "held" in line for line in lines)
    assert any("final_surface random_forest: rows 50" in line for line in lines)


def test_the_forest_within_1e_12_holds(compare, tmp_path, capsys):
    frames = _frames()
    frames["final_surface"] = _nudge(frames["final_surface"], "random_forest", 4e-13, rows=10)
    assert compare.main(_pair(tmp_path, frames_b=frames)) == 0
    line = next(x for x in _score_lines(_lines(capsys)) if "final_surface random_forest" in x)
    assert "differing rows 0" in line and "largest difference 4e-13" in line


@pytest.mark.parametrize(
    ("file", "model", "by", "column"),
    [
        ("final_surface", "random_forest", 2e-12, "score"),
        ("oof_surface", "random_forest", 1e-6, "score"),
        ("oof_predictions", "random_forest", 1e-9, "probability"),
        ("final_surface", "lightgbm", None, "score"),  # one bit: not bit-identical
        ("oof_predictions", "lightgbm", None, "probability"),
    ],
)
def test_beyond_the_tolerance_fails_with_counts_per_file_and_model(compare, tmp_path, capsys, file, model, by, column):
    frames = _frames()
    if by is None:
        frame = frames[file].reset_index(drop=True)
        rows = frame.index[frame["model"] == model][:3]
        frame.loc[rows, column] = np.nextafter(frame.loc[rows, column].to_numpy(), 2.0)
        frames[file] = frame
    else:
        frames[file] = _nudge(frames[file], model, by, column=column, rows=3)
    assert compare.main(_pair(tmp_path, frames_b=frames)) == 1
    lines = _lines(capsys)
    line = next(x for x in _score_lines(lines) if f"{file} {model}" in x)
    assert "FAILED" in line and "differing rows 3" in line


def test_rows_are_matched_by_key_not_by_position(compare, tmp_path, capsys):
    frames = {name: frame.sample(frac=1.0, random_state=3) for name, frame in _frames().items()}
    assert compare.main(_pair(tmp_path, frames_b=frames)) == 0
    assert all("differing rows 0" in line for line in _score_lines(_lines(capsys)))


def test_a_key_on_one_side_only_fails_and_is_counted(compare, tmp_path, capsys):
    frames = _frames()
    frames["final_surface"] = frames["final_surface"].iloc[1:]
    assert compare.main(_pair(tmp_path, frames_b=frames)) == 1
    line = next(x for x in _score_lines(_lines(capsys)) if "final_surface random_forest" in x)
    assert "FAILED" in line and "keys only in a 1" in line and "keys only in b 0" in line


def test_a_missing_score_on_one_side_is_a_differing_row(compare, tmp_path, capsys):
    frames = _frames()
    frames["oof_surface"] = frames["oof_surface"].reset_index(drop=True)
    frames["oof_surface"].loc[0, "score"] = np.nan
    assert compare.main(_pair(tmp_path, frames_b=frames)) == 1
    line = next(x for x in _score_lines(_lines(capsys)) if "oof_surface random_forest" in x)
    assert "differing rows 1" in line and "missing score on one side 1" in line


def test_missing_scores_on_both_sides_are_equal(compare, tmp_path, capsys):
    frames = _frames()
    frames["oof_surface"] = frames["oof_surface"].reset_index(drop=True)
    frames["oof_surface"].loc[0, "score"] = np.nan
    assert compare.main(_pair(tmp_path, frames_a=frames, frames_b=dict(frames))) == 0


def test_a_model_on_one_side_only_fails(compare, tmp_path, capsys):
    frames = _frames()
    frames["final_surface"] = frames["final_surface"][frames["final_surface"]["model"] == "random_forest"]
    assert compare.main(_pair(tmp_path, frames_b=frames)) == 1
    assert any("final_surface: models only in a: lightgbm" in x for x in _lines(capsys))


def test_nothing_printed_names_a_key_or_a_coordinate(compare, tmp_path, capsys):
    frames = _frames()
    frames["final_surface"] = _nudge(frames["final_surface"], "random_forest", 0.1, rows=5)
    frames["oof_predictions"] = frames["oof_predictions"].iloc[2:]
    compare.main(_pair(tmp_path, frames_b=frames))
    out = "\n".join(_lines(capsys))
    assert not any(str(key) in out for key in [*CELLS, *SAMPLES])
    assert str(tmp_path) not in out


# --------------------------------------------------------------------------- what a held check explains


def test_held_scores_explain_forest_differences_beyond_the_bounds(compare, tmp_path, capsys):
    docs = _docs()
    docs["metrics"]["models"]["random_forest"]["cv"]["roc_auc"] = 0.81  # 0.01, far beyond 1e-4
    docs["oof_metrics"]["models"]["random_forest"]["threshold_free"]["roc_auc"] = 0.69
    docs["areal_metrics"] |= {"n_flagged": 12_050, "far_per_km2": 1.3}
    assert compare.main(_pair(tmp_path, docs_b=docs)) == 0
    lines = _lines(capsys)
    heads = [x for x in lines if x.startswith("pair ")]
    assert len(heads) == 4
    assert all("equal: yes" in head for head in heads)
    assert sum("score check held, forest differences beyond the bounds: 1" in h for h in heads) == 2
    assert any("score check held, forest differences beyond the bounds: 2" in h for h in heads)
    assert "  explained by the score check: models.random_forest.cv.roc_auc by 0.01" in lines
    assert "  explained by the score check: n_flagged: 12000 against 12050" in lines


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["metrics"]["models"]["random_forest"]["params"].update(ccp_alpha=0.01),  # not a score value
        lambda d: d["areal_metrics"].update(hazard_area_km2=20.5),  # the hazard layer
        lambda d: d["areal_metrics"].update(n_cells=51),  # the grid
    ],
)
def test_held_scores_explain_nothing_the_scores_do_not_decide(compare, tmp_path, change):
    docs = _docs()
    change(docs)
    assert compare.main(_pair(tmp_path, docs_b=docs)) == 1


def test_a_failed_score_check_fails_even_with_equal_artefacts(compare, tmp_path, capsys):
    frames = _frames()
    frames["final_surface"] = _nudge(frames["final_surface"], "random_forest", 1e-6)
    assert compare.main(_pair(tmp_path, frames_b=frames)) == 1
    heads = [x for x in _lines(capsys) if x.startswith("pair ")]
    assert all("equal: yes" in head for head in heads)


# --------------------------------------------------------------------------- a missing score file


@pytest.mark.parametrize(("side", "word"), [("a", "a"), ("b", "b")])
def test_a_missing_score_file_is_said_and_its_artefacts_fall_back_to_the_bounds(compare, tmp_path, capsys, side, word):
    frames = _frames() | {"final_surface": None}
    args = _pair(tmp_path, frames_b=frames) if side == "b" else _pair(tmp_path, frames_a=frames)
    assert compare.main(args) == 0
    lines = _lines(capsys)
    assert f"score check final_surface: missing in {word}; not compared" in lines
    assert "  areal_metrics: score check not applied (final_surface missing in " + word + "): the bounds apply" in lines
    heads = [x for x in lines if x.startswith("pair ")]
    assert sum("score check not applied, the bounds apply" in head for head in heads) == 1
    assert sum("score check held" in head for head in heads) == 2


def test_with_a_missing_file_the_bounds_still_pass_and_fail(compare, tmp_path, capsys):
    frames = _frames() | {"final_surface": None}
    docs = _docs()
    docs["areal_metrics"] |= {"n_flagged": 12_001}  # within max(1, 1.2)
    assert compare.main(_pair(tmp_path, frames_b=frames, docs_b=docs)) == 0
    docs["areal_metrics"] |= {"n_flagged": 12_050}
    capsys.readouterr()
    assert compare.main(_pair(tmp_path / "again", frames_b=frames, docs_b=docs)) == 1


def test_a_missing_oof_predictions_falls_back_for_metrics_and_oof_metrics(compare, tmp_path, capsys):
    frames = _frames() | {"oof_predictions": None}
    docs = _docs()
    docs["metrics"]["models"]["random_forest"]["cv"]["roc_auc"] = 0.81
    assert compare.main(_pair(tmp_path, frames_b=frames, docs_b=docs)) == 1  # 0.01 beyond the bound, unexplained
    lines = _lines(capsys)
    assert "  metrics: score check not applied (oof_predictions missing in b): the bounds apply" in lines
    assert "  oof_metrics: score check not applied (oof_predictions missing in b): the bounds apply" in lines


def test_a_score_file_without_its_key_column_is_not_compared(compare, tmp_path, capsys):
    frames = _frames()
    frames["oof_predictions"] = frames["oof_predictions"].drop(columns="sample_id")
    assert compare.main(_pair(tmp_path, frames_b=frames)) == 0
    assert "score check oof_predictions: b lacks column sample_id; not compared" in _lines(capsys)


# --------------------------------------------------------------------------- one model at a time


def test_scores_are_read_one_model_at_a_time(tmp_path, monkeypatch):
    path = tmp_path / "s.parquet"
    _frames()["final_surface"].to_parquet(path, index=False)
    seen = []
    real = SC._read_model

    def spy(*args, **kwargs):
        keys, scores = real(*args, **kwargs)
        seen.append(len(keys))
        return keys, scores

    monkeypatch.setattr(SC, "_read_model", spy)
    result = SC.check_file("final_surface", path, path)
    assert result.held and seen == [len(CELLS)] * 4  # two models, two sides, one model's rows per read


# --------------------------------------------------------------------------- recorded input paths (owner, 2026-11-25)

DIGESTS = {"hazards": {"sha256": "ab" * 32}, "boundary": {"sha256": "cd" * 32}}


def _with_inputs(inputs: dict, digests: dict | None = None) -> dict[str, dict]:
    docs = _docs()
    for doc in docs.values():
        doc |= {"resolved_inputs": dict(inputs), "input_digests": json.loads(json.dumps(digests or DIGESTS))}
    return docs


def _inputs_pair(tmp_path: Path, a: dict, b: dict, frames_b=None, digests_b=None) -> list[str]:
    run_a = _workspace(tmp_path / "a", _frames(), _with_inputs(a))
    run_b = _workspace(tmp_path / "b", frames_b or _frames(), _with_inputs(b, digests_b))
    return ["--config-a", str(run_a), "--config-b", str(run_b)]


GATE1 = {"roads": "/srv/someone/work/ws/raw/roads.gpkg", "control_areas": None}
NOW = {"roads": "raw/roads.gpkg", "control_areas": None}
MOVED = {"roads": "/Volumes/old_disk/layers/roads.gpkg", "control_areas": None}


def test_an_input_path_in_another_notation_is_listed_and_does_not_fail(compare, tmp_path, capsys):
    assert compare.main(_inputs_pair(tmp_path, GATE1, NOW)) == 0
    lines = _lines(capsys)
    heads = [x for x in lines if x.startswith("pair ")]
    assert sum("input notation differences: 1; same name, other directory: 0" in h for h in heads) == 3
    assert lines.count("  input notation: resolved_inputs.roads: a absolute, b workspace") == 3
    assert not any("someone" in line or "roads.gpkg" in line for line in lines)  # no path is printed


@pytest.mark.parametrize(
    ("a", "b", "forms"),
    [
        (MOVED, NOW, "a absolute, b workspace"),
        ({"roads": "<outside>/roads.gpkg"}, {"roads": "/elsewhere/roads.gpkg"}, "a outside, b absolute"),
        ({"roads": "raw/old/roads.gpkg"}, {"roads": "raw/roads.gpkg"}, "a workspace, b workspace"),
        ({"roads": "/srv/someone/ws/raw/roads.gpkg"}, {"roads": "/a/roads.gpkg"}, "a absolute, b absolute"),
    ],
)
def test_the_same_name_in_another_directory_passes_when_every_surface_held(compare, tmp_path, capsys, a, b, forms):
    assert compare.main(_inputs_pair(tmp_path, a, b)) == 0
    lines = _lines(capsys)
    assert lines.count(f"  same name, other directory: resolved_inputs.roads: {forms}") == 3
    assert sum("same name, other directory: 1" in x for x in lines if x.startswith("pair ")) == 3


@pytest.mark.parametrize("surface", ["final_surface", "oof_surface"])
def test_the_same_name_in_another_directory_fails_where_a_surface_was_not_compared(compare, tmp_path, capsys, surface):
    assert compare.main(_inputs_pair(tmp_path, MOVED, NOW, frames_b=_frames() | {surface: None})) == 1
    lines = _lines(capsys)
    assert lines.count("  differs: resolved_inputs.roads: differs") == 3  # metrics too: its scores held, not the cells
    assert compare.main(_inputs_pair(tmp_path / "again", GATE1, NOW, frames_b=_frames() | {surface: None})) == 1


def test_notation_still_passes_where_the_artefact_s_own_sources_held(compare, tmp_path, capsys):
    # final_surface missing: areal_metrics falls back to the bounds and fails; metrics and oof_metrics pass.
    compare.main(_inputs_pair(tmp_path, GATE1, NOW, frames_b=_frames() | {"final_surface": None}))
    lines = _lines(capsys)
    assert lines.count("  input notation: resolved_inputs.roads: a absolute, b workspace") == 2
    assert lines.count("  differs: resolved_inputs.roads: differs") == 1


def test_the_same_name_in_another_directory_fails_where_a_surface_check_failed(compare, tmp_path, capsys):
    frames = _frames()
    frames["oof_surface"] = _nudge(frames["oof_surface"], "random_forest", 1e-6)
    assert compare.main(_inputs_pair(tmp_path, MOVED, NOW, frames_b=frames)) == 1
    assert "  differs: resolved_inputs.roads: differs" in _lines(capsys)


@pytest.mark.parametrize(
    ("a", "b", "digests_b"),
    [
        (GATE1, NOW, {"hazards": {"sha256": "ef" * 32}, "boundary": DIGESTS["boundary"]}),  # other bytes
        (GATE1, NOW, {"hazards": DIGESTS["hazards"]}),  # a digest missing
        (GATE1, {"roads": "raw/roads_v2.gpkg", "control_areas": None}, None),  # another file name
        (GATE1, {"roads": "raw/roads.gpkg", "control_areas": "raw/control.gpkg"}, None),  # none against a path
        (GATE1, {"roads": "raw/roads.gpkg"}, None),  # a key on one side only
    ],
)
def test_input_paths_fail_beyond_the_rule(compare, tmp_path, a, b, digests_b):
    assert compare.main(_inputs_pair(tmp_path, a, b, digests_b=digests_b)) == 1


def test_only_top_level_resolved_inputs_get_the_input_rule(compare, tmp_path):
    a, b = _with_inputs(NOW), _with_inputs(NOW)
    a["metrics"]["models"]["random_forest"]["source"] = GATE1["roads"]
    b["metrics"]["models"]["random_forest"]["source"] = NOW["roads"]
    run_a, run_b = _workspace(tmp_path / "a", _frames(), a), _workspace(tmp_path / "b", _frames(), b)
    assert compare.main(["--config-a", str(run_a), "--config-b", str(run_b)]) == 1


# --------------------------------------------------------------------------- permutation importance (owner, 2026-11-25)


def _importance(value: float) -> dict[str, dict]:
    docs = _docs()
    ranking = [{"feature": "f", "value": value}]
    docs["metrics"]["models"]["random_forest"]["cv"]["importance"] = {"ranking": ranking}
    return docs


def test_a_held_score_check_does_not_explain_permutation_importance(compare, tmp_path, capsys):
    run_a = _workspace(tmp_path / "a", _frames(), _importance(0.25))
    run_b = _workspace(tmp_path / "b", _frames(), _importance(0.26))
    assert compare.main(["--config-a", str(run_a), "--config-b", str(run_b)]) == 1
    assert "  float differs: models.random_forest.cv.importance.ranking[0].value by 0.01" in _lines(capsys)


def test_permutation_importance_keeps_the_forest_s_bound(compare, tmp_path):
    run_a = _workspace(tmp_path / "a", _frames(), _importance(0.25))
    run_b = _workspace(tmp_path / "b", _frames(), _importance(0.25 + 5e-5))
    assert compare.main(["--config-a", str(run_a), "--config-b", str(run_b)]) == 0

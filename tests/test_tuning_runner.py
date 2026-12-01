# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 3 end to end: ``python -m landrelease.tuning_runner run`` and ``summary`` (synthetic only).

Written before :mod:`landrelease.tuning_runner` and :mod:`landrelease.tuning_summary`. Pinned (plan sections 6.0,
6.4, 6.11, 6.11b): a pilot set prepares once, runs one study per (seed, outer fold, model) in its own process and the
pilot's full-area comparison; the results do not depend on ``--workers``; a rerun keeps finished studies; the group
cap is checked before anything is written; unusable requests are refused; the summary's figures are the result
files' and it prints no path.
"""

from __future__ import annotations

import json
import statistics

import pytest
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

from landrelease import records
from landrelease import tuning_prepare as TP
from landrelease import tuning_runner as TR
from landrelease import tuning_summary as TSUM

MODELS = ("random_forest", "lightgbm")
TRIALS, ASSIGNMENTS = 3, 3


def _request(path, name, workers=1, **changes):
    base = {
        "config": path,
        "seeds": (42,),
        "outer_folds": (0,),
        "models": MODELS,
        "trials": TRIALS,
        "workers": workers,
        "name": name,
        "pilot": True,
        "settings": TP.Settings(km=KM, n_folds=N_OUTER, outer_seed=OUTER_SEED, background=30),
        "pilot_assignments": ASSIGNMENTS,
    }
    return TR.Request(**(base | changes))


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    path, cfg = build_run(tmp_path_factory.mktemp("tuning_runner"))
    return path, cfg, TR.run_set(_request(path, "pilot"))


def _results(set_dir):
    return {p.name: json.loads(p.read_text()) for p in sorted((set_dir / TR.RESULTS).glob("*.json"))}


def _untimed(document):
    if isinstance(document, dict):
        return {k: _untimed(v) for k, v in document.items() if k != "seconds"}
    if isinstance(document, list):
        return [_untimed(v) for v in document]
    return document


def test_a_pilot_set_is_complete_with_one_study_per_model_and_the_comparison(pilot):
    _, _, set_dir = pilot
    record = json.loads((set_dir / TR.SET_NAME).read_text())
    assert record["complete"]
    assert all(t["exit"] == 0 for t in record["tasks"])
    assert sorted(t["task"] for t in record["tasks"]) == ["full", "full", "prepare", "study", "study"]
    assert all(t["peak_bytes"] > 0 for t in record["tasks"])
    results = _results(set_dir)
    for model in MODELS:
        study = results[TR.study_name(42, 0, model)]
        assert len(study["trials"]) == TRIALS and len(study["pilot_spread"]) == ASSIGNMENTS
        full = results[TR.full_name(42, 0, model)]
        assert {"subsample", "full"} <= set(full)


def test_the_results_do_not_depend_on_the_workers(pilot):
    path, _, set_dir = pilot
    again = TR.run_set(_request(path, "pilot_two_workers", workers=2))
    assert _untimed(_results(again)) == _untimed(_results(set_dir))


def test_a_rerun_keeps_the_finished_studies(pilot):
    path, _, set_dir = pilot
    before = _results(set_dir)
    TR.run_set(_request(path, "pilot"))
    record = json.loads((set_dir / TR.SET_NAME).read_text())
    assert record["complete"] and not [t for t in record["tasks"] if t["task"] in {"study", "prepare", "full"}]
    assert _results(set_dir) == before


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"models": ("random_forest", "catboost")}, "no search space"),
        ({"outer_folds": (N_OUTER,)}, "outer fold"),
        ({"trials": 0}, "trials"),
        ({"seeds": ()}, "seed"),
        ({"workers": 0}, "workers"),
    ],
)
def test_unusable_requests_are_refused_before_anything_is_written(pilot, changes, message):
    path, cfg, _ = pilot
    with pytest.raises(ValueError, match=message):
        TR.run_set(_request(path, "refused", **changes))
    assert not (TR.tuning_dir(cfg) / "refused").exists()


def test_an_existing_set_with_other_settings_is_refused(pilot):
    path, _, _ = pilot
    with pytest.raises(ValueError, match="other settings"):
        TR.run_set(_request(path, "pilot", trials=TRIALS + 1))


def test_the_group_cap_is_checked_before_anything_is_written(pilot, monkeypatch):
    path, cfg, _ = pilot
    monkeypatch.setattr(records, "MAX_GROUP_SHARE", 0.01)
    with pytest.raises(TR.CapError) as refused:
        TR.run_set(_request(path, "capped"))
    assert any(line.startswith("outer fold 0:") for line in refused.value.lines)
    assert not (TR.tuning_dir(cfg) / "capped").exists()


def test_the_command_prints_the_cap_failures_and_exits_1(pilot, monkeypatch, capsys):
    path, _, _ = pilot
    monkeypatch.setattr(records, "MAX_GROUP_SHARE", 0.01)
    argv = ["run", "--config", str(path), "--seeds", "42", "--outer-folds", "0", "--models", "random_forest"]
    argv += ["--trials", "2", "--set-name", "capped_cli", "--km", str(KM), "--n-outer", str(N_OUTER)]
    assert TR.main(argv) == 1
    assert "outer fold 0:" in capsys.readouterr().out


# --------------------------------------------------------------------------- the summary


def test_the_pilot_summary_figures_are_the_result_files(pilot):
    _, _, set_dir = pilot
    lines = TSUM.pilot_lines(set_dir)
    text = "\n".join(lines)
    for model in MODELS:
        study = _results(set_dir)[TR.study_name(42, 0, model)]
        values = [t["value"] for t in study["trials"]]
        spread = study["pilot_spread"]
        assert f"model {model}: 1 study, {TRIALS} trials" in text
        assert f"sd {statistics.stdev(values):.4f}" in text
        assert f"best - trial 0 {max(values) - values[0]:+.4f}" in text
        assert f"sd {statistics.stdev(spread):.4f}, range {max(spread) - min(spread):.4f}" in text


def test_the_pilot_summary_reads_the_comparison_and_the_held_out_fold(pilot):
    _, _, set_dir = pilot
    text = "\n".join(TSUM.pilot_lines(set_dir))
    assert "subsample against the full inner area" in text
    assert "held-out fold" in text
    assert "peak memory" in text
    assert "/" not in text.replace(" / ", "")


def test_the_summary_command_prints_and_exits_0(pilot, capsys):
    _, _, set_dir = pilot
    assert TR.main(["summary", "--set", str(set_dir)]) == 0
    out = capsys.readouterr().out
    assert "model random_forest" in out and str(set_dir) not in out

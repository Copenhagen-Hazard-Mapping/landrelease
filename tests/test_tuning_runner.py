# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 3 end to end: ``python -m landrelease.tuning_runner run`` and ``summary`` (synthetic only).

Written before :mod:`landrelease.tuning_runner` and :mod:`landrelease.tuning_summary`. Pinned (plan sections 6.0,
6.4, 6.11, 6.11b): a pilot set prepares once, runs one study per (seed, outer fold, model) in its own process and the
pilot's full-area comparison; the results do not depend on ``--workers``; a rerun keeps finished studies; the group
cap is checked before anything is written; unusable requests are refused; the summary's figures are the result
files' and it prints no path. ``landrelease tune`` and ``tune-summary`` are the same commands (owner, 2026-12-02).

Added 2026-12-02 after the pilot (owner): ``--inner regions|blocks`` (default blocks) and ``--model-trials`` travel
in the set record, and a record written before them reads as blocks with one trial count, so the first pilot set
stays readable and resumable; the summary prints the inner design, each study's best values beside trial 0's, the
inner folds left out without hazard ground, and the machine's memory in GB with GiB beside it.

Added 2026-12-03 after the second pilots (owner): ``--inner-repeats`` (default 1) and ``--max-group-share`` (default
0.1, :data:`landrelease.records.MAX_GROUP_SHARE`) travel in the set record, and a record written before them reads as
1 and 0.1; the cap check writes each outer fold's training rows, largest group and share, and the fold holding the
largest group, into the set record, and the summary prints them; the summary prints the decision figures
(:mod:`landrelease.tuning_decision`).

Added 2026-12-07 for run K's tuning check (step 21): a set prepared from other samples is refused before anything
is written, because run K's sets share A7's tuning folder and the set record does not name the config.
"""

from __future__ import annotations

import json
import statistics
import sys

import pytest
import yaml
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

import landrelease
from landrelease import cli, records
from landrelease import tuning_prepare as TP
from landrelease import tuning_runner as TR
from landrelease import tuning_spaces as TS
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


def test_a_config_with_study_areas_is_refused_before_anything_is_written(pilot):
    """The search reads the run's training rows, which still hold any declared study area: it must not tune there."""
    path, cfg, _ = pilot
    d = yaml.safe_load(path.read_text())
    d["evaluation"]["study_areas"] = [{"name": "reserved", "bounds": [0.0, 0.0, 1.0, 1.0]}]
    reserved = path.with_name("with_study_area.yaml")
    reserved.write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError, match="study area"):
        TR.run_set(_request(reserved, "with_area"))
    assert not (TR.tuning_dir(cfg) / "with_area").exists()


def test_a_record_written_before_the_inner_design_reads_as_blocks(pilot):
    path, _, set_dir = pilot
    record = json.loads((set_dir / TR.SET_NAME).read_text())
    assert record["request"]["inner"] == "blocks" and record["request"]["model_trials"] == {}
    for key in ("inner", "model_trials"):
        del record["request"][key]
    (set_dir / TR.SET_NAME).write_text(json.dumps(record))
    assert "inner folds: blocks" in TSUM.pilot_lines(set_dir)[0]
    TR.run_set(_request(path, "pilot"))
    assert json.loads((set_dir / TR.SET_NAME).read_text())["complete"]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"inner": "cells"}, "inner"),
        ({"model_trials": (("catboost", 2),)}, "trials"),
        ({"model_trials": (("lightgbm", 0),)}, "trials"),
        ({"inner_repeats": 0}, "inner repeats"),
        ({"max_group_share": 0.0}, "group share"),
        ({"max_group_share": 1.5}, "group share"),
    ],
)
def test_an_unusable_inner_design_or_trial_count_is_refused(pilot, changes, message):
    path, cfg, _ = pilot
    with pytest.raises(ValueError, match=message):
        TR.run_set(_request(path, "refused_inner", **changes))
    assert not (TR.tuning_dir(cfg) / "refused_inner").exists()


def test_a_region_set_runs_each_model_with_its_own_trial_count(pilot):
    path, _, _ = pilot
    request = _request(path, "regions", inner="regions", model_trials=(("lightgbm", TRIALS + 1),), pilot=False)
    set_dir = TR.run_set(request)
    record = json.loads((set_dir / TR.SET_NAME).read_text())
    assert record["complete"] and record["request"]["inner"] == "regions"
    assert record["request"]["model_trials"] == {"lightgbm": TRIALS + 1}
    results = _results(set_dir)
    assert len(results[TR.study_name(42, 0, "random_forest")]["trials"]) == TRIALS
    lightgbm = results[TR.study_name(42, 0, "lightgbm")]
    assert len(lightgbm["trials"]) == TRIALS + 1 and lightgbm["inner_design"] == "regions"
    lines = TSUM.pilot_lines(set_dir)
    assert "inner folds: regions" in lines[0]
    assert any(line.startswith("  inner folds per trial: scored ") for line in lines)


def test_the_set_record_holds_the_repeats_the_cap_and_each_folds_share(pilot):
    _, _, set_dir = pilot
    record = json.loads((set_dir / TR.SET_NAME).read_text())
    assert record["request"]["inner_repeats"] == 1 and record["request"]["max_group_share"] == records.MAX_GROUP_SHARE
    (fold,) = record["group_cap"]["folds"]
    assert fold["fold"] == 0 and fold["share"] == fold["largest_group_rows"] / fold["training_rows"]
    assert fold["share"] <= records.MAX_GROUP_SHARE and record["group_cap"]["largest_group_fold"] in range(N_OUTER)
    lines = TSUM.pilot_lines(set_dir)
    assert "inner folds: blocks, 1 inner assignment per trial" in lines[0]
    cap = f"group cap {records.MAX_GROUP_SHARE:g} of the outer training rows: outer fold 0 "
    assert f"{cap}{fold['largest_group_rows']} of {fold['training_rows']} rows ({fold['share']:.4f})" in lines
    assert f"largest group (by rows) in outer fold {record['group_cap']['largest_group_fold']}" in lines
    assert any(line.startswith("  decision, all pairs: ") and "needs at least 2 outer folds" in line for line in lines)


def test_an_older_record_reads_as_one_repeat_and_the_cap_of_one_tenth(pilot):
    path, _, set_dir = pilot
    record = json.loads((set_dir / TR.SET_NAME).read_text())
    for key in ("inner_repeats", "max_group_share"):
        del record["request"][key]
    del record["group_cap"]
    (set_dir / TR.SET_NAME).write_text(json.dumps(record))
    lines = TSUM.pilot_lines(set_dir)
    assert "1 inner assignment per trial" in lines[0]
    assert "group cap 0.1 of the outer training rows: shares not recorded" in lines
    assert "largest group (by rows): not recorded" in lines
    TR.run_set(_request(path, "pilot"))
    assert json.loads((set_dir / TR.SET_NAME).read_text())["complete"]


def test_the_max_group_share_is_the_cap(pilot):
    path, cfg, set_dir = pilot
    share = json.loads((set_dir / TR.SET_NAME).read_text())["group_cap"]["folds"][0]["share"]
    with pytest.raises(TR.CapError) as refused:
        TR.run_set(_request(path, "below_share", max_group_share=share - 1e-6))
    assert any(line.startswith("outer fold 0:") for line in refused.value.lines)
    assert not (TR.tuning_dir(cfg) / "below_share").exists()
    at = TR.run_set(_request(path, "at_share", max_group_share=share, models=("lightgbm",), trials=1, pilot=False))
    assert json.loads((at / TR.SET_NAME).read_text())["request"]["max_group_share"] == share


def test_a_set_with_repeats_and_two_folds_prints_both_versions_of_the_decision(pilot):
    path, _, _ = pilot
    request = _request(
        path, "repeats", inner="regions", inner_repeats=2, outer_folds=(0, 1), models=("lightgbm",), pilot=False
    )
    set_dir = TR.run_set(request)
    record = json.loads((set_dir / TR.SET_NAME).read_text())
    assert record["complete"] and record["request"]["inner_repeats"] == 2
    for fold in (0, 1):
        study = _results(set_dir)[TR.study_name(42, fold, "lightgbm")]
        assert study["inner_repeats"] == 2 and all(len(t["inner_values"]) == 2 for t in study["trials"])
    lines = TSUM.pilot_lines(set_dir)
    assert "inner folds: regions, 2 inner assignments per trial" in lines[0]
    assert any(line.startswith("  decision, all pairs: mean ") and "over 2 folds" in line for line in lines)
    assert any(line.startswith("  decision, without seed 42, outer fold 0: ") for line in lines)
    assert any(line.startswith("  decision, all pairs: median of the best values over 2 studies: ") for line in lines)


def test_an_existing_set_with_other_settings_is_refused(pilot):
    path, _, _ = pilot
    with pytest.raises(ValueError, match="other settings"):
        TR.run_set(_request(path, "pilot", trials=TRIALS + 1))


def test_an_existing_set_prepared_from_other_samples_is_refused_and_left_as_it_was(pilot, monkeypatch):
    """Step 21 (2026-12-07): run K's sets share A7's tuning folder, and the set record does not name the config, so
    a set name repeated with the same settings from another run must not resume into that run's set."""
    from landrelease import repeats

    path, _, set_dir = pilot
    before = {p.name: p.read_bytes() for p in (set_dir, set_dir / TR.RESULTS) for p in sorted(p.glob("*.json"))}
    monkeypatch.setattr(repeats, "sha256", lambda _: "0" * 64)  # another run's samples
    with pytest.raises(ValueError, match="other samples"):
        TR.run_set(_request(path, "pilot"))
    after = {p.name: p.read_bytes() for p in (set_dir, set_dir / TR.RESULTS) for p in sorted(p.glob("*.json"))}
    assert after == before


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


def test_the_summary_flags_each_studys_best_values_on_a_bound(pilot):
    _, _, set_dir = pilot
    lines = TSUM.pilot_lines(set_dir)
    for model in MODELS:
        study = _results(set_dir)[TR.study_name(42, 0, model)]
        flagged = TS.on_bound(model, study["best"]["values"])
        expected = ", ".join(f"{name} {side} ({bound:g})" for name, side, bound in flagged) or "none"
        assert f"  best on a bound of its space, held-out fold 0, seed 42: {expected}" in lines


def test_the_summary_prints_each_studys_best_values_beside_trial_zeros(pilot):
    _, _, set_dir = pilot
    lines = TSUM.pilot_lines(set_dir)
    for model in MODELS:
        study = _results(set_dir)[TR.study_name(42, 0, model)]
        zero, best = study["trials"][0]["values"], study["best"]["values"]
        pairs = ", ".join(f"{k} {TSUM.value_text(zero[k])} -> {TSUM.value_text(best[k])}" for k in zero)
        assert f"  trial 0 -> best, held-out fold 0, seed 42: {pairs}" in lines
    assert TSUM.value_text(None) == "None" and TSUM.value_text(0.123456) == "0.1235" and TSUM.value_text(7) == "7"
    assert TSUM.value_text(True) == "True" and TSUM.value_text("sqrt") == "sqrt"


def test_the_summary_names_the_memory_units():
    """A machine of 64 GiB is 68.7 GB; the line names both, so neither reads as the other (owner, 2026-12-02)."""
    task = {"task": "study", "model": "lightgbm", "peak_bytes": 1.58e9, "started": 0.0, "ended": 1.0}
    line = TSUM._memory_lines([task])[-1]
    assert line.startswith("--workers for studies at ") and "GB = 10^9 bytes, as the peaks" in line
    assert " GiB; " in line and "8 GB kept" in line


def test_the_summary_command_prints_and_exits_0(pilot, capsys):
    _, _, set_dir = pilot
    assert TR.main(["summary", "--set", str(set_dir)]) == 0
    out = capsys.readouterr().out
    assert "model random_forest" in out and str(set_dir) not in out


# --------------------------------------------------------------------------- `landrelease tune` and `tune-summary`


def _options(parser):
    """Each option of ``parser`` with its default, ``--config`` and help left out."""
    return {a.dest: a.default for a in parser._actions if a.option_strings and a.dest not in {"help", "config"}}


def test_landrelease_tune_takes_the_options_of_the_runner():
    tune = _subparser("tune")
    assert _options(tune) == _options(TR._parser()._subparsers._group_actions[0].choices["run"]) | {"verbose": False}


def test_landrelease_tune_parses_the_inner_design_and_the_trials_per_model():
    base = ["tune", "--config", "run.yaml", "--seeds", "42", "--outer-folds", "0", "--set-name", "x"]
    args = cli.build_parser().parse_args(base)
    assert args.inner == "blocks" and args.model_trials == ()
    args = cli.build_parser().parse_args(base + ["--inner", "regions", "--model-trials", "lightgbm=80"])
    assert args.inner == "regions" and args.model_trials == (("lightgbm", 80),)
    assert TR._request(args).model_trials == (("lightgbm", 80),) and TR._request(args).inner == "regions"
    for bad in (["--inner", "cells"], ["--model-trials", "lightgbm"], ["--model-trials", "lightgbm=many"]):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(base + bad)


def test_landrelease_tune_parses_the_inner_repeats_and_the_max_group_share():
    base = ["tune", "--config", "run.yaml", "--seeds", "42", "--outer-folds", "0", "--set-name", "x"]
    args = cli.build_parser().parse_args(base)
    assert args.inner_repeats == 1 and args.max_group_share == records.MAX_GROUP_SHARE
    args = cli.build_parser().parse_args(base + ["--inner-repeats", "5", "--max-group-share", "0.11"])
    assert (TR._request(args).inner_repeats, TR._request(args).max_group_share) == (5, 0.11)
    for bad in (["--inner-repeats", "many"], ["--max-group-share", "a tenth"]):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(base + bad)


def test_the_tune_commands_log_the_config_line_at_debug_only():
    assert {"tune", "tune-summary"} <= cli.AGGREGATE_ONLY


def test_landrelease_tune_runs_a_set_with_the_studies_of_the_runner(pilot, capsys):
    path, cfg, set_dir = pilot
    argv = ["tune", "--config", str(path), "--seeds", "42", "--outer-folds", "0", "--models", "random_forest"]
    argv += ["--trials", "2", "--set-name", "via_cli", "--km", str(KM), "--n-outer", str(N_OUTER), "--background", "30"]
    assert cli.main(argv) == 0
    assert "tuning set via_cli: complete yes; failed tasks none" in capsys.readouterr().out
    study = _results(TR.tuning_dir(cfg) / "via_cli")[TR.study_name(42, 0, "random_forest")]
    pilot_study = _results(set_dir)[TR.study_name(42, 0, "random_forest")]
    assert _untimed(study["trials"]) == _untimed(pilot_study["trials"][:2])


def test_landrelease_tune_prints_the_cap_failures_and_exits_1(pilot, monkeypatch, capsys):
    path, cfg, _ = pilot
    monkeypatch.setattr(records, "MAX_GROUP_SHARE", 0.01)
    argv = ["tune", "--config", str(path), "--seeds", "42", "--outer-folds", "0", "--models", "random_forest"]
    argv += ["--trials", "2", "--set-name", "capped_tune", "--km", str(KM), "--n-outer", str(N_OUTER)]
    assert cli.main(argv) == 1
    out = capsys.readouterr().out
    assert out.startswith("group cap: nothing was trained") and "outer fold 0:" in out
    assert not (TR.tuning_dir(cfg) / "capped_tune").exists()


def test_landrelease_tune_refuses_an_unusable_request_and_exits_1(pilot, caplog):
    path, cfg, _ = pilot
    argv = ["tune", "--config", str(path), "--seeds", "42", "--outer-folds", str(N_OUTER), "--set-name", "refused_cli"]
    with caplog.at_level("ERROR", logger="landrelease"):
        assert cli.main(argv + ["--km", str(KM), "--n-outer", str(N_OUTER)]) == 1
    assert "tune refused" in caplog.text and "outer fold" in caplog.text
    assert not (TR.tuning_dir(cfg) / "refused_cli").exists()


def test_landrelease_tune_names_the_extra_when_optuna_is_missing(pilot, monkeypatch, caplog):
    path, _, _ = pilot
    monkeypatch.setitem(sys.modules, "optuna", None)
    for name in [m for m in sys.modules if m.startswith("landrelease.tuning")]:
        monkeypatch.delitem(sys.modules, name)
        monkeypatch.delattr(landrelease, name.split(".")[1], raising=False)
    with caplog.at_level("ERROR", logger="landrelease"):
        assert cli.main(["tune", "--config", str(path), "--seeds", "42", "--outer-folds", "0", "--set-name", "x"]) == 1
    assert "'tuning' extra" in caplog.text


def test_landrelease_tune_summary_prints_the_pilot_summary(pilot, capsys):
    path, _, set_dir = pilot
    assert cli.main(["tune-summary", "--config", str(path), "--set", str(set_dir)]) == 0
    assert capsys.readouterr().out.splitlines() == TSUM.pilot_lines(set_dir)


def test_landrelease_tune_summary_refuses_a_folder_without_a_set(pilot, tmp_path, caplog):
    path, _, _ = pilot
    with caplog.at_level("ERROR", logger="landrelease"):
        assert cli.main(["tune-summary", "--config", str(path), "--set", str(tmp_path)]) == 1
    assert "tune summary refused" in caplog.text


def _subparser(name):
    return cli.build_parser()._subparsers._group_actions[0].choices[name]

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Item 1's repeats (``landrelease repeat``): the base run's samples refitted under other fold and model seeds.

What is pinned here (the Gate 2 plan, item 1; owner 2026-11-23 and 2026-11-24):

* a legacy repeat (no seed set) gives the base run's ``oof_metrics.json`` under the comparison's rule;
* the same seed gives identical artefacts, on one worker or two;
* a seed sets the folds as :func:`landrelease.folds.seeded_group_folds` does, and every model runs on one thread;
* ``fold_balance.json`` sums to the totals; the set record links the repeats to the base run, its samples and the
  cell cache; a changed samples file and a stale cell cache are refused;
* each subprocess's peak memory is recorded, and the summary prints no path.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import _small_config_dict

from landrelease import (
    cell_features,
    cli,
    field_map,
    folds,
    repeat_runner,
    repeat_summary,
    repeats,
    sampling,
    site_bootstrap,
)
from landrelease.config import load_config
from landrelease.digest import sha256
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
MODELS = ["random_forest", "logistic_regression"]


def _config(root: Path) -> Path:
    d = _small_config_dict()
    d["models"]["enabled"] = list(MODELS)
    # The base run on one thread as well, so that a legacy repeat must equal it exactly: on all cores the forest's
    # probabilities differ by thread order (2.2e-16 here), and on 144 samples one moved tie shifts ROC AUC by 1e-4.
    assert d["models"]["random_forest"]["n_jobs"] == 1
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    path = root / "configs" / "run.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(d))
    return path


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    logging.disable(logging.WARNING)
    try:
        path = _config(tmp_path_factory.mktemp("repeats"))
        cfg = load_config(path)
        pipe = Pipeline(cfg)
        pipe.generate_synthetic()
        pipe.run_all()
        cell_features.build(cfg)
        sha_before = sha256(cfg.path("samples"))
        sets = {
            "two": repeat_runner.run_set(path, repeats.SEEDED, [3, 4], workers=2, name="two"),
            "one": repeat_runner.run_set(path, repeats.SEEDED, [3], workers=1, name="one"),
            "legacy": repeat_runner.run_set(path, repeats.LEGACY, [], workers=2, name="legacy"),
            "rf": repeat_runner.run_set(path, repeats.MODEL_SEED_ONLY, [5], workers=2, name="rf"),
        }
        return path, cfg, sets, sha_before
    finally:
        logging.disable(logging.NOTSET)


@pytest.fixture(scope="module")
def compare():
    spec = importlib.util.spec_from_file_location("compare_metrics", REPO / "scripts" / "compare_metrics.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_metrics"] = module
    spec.loader.exec_module(module)
    return module


def _record(set_dir: Path) -> dict:
    return json.loads((set_dir / repeat_runner.SET_NAME).read_text())


def _repeat_dir(set_dir: Path, seed: int | None) -> Path:
    return set_dir / repeats.repeat_dir_name(seed)


def _json(set_dir: Path, seed: int | None, name: str) -> dict:
    return json.loads((_repeat_dir(set_dir, seed) / name).read_text())


# --------------------------------------------------------------------------- what a repeat reproduces


def test_a_legacy_repeat_equals_the_base_run(base, compare):
    _, cfg, sets, _ = base
    found = compare.compare_documents(
        json.loads(cfg.path("oof_metrics").read_text()), _json(sets["legacy"], None, "oof_metrics.json")
    )
    assert found.equal, (found.exact, found.text, found.floats, found.only_a, found.only_b)
    assert not (found.rounding or found.thread_order or found.forest_counts) and found.largest[0] == 0.0
    assert set(found.expected_b) == {"library_versions", *(f"models.{m}.params" for m in MODELS)}


def test_a_legacy_repeat_scores_every_sample_as_the_base_run_did(base):
    _, cfg, sets, _ = base
    columns = ["model", "fold", "sample_id", "label", "probability"]
    first = pd.read_parquet(cfg.path("oof_predictions"))[columns]
    second = pd.read_parquet(_repeat_dir(sets["legacy"], None) / "oof_predictions.parquet")[columns]
    pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))


def test_the_same_seed_gives_identical_artefacts_on_one_or_two_workers(base, compare):
    _, _, sets, _ = base
    a, b = _json(sets["two"], 3, "oof_metrics.json"), _json(sets["one"], 3, "oof_metrics.json")
    found = compare.compare_documents(a, b)
    assert found.equal and not (found.rounding or found.thread_order or found.forest_counts or found.expected_b)
    assert found.largest[0] == 0.0
    for name in ("fold_balance.json", "assignment.json"):
        first, second = _json(sets["two"], 3, name), _json(sets["one"], 3, name)
        first.pop("run_id"), second.pop("run_id")
        assert first == second, name
    for name in ("folds.parquet", "oof_predictions.parquet"):
        first, second = (pd.read_parquet(_repeat_dir(s, 3) / name) for s in (sets["two"], sets["one"]))
        pd.testing.assert_frame_equal(first.drop(columns="run_id"), second.drop(columns="run_id"))


def test_two_seeds_give_two_splits_each_as_the_seeded_rule_makes_it(base):
    _, cfg, sets, _ = base
    by_seed = {seed: pd.read_parquet(_repeat_dir(sets["two"], seed) / "folds.parquet") for seed in (3, 4)}
    for seed, frame in by_seed.items():
        expected = folds.seeded_group_folds(frame["group"].to_numpy(), cfg.evaluation.n_splits, seed)
        assert np.array_equal(frame["fold"].to_numpy(), expected), seed
    assert not np.array_equal(by_seed[3]["fold"].to_numpy(), by_seed[4]["fold"].to_numpy())


def test_every_model_runs_on_one_thread_and_records_its_parameters(base):
    _, _, sets, _ = base
    doc = _json(sets["two"], 3, "oof_metrics.json")
    assert set(doc["models"]) == set(MODELS)
    assert doc["models"]["random_forest"]["params"]["n_jobs"] == 1
    assert doc["models"]["logistic_regression"]["params"]["n_jobs"] is None  # no thread setting since sklearn 1.8
    assert doc["models"]["random_forest"]["params"]["random_state"] == 3
    assert "scikit-learn" in doc["library_versions"]


def test_each_repeat_has_its_own_run_id_in_every_artefact(base):
    _, _, sets, _ = base
    ids = {}
    for seed in (3, 4):
        run_id = _json(sets["two"], seed, "oof_metrics.json")["run_id"]
        assert _json(sets["two"], seed, "assignment.json")["run_id"] == run_id
        assert _json(sets["two"], seed, "fold_balance.json")["run_id"] == run_id
        for name in ("folds.parquet", "oof_predictions.parquet"):
            assert set(pd.read_parquet(_repeat_dir(sets["two"], seed) / name)["run_id"]) == {run_id}
        ids[seed] = run_id
    assert ids[3] != ids[4]


REPEAT_FILES = {
    "oof_metrics.json",
    "oof_predictions.parquet",
    "folds.parquet",
    "fold_balance.json",
    "assignment.json",
    repeats.SITES,
}


def test_a_repeat_keeps_no_working_files(base):
    _, _, sets, _ = base
    assert {p.name for p in _repeat_dir(sets["two"], 3).iterdir()} == REPEAT_FILES
    # a legacy repeat adds its out-of-fold surface, for the score check against the base run (owner, 2026-11-26)
    assert {p.name for p in _repeat_dir(sets["legacy"], None).iterdir()} == REPEAT_FILES | {repeats.SURFACE}


# --------------------------------------------------------------------------- the legacy comparison (owner, 2026-11-26)


def _compare_legacy(compare, path: Path, repeat_dir: Path, capsys) -> tuple[int, str]:
    code = compare.main(["--config-a", str(path), "--repeat-b", str(repeat_dir)])
    return code, capsys.readouterr().out


def test_the_legacy_comparison_checks_the_scores_and_passes(base, compare, capsys):
    path, _, sets, _ = base
    code, out = _compare_legacy(compare, path, _repeat_dir(sets["legacy"], None), capsys)
    assert code == 0, out
    assert out.startswith(
        "compared with a repeat: oof_predictions, oof_surface, oof_metrics, fold_assignment; "
        "a repeat writes no areal_metrics, final_surface, metrics\n"
    )
    for name in ("oof_predictions", "oof_surface"):
        for model in MODELS:
            held = rf"^score check {name} {model}: rows [1-9][0-9]* .* differing rows 0 .*; held$"
            assert re.search(held, out, re.MULTILINE)
    assert "final_surface" not in out.split("\n", 1)[1]
    # the two JSON pairs: oof_metrics and the fold assignment
    assert re.findall(r"^pair (\d): .*; equal: (\w+)$", out, re.MULTILINE) == [("1", "yes"), ("2", "yes")]
    assert "score check held" in out and "/" not in out


def _copy(repeat_dir: Path, target: Path) -> Path:
    target.mkdir()
    for item in repeat_dir.iterdir():
        (target / item.name).write_bytes(item.read_bytes())
    return target


def test_a_moved_forest_score_fails_the_legacy_comparison(base, compare, capsys, tmp_path):
    path, _, sets, _ = base
    copy = _copy(_repeat_dir(sets["legacy"], None), tmp_path / "legacy")
    surface = pd.read_parquet(copy / repeats.SURFACE)
    first = surface.index[(surface["model"] == "random_forest") & surface["score"].notna()][0]
    surface.loc[first, "score"] += 1e-9
    surface.to_parquet(copy / repeats.SURFACE, index=False)
    code, out = _compare_legacy(compare, path, copy, capsys)
    assert code == 1
    assert re.search(r"^score check oof_surface random_forest: .* differing rows 1 .*; FAILED$", out, re.MULTILINE)


def test_forest_metrics_beyond_the_bounds_are_explained_when_its_scores_held(base, compare, capsys, tmp_path):
    path, _, sets, _ = base
    copy = _copy(_repeat_dir(sets["legacy"], None), tmp_path / "legacy")
    doc = json.loads((copy / "oof_metrics.json").read_text())
    doc["models"]["random_forest"]["threshold_free"]["roc_auc"] += 5e-4  # beyond the 1e-4 bound
    (copy / "oof_metrics.json").write_text(json.dumps(doc))
    code, out = _compare_legacy(compare, path, copy, capsys)
    assert code == 0, out
    assert "score check held, forest differences beyond the bounds: 1" in out
    doc["models"]["logistic_regression"]["threshold_free"]["roc_auc"] += 1e-5  # strict: beyond rounding
    (copy / "oof_metrics.json").write_text(json.dumps(doc))
    assert _compare_legacy(compare, path, copy, capsys)[0] == 1


def _with_threads(doc: dict, threads: dict[str, object]) -> dict:
    changed = json.loads(json.dumps(doc))
    for model, value in threads.items():
        changed["models"][model]["params"][repeats.THREAD_PARAMS.get(model, "n_jobs")] = value
    return changed


def test_thread_parameters_set_by_a_repeat_are_listed_and_do_not_fail(base, compare, capsys, tmp_path):
    """Owner, 2026-11-26: with ``--repeat-b`` a differing thread parameter is "set by repeat"; nothing else is."""
    path, _, sets, _ = base
    repeat_dir = _repeat_dir(sets["legacy"], None)
    doc = json.loads((repeat_dir / "oof_metrics.json").read_text())
    assert doc["models"]["random_forest"]["params"]["n_jobs"] == 1
    assert repeats.THREAD_PATHS >= {f"models.{m}.params.n_jobs" for m in ("random_forest", "lightgbm", "xgboost")}
    paths_a = compare.run_paths(path) | {"oof_metrics": tmp_path / "a.json"}
    paths_a["oof_metrics"].write_text(json.dumps(_with_threads(doc, {"random_forest": 8})))
    code = compare.compare_runs(paths_a, repeats.comparison_paths(repeat_dir), thread_params=repeats.THREAD_PATHS)
    out = capsys.readouterr().out
    assert code == 0, out
    assert "thread parameters set by repeat: 1; " in out
    assert re.findall(r"^  set by repeat: (\S+)$", out, re.MULTILINE) == ["models.random_forest.params.n_jobs"]
    rf_n_jobs = ["models.random_forest.params.n_jobs"]
    threads = repeats.THREAD_PATHS
    found = compare.compare_documents(_with_threads(doc, {"random_forest": None}), doc, thread_params=threads)
    assert found.equal and found.set_by_repeat == rf_n_jobs  # another type is listed too
    assert not compare.compare_documents(_with_threads(doc, {"random_forest": 8}), doc).equal  # without --repeat-b
    # every other parameter stays strict: logistic regression's n_jobs, the forest's n_estimators
    other_model = _with_threads(doc, {"random_forest": 8, "logistic_regression": 4})
    other_param = _with_threads(doc, {"random_forest": 8})
    other_param["models"]["random_forest"]["params"]["n_estimators"] += 1
    for changed in (other_model, other_param):
        found = compare.compare_documents(changed, doc, thread_params=threads)
        assert not found.equal and found.set_by_repeat == rf_n_jobs


@pytest.mark.parametrize("head", [[], ["--config-a", "a.yaml", "--config-b", "b.yaml"]])
def test_the_comparison_takes_a_repeat_only_with_config_a_and_without_config_b(compare, head, tmp_path):
    with pytest.raises(SystemExit):
        compare.main([*head, "--repeat-b", str(tmp_path)])


# --------------------------------------------------------------------------- the summary and the bootstrap


@pytest.mark.parametrize(("set_name", "seed"), [("two", 3), ("two", 4)])
def test_the_bootstraps_point_estimates_are_the_repeats_figures(base, set_name, seed):
    _, _, sets, _ = base
    lines = repeat_summary.bootstrap_lines(repeat_summary.load_set(sets[set_name], repeats.SEEDED), seed)
    for model in MODELS:
        found = next(line for line in lines if line.startswith(f"  {model}: sites "))
        matched = re.search(r"point estimates match the report: (\d+) of (\d+)$", found)
        assert matched and matched[1] == matched[2] == "12", found
    written = json.loads((_repeat_dir(sets[set_name], seed) / repeat_summary.BOOTSTRAP_NAME).read_text())
    assert written["run_id"] == _json(sets[set_name], seed, "oof_metrics.json")["run_id"]
    assert set(written["models"]) == set(MODELS)


def test_the_site_table_holds_no_record_id_and_one_row_per_site_and_model(base):
    _, _, sets, _ = base
    sites = pd.read_parquet(_repeat_dir(sets["two"], 3) / repeats.SITES)
    assert "record_id" not in sites.columns and set(sites["model"]) == set(MODELS)
    sizes = sites.groupby("model").size()
    assert sizes.nunique() == 1 and sizes.iloc[0] > 0


def test_the_bootstrap_of_what_each_class_held_starts_from_the_field_maps_numbers(base):
    """Owner, 2026-11-26: with every site drawn once, the class bootstrap gives what the field map says each held."""
    _, cfg, sets, _ = base
    sites = pd.read_parquet(_repeat_dir(sets["two"], 3) / repeats.SITES)
    doc = _json(sets["two"], 3, "oof_metrics.json")
    for model in MODELS:
        own = sites[sites["model"] == model].reset_index(drop=True)
        once = np.ones((1, len(own)), dtype=np.int64)
        figures = site_bootstrap.class_figures(own, once, cfg.field_map.limits)
        plan = field_map.class_plan(field_map.read_curve(doc, model), cfg.field_map)
        # the artefact holds 6 decimals
        assert [f["point"] for f in figures] == pytest.approx([c.held for c in plan.classes], abs=1e-6)


def test_the_summary_command_prints_aggregates_only(base, capsys):
    path, cfg, sets, _ = base
    args = ["repeat-summary", "--config", str(path), "--set", str(sets["two"]), "--legacy", str(sets["legacy"])]
    args += ["--model-seed-only", str(sets["rf"]), "--pair", str(sets["one"]), "--bootstrap", "3", "--noise-band"]
    assert cli.main(args) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "repeat summary two: seeds 3, 4; models random_forest, logistic_regression; threshold 0.4"
    assert "pair one - two: 1 seed(s) in both, 1 in one only; same folds on every seed: yes" in lines
    assert any(line.startswith("cells by out-of-fold rule, two seed_4: record ") for line in lines)
    assert any(line.startswith("cells by out-of-fold rule, legacy legacy: record ") for line in lines)
    text = "\n".join(lines)
    assert str(cfg.root) not in text and "/" not in text.replace("2.5-97.5", "")
    band = json.loads((sets["two"] / repeat_summary.BAND_NAME).read_text())
    assert band["schema"] == field_map.NOISE_SCHEMA_2 and band["bootstrap_seed"] == 3
    assert all(set(e["band_source"]) <= {"seeds", "sites"} for e in band["models"].values())


@pytest.mark.parametrize("command", ["repeat-summary", "repeat"])
def test_the_aggregate_commands_log_no_path_at_info(base, caplog, command):
    """Owner, 2026-11-26: the config line names the workspace; for a command whose output is pasted back it is debug."""
    path, cfg, sets, _ = base
    tail = ["--set", str(sets["two"])] if command == "repeat-summary" else ["--seeds", "7", "--set-name", "quiet"]
    with caplog.at_level(logging.INFO, logger="landrelease"):
        assert cli.main([command, "--config", str(path), *tail]) == 0
    info = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert not any(str(cfg.root) in m or str(path.parent) in m or "/" in m for m in info), info
    task_logs = (cfg.path("repeats") / "quiet" / repeat_runner.LOGS).glob("*") if command == "repeat" else []
    assert not [log.name for log in task_logs if str(cfg.root) in log.read_text()]
    with caplog.at_level(logging.DEBUG, logger="landrelease"):
        cli.main(["repeat-summary", "--config", str(path), "--set", str(sets["two"]), "--verbose"])
    assert any("workspace root" in r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG)


def test_the_summary_command_refuses_a_set_of_another_mode(base):
    path, _, sets, _ = base
    assert cli.main(["repeat-summary", "--config", str(path), "--set", str(sets["legacy"])]) == 1


# --------------------------------------------------------------------------- fold balance


@pytest.mark.parametrize(("set_name", "seed"), [("two", 3), ("two", 4), ("legacy", None)])
def test_fold_balance_sums_to_the_totals(base, set_name, seed):
    _, cfg, sets, _ = base
    balance = _json(sets[set_name], seed, "fold_balance.json")
    rows = balance["folds"]
    totals = balance["totals"]
    assert len(rows) == cfg.evaluation.n_splits
    for key in ("rows", "positives", "sites"):
        assert sum(r[key] for r in rows) == totals[key], key
        assert sum(r[f"{key}_share"] for r in rows) == pytest.approx(1.0, abs=1e-6 * len(rows))  # 6 decimals each
    ground = sum(r["hazard_ground_km2"] for r in rows) + balance["unsampled_hazard_ground_km2"]
    assert ground == pytest.approx(totals["hazard_ground_km2"], rel=1e-9)
    assert totals["sites"] > 0 and totals["hazard_ground_km2"] > 0


def test_fold_balance_rows_and_positives_match_the_folds_file(base):
    _, _, sets, _ = base
    frame = pd.read_parquet(_repeat_dir(sets["two"], 4) / "folds.parquet")
    for row in _json(sets["two"], 4, "fold_balance.json")["folds"]:
        held = frame[frame["fold"] == row["fold"]]
        assert row["rows"] == len(held)
        assert row["positives"] == int((held[sampling.LABEL_COL] == 1).sum())


def test_fold_balance_counts_a_site_once_and_ground_by_group(tmp_path):
    frame = pd.DataFrame({"label": [1, 1, 1, 0, 1], "records": [["r1"], ["r1", "r2"], ["r3"], ["r9"], ["r4"]]})
    groups, row_folds = np.array([1, 1, 2, 3, 3]), np.array([0, 0, 1, 1, 1])
    ground = {1: 2e6, 2: 1e6, 3: 5e5, -1: 2.5e5}
    balance = repeats.fold_balance(frame, groups, row_folds, ground, (2, [0, 1]), "r")
    first, second = balance["folds"]
    assert (first["rows"], first["positives"], first["sites"], first["hazard_ground_km2"]) == (2, 2, 2, 2.0)
    assert (second["rows"], second["positives"], second["sites"], second["hazard_ground_km2"]) == (3, 2, 2, 1.5)
    assert balance["totals"] == {"rows": 5, "positives": 4, "sites": 4, "hazard_ground_km2": 3.75}
    assert balance["unsampled_hazard_ground_km2"] == 0.25


# --------------------------------------------------------------------------- the set record and its guards


def test_the_set_record_links_the_repeats_to_the_base_run(base):
    _, cfg, sets, sha_before = base
    record = _record(sets["two"])
    assert record["schema"] == repeat_runner.SET_SCHEMA
    assert record["mode"] == repeats.SEEDED and record["seeds"] == [3, 4]
    assert record["base_run_id"] == json.loads(cfg.path("metrics").read_text())["run_id"]
    assert record["samples_sha256"] == sha_before and record["samples_unchanged"] is True
    assert record["cell_cache"] == cell_features.cache_dir(cfg).name
    assert record["config_fingerprint"] == Pipeline(cfg).run_id.split("-")[0]
    assert [r["seed"] for r in record["repeats"]] == [3, 4]
    for entry in record["repeats"]:
        assert entry["run_id"] == _json(sets["two"], entry["seed"], "oof_metrics.json")["run_id"]
        assert entry["wall_s"] > 0
    assert record["models"] == MODELS and record["workers"] == 2


def test_a_set_leaves_the_samples_untouched(base):
    _, cfg, _, sha_before = base
    assert sha256(cfg.path("samples")) == sha_before


def test_every_subprocess_has_its_peak_memory_recorded(base):
    _, _, sets, _ = base
    tasks = _record(sets["two"])["tasks"]
    assert [t["task"] for t in tasks].count("fit") == 4 and [t["task"] for t in tasks].count("assemble") == 2
    assert all(t["peak_bytes"] > 10_000_000 and t["exit"] == 0 and t["wall_s"] > 0 for t in tasks)


def test_the_peak_summary_names_models_and_no_path(base):
    _, _, sets, _ = base
    lines = repeat_runner.peak_lines(_record(sets["two"])["tasks"])
    text = "\n".join(lines)
    for name in MODELS:
        pattern = rf"^peak memory fit {name}: largest [0-9.]+ GB, median [0-9.]+ GB over 2 subprocess"
        assert re.search(pattern, text, re.MULTILINE)
    assert re.search(r"^largest total of subprocesses running at once: [0-9.]+ GB", text, re.MULTILINE)
    assert "/" not in text and "\\" not in text


def test_model_seed_only_varies_the_forest_on_the_legacy_folds(base):
    _, _, sets, _ = base
    doc = _json(sets["rf"], 5, "oof_metrics.json")
    assert set(doc["models"]) == {"random_forest"}
    assert doc["models"]["random_forest"]["params"]["random_state"] == 5
    legacy, rf = (
        pd.read_parquet(_repeat_dir(sets[s], seed) / "folds.parquet") for s, seed in (("legacy", None), ("rf", 5))
    )
    assert np.array_equal(legacy["fold"].to_numpy(), rf["fold"].to_numpy())
    assert _record(sets["rf"])["models"] == ["random_forest"]


def test_an_existing_set_is_refused(base):
    path, *_ = base
    with pytest.raises(FileExistsError):
        repeat_runner.run_set(path, repeats.SEEDED, [3], workers=1, name="one")


def test_a_stale_cell_cache_is_refused_before_anything_runs(base, tmp_path):
    path, cfg, *_ = base
    d = yaml.safe_load(path.read_text())
    d["predict"]["grid_resolution_m"] = 1000  # other cells: no cache for them
    other = path.with_name("finer.yaml")
    other.write_text(yaml.safe_dump(d))
    with pytest.raises(FileNotFoundError, match="cell-feature cache"):
        repeat_runner.run_set(other, repeats.SEEDED, [3], workers=1, name="finer")
    assert not (cfg.path("repeats") / "finer").exists()


def test_a_changed_samples_file_is_refused_by_every_task(base):
    _, cfg, sets, _ = base
    set_dir = sets["one"]
    recorded = json.loads((set_dir / repeats.SHARED / repeats.PREPARED).read_text())
    assert recorded["samples_sha256"] == sha256(cfg.path("samples"))
    (set_dir / repeats.SHARED / repeats.PREPARED).write_text(json.dumps(recorded | {"samples_sha256": "0" * 64}))
    try:
        with pytest.raises(ValueError, match="samples"):
            repeats.require_samples(cfg, set_dir)
    finally:
        (set_dir / repeats.SHARED / repeats.PREPARED).write_text(json.dumps(recorded))


def test_a_repeat_config_sets_the_seeds_and_nothing_else(base):
    _, cfg, *_ = base
    seeded = repeats.repeat_config(cfg, repeats.SEEDED, 9, MODELS)
    assert (seeded.evaluation.fold_seed, seeded.models.seed) == (9, 9)
    legacy = repeats.repeat_config(cfg, repeats.LEGACY, None, MODELS)
    assert (legacy.evaluation.fold_seed, legacy.models.seed) == (None, None)
    only = repeats.repeat_config(cfg, repeats.MODEL_SEED_ONLY, 9, ["random_forest"])
    assert (only.evaluation.fold_seed, only.models.seed, only.models.enabled) == (None, 9, ["random_forest"])
    assert seeded.paths == cfg.paths and seeded.features == cfg.features and seeded.sampling == cfg.sampling


# --------------------------------------------------------------------------- the scheduler


def _task(label: str, code: str, after: tuple[str, ...] = ()) -> repeat_runner.Task:
    return repeat_runner.Task(label=label, task="probe", model=None, argv=[sys.executable, "-c", code], after=after)


def test_tasks_run_after_their_dependencies_and_at_most_workers_at_once(tmp_path):
    stamp = "import time, pathlib; pathlib.Path(r'{0}').write_text(str(time.time())); time.sleep(0.3)"
    tasks = [
        _task(name, stamp.format(tmp_path / name), after) for name, after in (("a", ()), ("b", ()), ("c", ("a", "b")))
    ]
    done = repeat_runner.run_tasks(tasks, workers=2, log_dir=tmp_path / "logs")
    assert [d.exit for d in done] == [0, 0, 0]
    started = {name: float((tmp_path / name).read_text()) for name in "abc"}
    assert started["c"] > max(started["a"], started["b"])
    by_label = {d.label: d for d in done}
    assert by_label["c"].started >= max(by_label["a"].ended, by_label["b"].ended)


def test_a_failed_task_stops_what_depends_on_it_and_starts_nothing_new(tmp_path):
    tasks = [_task("bad", "raise SystemExit(3)"), _task("after", "pass", ("bad",)), _task("later", "pass", ("bad",))]
    done = repeat_runner.run_tasks(tasks, workers=1, log_dir=tmp_path / "logs")
    assert [(d.label, d.exit) for d in done] == [("bad", 3)]


def test_the_largest_concurrent_total_adds_the_peaks_of_tasks_that_overlap():
    rows = [
        {"task": "fit", "model": "m", "started": 0.0, "ended": 2.0, "peak_bytes": 1e9, "wall_s": 2.0},
        {"task": "fit", "model": "m", "started": 1.0, "ended": 3.0, "peak_bytes": 2e9, "wall_s": 2.0},
        {"task": "fit", "model": "m", "started": 3.0, "ended": 4.0, "peak_bytes": 4e9, "wall_s": 1.0},
    ]
    assert repeat_runner.largest_concurrent(rows) == 4e9
    rows[2]["started"] = 2.5
    assert repeat_runner.largest_concurrent(rows) == 6e9


# --------------------------------------------------------------------------- the command line


@pytest.mark.parametrize(
    "args",
    [
        ["--legacy", "--seeds", "1,2"],  # legacy sets no seed
        [],  # seeded needs seeds
        ["--model-seed-only"],
        ["--seeds", "1,x"],
        ["--seeds", "1,1"],  # a seed twice
        ["--seeds", "1", "--workers", "0"],
        ["--seeds", "1", "--models", "fnn"],  # not enabled
    ],
)
def test_the_command_refuses_unusable_arguments(base, args):
    path, cfg, *_ = base
    try:
        code = cli.main(["repeat", "--config", str(path), *args, "--set-name", "refused"])
    except SystemExit as exc:
        code = exc.code
    assert code not in (0, None)
    assert not (cfg.path("repeats") / "refused").exists()


def test_the_command_runs_a_set_and_prints_counts_times_and_peaks_only(base, capsys):
    path, cfg, *_ = base
    assert cli.main(["repeat", "--config", str(path), "--seeds", "6", "--workers", "2", "--set-name", "cli"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("repeat set cli: mode seeded, 1 repeat(s), models random_forest, logistic_regression")
    assert "complete: yes; samples unchanged: yes" in lines[0]
    assert any(line.startswith("peak memory fit random_forest: ") for line in lines)
    assert not any("/" in line or str(cfg.root) in line for line in lines)
    assert (cfg.path("repeats") / "cli" / "seed_6" / "oof_metrics.json").is_file()

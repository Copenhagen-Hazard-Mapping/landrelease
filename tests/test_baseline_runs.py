# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 2 end to end: ``landrelease repeat --baseline`` and ``repeat-summary --baseline`` (synthetic only).

What is pinned here (plan section 5; owner, 2026-11-30): a baseline set uses the reference set's samples and splits
per seed; the population baseline's threshold row flags exactly as many cells as the forest's in the same seed,
over the same assessed cells, and its AUCs are the population's at the samples; a forest baseline fits the named
columns only and assesses the forest's cells; unusable arguments are refused before anything runs; the summary
prints the baseline's figures and the baseline minus the forest, and no path.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import _small_config_dict
from sklearn.metrics import average_precision_score, roc_auc_score

from landrelease import baselines, cell_features, cli, oof_metrics, repeat_runner, repeat_summary, repeats
from landrelease import features as F
from landrelease.config import load_config
from landrelease.pipeline import Pipeline

SEEDS = [3, 4]
#: The named forms (owner, 2026-12-07, item 3): one feature's rank, and the forest without named columns.
NAMED = ("rank:dist_border:asc", "rf_without:dist_border")


def _set_name(name: str) -> str:
    return "base_" + name.replace(":", "_").replace(",", "_")


def _config(root: Path) -> Path:
    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest", "logistic_regression"]
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    path = root / "configs" / "run.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(d))
    return path


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    logging.disable(logging.WARNING)
    try:
        path = _config(tmp_path_factory.mktemp("baselines"))
        cfg = load_config(path)
        pipe = Pipeline(cfg)
        pipe.generate_synthetic()
        pipe.run_all()
        cell_features.build(cfg)
        models = repeat_runner.run_set(path, repeats.SEEDED, SEEDS, workers=2, name="models")
        sets = {"models": models}
        for name in (*baselines.NAMES, *NAMED):
            reference = models if baselines.needs_reference(name) else None
            choice = baselines.Choice(name, reference)
            sets[name] = repeat_runner.run_set(path, repeats.SEEDED, SEEDS, 2, _set_name(name), None, choice)
        return path, cfg, sets
    finally:
        logging.disable(logging.NOTSET)


def _doc(set_dir: Path, seed: int) -> dict:
    return json.loads((set_dir / repeats.repeat_dir_name(seed) / "oof_metrics.json").read_text())


def _rows(doc: dict, model: str) -> dict:
    return {r["row"] if r["row"] == "threshold" else r["area_budget"]: r for r in doc["models"][model]["table"]}


def _folds(set_dir: Path, seed: int) -> pd.DataFrame:
    frame = pd.read_parquet(set_dir / repeats.repeat_dir_name(seed) / "folds.parquet", columns=["sample_id", "fold"])
    return frame.sort_values("sample_id").reset_index(drop=True)


# --------------------------------------------------------------------------- every baseline


@pytest.mark.parametrize("name", (*baselines.NAMES, *NAMED))
def test_a_baseline_set_is_complete_and_splits_as_the_models_did(runs, name):
    _, _, sets = runs
    record = json.loads((sets[name] / repeat_runner.SET_NAME).read_text())
    assert record["complete"] and record["samples_unchanged"]
    assert record["baseline"] == name
    assert record["models"] == [baselines.model_key(name)]
    assert record["reference"] == ("models" if baselines.needs_reference(name) else None)
    for seed in SEEDS:
        pd.testing.assert_frame_equal(_folds(sets[name], seed), _folds(sets["models"], seed))
        assert not (sets[name] / repeats.repeat_dir_name(seed) / repeats.PARTS).exists()


@pytest.mark.parametrize("name", (*baselines.NAMES, *NAMED))
def test_a_baseline_assesses_the_forests_cells(runs, name):
    """Every area budget flags as many cells as the forest's, so both are measured on the same assessed area."""
    _, _, sets = runs
    key = baselines.model_key(name)
    for seed in SEEDS:
        ours, forest = _rows(_doc(sets[name], seed), key), _rows(_doc(sets["models"], seed), baselines.FOREST)
        assert [ours[b]["n_flagged"] for b in oof_metrics.BUDGETS] == [
            forest[b]["n_flagged"] for b in oof_metrics.BUDGETS
        ]


# --------------------------------------------------------------------------- population alone


def test_the_population_baseline_flags_the_forests_count_at_the_threshold_row(runs):
    _, _, sets = runs
    for seed in SEEDS:
        doc = _doc(sets[baselines.POPULATION_RANK], seed)
        ours = _rows(doc, baselines.POPULATION_RANK)["threshold"]
        forest = _rows(_doc(sets["models"], seed), baselines.FOREST)["threshold"]
        assert ours["n_flagged"] == forest["n_flagged"]
        at = doc["models"][baselines.POPULATION_RANK]["threshold_row_at"]
        assert at == {"area": baselines.AT_FOREST_AREA, "reference_set": "models", "seed": seed}


def test_the_population_baselines_aucs_are_the_populations_at_the_samples(runs):
    _, cfg, sets = runs
    population = F.load_features(cfg).set_index("sample_id")[baselines.POPULATION]
    for seed in SEEDS:
        held = pd.read_parquet(
            sets[baselines.POPULATION_RANK] / repeats.repeat_dir_name(seed) / "oof_predictions.parquet"
        )
        value = population.loc[held["sample_id"]].to_numpy(dtype="float64")
        value = np.where(np.isnan(value), np.nanmin(value) - 1, value)
        figures = _doc(sets[baselines.POPULATION_RANK], seed)["models"][baselines.POPULATION_RANK]["threshold_free"]
        # the artefact holds 6 decimals: half a unit of the sixth
        assert figures["roc_auc"] == pytest.approx(roc_auc_score(held["label"], value), abs=repeat_summary.MATCH)
        assert figures["pr_auc"] == pytest.approx(
            average_precision_score(held["label"], value), abs=repeat_summary.MATCH
        )


def test_the_population_baseline_carries_its_tie_expected_capture(runs):
    _, _, sets = runs
    for seed in SEEDS:
        entry = _doc(sets[baselines.POPULATION_RANK], seed)["models"][baselines.POPULATION_RANK]
        expected = entry["tie_expected_capture"]
        assert len(expected) == len(oof_metrics.BUDGETS)
        assert all(v is None or 0.0 <= v <= 1.0 for v in expected)
        assert entry["params"] == {}


def test_the_population_baselines_tie_order_depends_on_the_seed_only(runs, tmp_path):
    path, _, sets = runs
    choice = baselines.Choice(baselines.POPULATION_RANK, sets["models"])
    again = repeat_runner.run_set(path, repeats.SEEDED, [3], 1, "population_again", None, choice)
    first = _doc(sets[baselines.POPULATION_RANK], 3)["models"][baselines.POPULATION_RANK]["table"]
    assert _doc(again, 3)["models"][baselines.POPULATION_RANK]["table"] == first


# --------------------------------------------------------------------------- the forest on a subset


@pytest.mark.parametrize("name", list(baselines.SUBSETS))
def test_a_forest_baseline_fits_the_named_columns_on_one_thread(runs, name):
    _, cfg, sets = runs
    entry = _doc(sets[name], SEEDS[0])["models"][baselines.FOREST]
    assert entry["columns"] == baselines.subset_columns(cfg, name, cfg.features.feature_set)
    assert entry["params"]["n_jobs"] == 1


def test_the_forest_without_population_and_roads_keeps_every_other_column(runs):
    _, cfg, sets = runs
    full = F.feature_spec(cfg, cfg.features.feature_set).columns
    entry = _doc(sets["rf_without_population_roads"], SEEDS[0])["models"][baselines.FOREST]
    assert entry["columns"] == [c for c in full if c not in {"population", "dist_roads"}]


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    "args",
    [
        ["--seeds", "3", "--baseline", "population_rank"],  # no --reference
        ["--seeds", "3", "--baseline", "rf_population", "--reference", "REF"],  # --reference for a forest baseline
        ["--seeds", "3", "--baseline", "rf_everything"],
        ["--seeds", "3,99", "--baseline", "population_rank", "--reference", "REF"],  # the reference lacks seed 99
        ["--legacy", "--baseline", "rf_population"],
        ["--seeds", "3", "--baseline", "rf_population", "--models", "random_forest"],
        ["--seeds", "3", "--reference", "REF"],  # --reference without --baseline
        ["--seeds", "3", "--baseline", "population_rank", "--reference", "BASE"],  # a baseline set as reference
    ],
)
def test_the_command_refuses_unusable_baseline_arguments(runs, args):
    path, cfg, sets = runs
    swap = {"REF": str(sets["models"]), "BASE": str(sets["rf_population"])}
    args = [swap.get(a, a) for a in args]
    assert cli.main(["repeat", "--config", str(path), *args, "--set-name", "refused"]) == 1
    assert not (cfg.path("repeats") / "refused").exists()


def test_the_parser_names_every_baseline():
    assert cli.BASELINE_NAMES == ", ".join(baselines.NAMES)


# --------------------------------------------------------------------------- the summary


def test_the_summary_prints_each_baseline_and_its_difference_from_the_forest(runs, capsys):
    path, cfg, sets = runs
    argv = ["repeat-summary", "--config", str(path), "--set", str(sets["models"])]
    for name in baselines.NAMES:
        argv += ["--baseline", str(sets[name])]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    for name in baselines.NAMES:
        assert any(line.startswith(f"baseline {name}, set base_{name}: 2 repeat(s)") for line in lines)
        assert f"pair base_{name} - models: 2 seed(s) in both, 0 in one only; same folds on every seed: yes" in lines
    assert "  model population_rank - random_forest" in lines
    assert any(line.startswith("  tie-expected capture (no seed), mean over the repeats: 1 % ") for line in lines)
    assert not any("/" in line or str(cfg.root) in line for line in lines)


def test_the_summary_refuses_a_baseline_set_in_the_place_of_the_models(runs):
    _, _, sets = runs
    with pytest.raises(ValueError, match="baseline set"):
        repeat_summary.summary(repeat_summary.Request(sets["rf_population"]))
    with pytest.raises(ValueError, match="baseline set"):
        repeat_summary.summary(repeat_summary.Request(sets["models"], pairs=(sets["rf_population"],)))
    with pytest.raises(ValueError, match="no baseline set"):
        repeat_summary.summary(repeat_summary.Request(sets["models"], baselines=(sets["models"],)))


# --------------------------------------------------------------------------- the named forms (owner, 2026-12-07)


def test_a_rank_baseline_flags_the_forests_count_and_ranks_nearest_first(runs):
    _, cfg, sets = runs
    name, key = "rank:dist_border:asc", "rank_dist_border_asc"
    distance = F.load_features(cfg).set_index("sample_id")["dist_border"]
    for seed in SEEDS:
        doc = _doc(sets[name], seed)
        forest = _rows(_doc(sets["models"], seed), baselines.FOREST)["threshold"]
        assert _rows(doc, key)["threshold"]["n_flagged"] == forest["n_flagged"]
        assert doc["models"][key]["threshold_row_at"]["reference_set"] == "models"
        held = pd.read_parquet(sets[name] / repeats.repeat_dir_name(seed) / "oof_predictions.parquet")
        value = -distance.loc[held["sample_id"]].to_numpy(dtype="float64")  # nearest first: the smallest scores top
        value = np.where(np.isnan(value), np.nanmin(value) - 1, value)
        figures = doc["models"][key]["threshold_free"]
        assert figures["roc_auc"] == pytest.approx(roc_auc_score(held["label"], value), abs=repeat_summary.MATCH)


def test_the_forest_without_a_named_column_keeps_every_other(runs):
    _, cfg, sets = runs
    full = F.feature_spec(cfg, cfg.features.feature_set).columns
    entry = _doc(sets["rf_without:dist_border"], SEEDS[0])["models"][baselines.FOREST]
    assert entry["columns"] == [c for c in full if c != "dist_border"]


def test_the_summary_pairs_the_named_baselines_with_the_forest(runs, capsys):
    path, _, sets = runs
    argv = ["repeat-summary", "--config", str(path), "--set", str(sets["models"])]
    for name in NAMED:
        argv += ["--baseline", str(sets[name])]
    assert cli.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    for name in NAMED:
        assert any(line.startswith(f"baseline {name}, set {_set_name(name)}: 2 repeat(s)") for line in lines)
        pair = f"pair {_set_name(name)} - models: 2 seed(s) in both, 0 in one only; same folds on every seed: yes"
        assert pair in lines
    assert "  model rank_dist_border_asc - random_forest" in lines
    assert any("dist_border at the samples" in line for line in lines)


@pytest.mark.parametrize("name", ["rank:dist_border:up", "rf_without:dist_nowhere"])
def test_the_command_refuses_a_malformed_or_unknown_named_baseline(runs, name):
    path, cfg, sets = runs
    args = ["--seeds", "3", "--baseline", name, "--set-name", "refused_named"]
    if name.startswith("rank:"):
        args += ["--reference", str(sets["models"])]
    assert cli.main(["repeat", "--config", str(path), *args]) == 1
    assert not (cfg.path("repeats") / "refused_named").exists()


def test_the_parser_names_the_named_forms():
    assert cli.BASELINE_FORMS == baselines.FORMS


# --------------------------------------------------------------------------- nearest_positive (owner, 2026-12-09)


def test_nearest_positive_flags_the_forests_count_and_takes_the_distance_at_the_samples(runs):
    _, _, sets = runs
    key = baselines.NEAREST_POSITIVE
    for seed in SEEDS:
        doc = _doc(sets[key], seed)
        forest = _rows(_doc(sets["models"], seed), baselines.FOREST)["threshold"]
        assert _rows(doc, key)["threshold"]["n_flagged"] == forest["n_flagged"]
        entry = doc["models"][key]
        assert entry["threshold_row_at"]["reference_set"] == "models"
        assert entry["tie_expected_capture"] == [None] * len(oof_metrics.BUDGETS)
        held = pd.read_parquet(sets[key] / repeats.repeat_dir_name(seed) / "oof_predictions.parquet")
        assert ((held["probability"] > 0) & (held["probability"] <= 1)).all()


def test_the_summary_says_what_nearest_positive_ranks_by(runs, capsys):
    path, _, sets = runs
    argv = ["repeat-summary", "--config", str(path), "--set", str(sets["models"])]
    assert cli.main([*argv, "--baseline", str(sets[baselines.NEAREST_POSITIVE])]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any("distance to the nearest training positive record (nearest first)" in line for line in lines)
    assert "  model nearest_positive - random_forest" in lines
    assert not any("tie-expected" in line for line in lines)

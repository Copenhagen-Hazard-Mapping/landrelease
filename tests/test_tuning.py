# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 3, one study of the nested search: its inputs, its inner objective and its outer score (synthetic).

Written before :mod:`landrelease.tuning_prepare` and :mod:`landrelease.tuning`. Pinned (plan sections 6.0, 6.1):

- the prepared cell samples: the inner area is the cells of the other outer folds, its ground without the ground of
  the held-out fold's groups; every cell with ground is kept; the features are the cache's;
- **no leakage**: poisoning every outer-test row (labels flipped, features at extremes) and every held-out cell leaves
  every inner objective value identical;
- the group cap is checked on every outer training set before anything is trained, and names the pair and counts;
- a study is reproducible, its trial 0 is the current defaults, and its outer score is computed on the held-out fold;
- the model choice uses inner values only; a third model with a toy space runs through the harness unchanged.

Added 2026-12-02 after the pilot (owner): ``inner="regions"`` makes the inner folds whole grid regions of the outer
training rows, in the outer split's seeded balanced assignment, and the inner objective the mean over inner folds of
each fold's capture; ``"blocks"`` (the default) keeps the first pilot's folds and its pooled objective. A fold whose
cells hold no hazard ground is left out of the mean and counted; the poisoning test holds for both designs.

Added 2026-12-03 after the second pilots (owner): ``inner_repeats`` N makes the inner objective the mean over N
seeded inner assignments, k = 0 .. N-1, k = 0 the single assignment's ``SeedSequence([s, o])``; every trial of a
study uses the same N, so trials stay paired, and N = 1 is the single assignment exactly. The pilot's other
assignments are N each, disjoint from the objective's and from each other, so for N = 1 they are k = 1 .. n as
before. ``group_shares`` gives each outer fold's training rows, largest group and share.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.distributions import FloatDistribution
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

from landrelease import cell_features as CF
from landrelease import cell_sample as CS
from landrelease import folds as F
from landrelease import outer_regions as OR
from landrelease import tuning as T
from landrelease import tuning_prepare as TP
from landrelease import tuning_spaces as TS
from landrelease.sampling import LABEL_COL

SEED, BACKGROUND = 42, 30
PAIRS = [(SEED, 0), (SEED, 1)]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("tuning")
    path, cfg = build_run(root)
    set_dir = root / "tuning_set"
    settings = TP.Settings(km=KM, n_folds=N_OUTER, outer_seed=OUTER_SEED, background=BACKGROUND)
    TP.prepare(cfg, set_dir, PAIRS, settings)
    return path, cfg, set_dir


def _inputs(prepared, model="random_forest", fold=0, inner=None, inner_repeats=None):
    path, _, set_dir = prepared
    options = {} if inner is None else {"inner": inner}
    options |= {} if inner_repeats is None else {"inner_repeats": inner_repeats}
    return T.load_inputs(path, set_dir, SEED, fold, model, **options)


# --------------------------------------------------------------------------- the prepared samples


@pytest.mark.parametrize("fold", [0, 1])
def test_the_inner_area_is_the_other_folds_and_the_outer_area_the_held_out_one(prepared, fold):
    _, _, set_dir = prepared
    split = OR.OuterSplit.read(set_dir / TP.SHARED / TP.SPLIT)
    inner, _ = TP.read_sample(set_dir, TP.INNER, SEED, fold)
    outer, _ = TP.read_sample(set_dir, TP.OUTER, SEED, fold)
    assert (split.fold_of(inner.group) != fold).all()
    assert (split.fold_of(outer.group) == fold).all()
    assert not set(inner.cell.tolist()) & set(outer.cell.tolist())


@pytest.mark.parametrize("fold", [0, 1])
def test_every_ground_cell_is_kept_and_the_held_out_ground_is_left_out(prepared, fold):
    _, _, set_dir = prepared
    cells = pd.read_parquet(set_dir / TP.SHARED / TP.CELLS)
    ground = pd.read_parquet(set_dir / TP.SHARED / TP.GROUND)
    split = OR.OuterSplit.read(set_dir / TP.SHARED / TP.SPLIT)
    area = cells[cells["usable"] & (cells["fold"] != fold) & (cells["fold"] != OR.NO_FOLD)]
    kept = ground[ground["cell"].isin(area["cell"]) & (split.fold_of(ground["group"].to_numpy()) != fold)]
    inner, _ = TP.read_sample(set_dir, TP.INNER, SEED, fold)
    assert set(kept.loc[kept["area_m2"] > 0, "cell"]) <= set(inner.cell.tolist())
    assert inner.ground.sum() == pytest.approx(kept["area_m2"].sum())
    assert inner.n_area == len(area)


def test_the_sample_features_are_the_caches(prepared):
    _, cfg, set_dir = prepared
    inner, X = TP.read_sample(set_dir, TP.INNER, SEED, 0)
    feats = CF.load(cfg)[1]
    expected = feats.iloc[inner.cell].reset_index(drop=True)
    pd.testing.assert_frame_equal(X[expected.columns].reset_index(drop=True), expected)


def test_the_prepared_record_names_the_ground_and_the_largest_group(prepared):
    _, _, set_dir = prepared
    record = json.loads((set_dir / TP.SHARED / TP.PREPARED).read_text())
    assert record["ground_union"] in {"positive", "targets"}
    assert record["largest_group_fold"]["by_rows"] in range(N_OUTER)
    assert record["largest_group_fold"]["by_ground"] in range(N_OUTER)
    assert record["pairs"] == [list(p) for p in PAIRS]


# --------------------------------------------------------------------------- the inner objective


def _poisoned(inputs: T.Inputs) -> T.Inputs:
    clean = inputs.rows.clean.copy()
    held = inputs.outer_test
    clean.loc[clean.index[held], LABEL_COL] = 1 - clean.loc[clean.index[held], LABEL_COL]
    numeric = [c for c in inputs.rows.spec.numeric]
    clean.loc[clean.index[held], numeric] = 1e9
    rows = dataclasses.replace(inputs.rows, clean=clean)
    outer_X = inputs.outer_X.copy()
    outer_X[numeric] = -1e9
    return dataclasses.replace(inputs, rows=rows, outer_X=outer_X)


@pytest.mark.parametrize("model, inner", [("random_forest", "blocks"), ("lightgbm", "blocks"), ("lightgbm", "regions")])
def test_no_outer_test_row_or_cell_reaches_the_inner_objective(prepared, model, inner):
    inputs = _inputs(prepared, model, inner=inner)
    params = TS.to_params(model, TS.trial_zero(inputs.cfg, model))
    clean = T.evaluate(inputs, params, T.inner_seed(SEED, 0))
    dirty = T.evaluate(_poisoned(inputs), params, T.inner_seed(SEED, 0))
    assert dirty.value == clean.value
    assert dirty.captures == clean.captures
    assert dirty.pr_auc == clean.pr_auc


def test_the_inner_folds_split_the_outer_training_rows_only(prepared):
    inputs = _inputs(prepared)
    folds = T.inner_folds(inputs, T.inner_seed(SEED, 0))
    outer_test = set(inputs.outer_test.tolist())
    for fold in folds:
        assert not (set(fold.train.tolist()) | set(fold.test.tolist())) & outer_test
    tested = np.concatenate([f.test for f in folds])
    assert len(np.unique(tested)) == len(tested)


def test_the_inner_design_defaults_to_blocks_and_regions_are_the_outer_splits(prepared):
    blocks, regions = _inputs(prepared), _inputs(prepared, inner="regions")
    assert blocks.inner_design == "blocks" and regions.inner_design == "regions"
    split = OR.OuterSplit.read(prepared[2] / TP.SHARED / TP.SPLIT)
    expected = split.region_of_group.reindex(regions.rows.groups).to_numpy()
    assert np.array_equal(regions.region, expected)
    with pytest.raises(ValueError, match="inner"):
        _inputs(prepared, inner="cells")


def test_region_inner_folds_hold_whole_regions_in_the_seeded_balanced_assignment(prepared):
    inputs = _inputs(prepared, inner="regions")
    seed = T.inner_seed(SEED, 0)
    folds = T.inner_folds(inputs, seed)
    sub = inputs.outer_train
    n_splits = max(2, min(int(inputs.cfg.evaluation.n_splits), len(np.unique(inputs.region[sub]))))
    assignment = F.seeded_group_folds(inputs.region[sub], n_splits, seed)
    assert len(folds) >= 2
    outer_test = set(inputs.outer_test.tolist())
    for fold in folds:
        assert set(np.unique(inputs.region[fold.test])).isdisjoint(np.unique(inputs.region[fold.train]))
        assert np.array_equal(np.sort(fold.test), np.sort(sub[assignment == fold.number]))
        assert not (set(fold.train.tolist()) | set(fold.test.tolist())) & outer_test


def _toy_sample():
    ground = np.array([1.0, 0, 0, 0, 2.0, 0, 0, 0])
    return CS.CellSample(np.arange(8), np.arange(8), np.ones(8), ground, 8.0)


def test_blocks_pool_the_inner_cells_and_regions_average_the_folds():
    sample = _toy_sample()
    scores = np.array([0.9, 0.1, 0.2, 0.8, 0.3, np.nan, 0.5, 0.4])
    held = np.array([0, 0, 0, 1, 1, -1, 2, 2])  # cell 5 unscored; fold 2 holds no ground
    scored = held >= 0
    pooled = CS.capture(scores[scored], sample.subset(scored))
    assert T.inner_objective(scores, held, sample, "blocks") == (CS.objective(pooled), pooled, 1)
    per_fold = [CS.capture(scores[held == f], sample.subset(held == f)) for f in (0, 1)]
    captures = [float(np.mean(c)) for c in zip(*per_fold, strict=True)]
    value, got, empty = T.inner_objective(scores, held, sample, "regions")
    assert got == pytest.approx(captures) and empty == 1
    assert value == pytest.approx(np.mean([CS.objective(c) for c in per_fold]))


def test_an_inner_area_without_scored_ground_has_no_objective():
    sample = _toy_sample()
    held = np.array([-1, 0, 0, 0, -1, 0, 1, 1])
    scores = np.where(held >= 0, 0.5, np.nan)
    for design in ("blocks", "regions"):
        value, _, empty = T.inner_objective(scores, held, sample, design)
        assert value is None and empty == 2


def test_the_region_objective_is_reproducible_and_counts_its_folds(prepared):
    inputs = _inputs(prepared, "lightgbm", inner="regions")
    params = TS.to_params("lightgbm", TS.trial_zero(inputs.cfg, "lightgbm"))
    a = T.evaluate(inputs, params, T.inner_seed(SEED, 0))
    b = T.evaluate(inputs, params, T.inner_seed(SEED, 0))
    assert (a.value, a.captures, a.n_without_ground) == (b.value, b.captures, b.n_without_ground)
    assert 0.0 <= a.value <= 1.0 and 0 <= a.n_without_ground < a.n_folds
    assert len(T.pilot_spread(inputs, 2)) == 2


def test_the_inner_objective_is_reproducible(prepared):
    inputs = _inputs(prepared)
    params = TS.to_params("random_forest", TS.trial_zero(inputs.cfg, "random_forest"))
    a = T.evaluate(inputs, params, T.inner_seed(SEED, 0))
    b = T.evaluate(inputs, params, T.inner_seed(SEED, 0))
    assert (a.value, a.captures, a.pr_auc) == (b.value, b.captures, b.pr_auc)
    assert 0.0 <= a.value <= 1.0


# --------------------------------------------------------------------------- repeated inner assignments


def _defaults(inputs):
    return TS.to_params(inputs.model, TS.trial_zero(inputs.cfg, inputs.model))


def test_one_inner_repeat_is_the_single_assignment(prepared):
    inputs = _inputs(prepared, "lightgbm", inner="regions")
    assert inputs.inner_repeats == 1
    assert T.assignment_seeds(inputs) == [T.inner_seed(SEED, 0)]
    single = T.evaluate(inputs, _defaults(inputs), T.inner_seed(SEED, 0))
    scored = T.score(inputs, _defaults(inputs))
    assert (scored.value, scored.captures, scored.pr_auc) == (single.value, single.captures, single.pr_auc)
    assert scored.values == [single.value] and scored.n_folds == single.n_folds


@pytest.mark.parametrize("inner", ["regions", "blocks"])
def test_repeats_average_the_objective_over_their_seeded_assignments(prepared, inner):
    inputs = _inputs(prepared, "lightgbm", inner=inner, inner_repeats=3)
    seeds = T.assignment_seeds(inputs)
    assert seeds == [T.inner_seed(SEED, 0)] + [T.inner_seed(SEED, 0, k) for k in (1, 2)]
    runs = [T.evaluate(inputs, _defaults(inputs), s) for s in seeds]
    scored = T.score(inputs, _defaults(inputs))
    assert scored.values == [r.value for r in runs]
    assert scored.value == pytest.approx(np.mean([r.value for r in runs]), abs=1e-12)
    for b, capture in enumerate(scored.captures):
        assert capture == pytest.approx(np.mean([r.captures[b] for r in runs]), abs=1e-12)
    assert scored.n_folds == min(r.n_folds for r in runs)
    assert scored.n_without_ground == max(r.n_without_ground for r in runs)


def test_the_pilot_spread_with_repeats_uses_disjoint_sets_of_assignments(prepared):
    inputs = _inputs(prepared, "lightgbm", inner="regions", inner_repeats=2)
    assert T.assignment_seeds(inputs, first=2) == [T.inner_seed(SEED, 0, k) for k in (2, 3)]
    spread = T.pilot_spread(inputs, 2)
    for value, ks in zip(spread, [(2, 3), (4, 5)], strict=True):
        runs = [T.evaluate(inputs, _defaults(inputs), T.inner_seed(SEED, 0, k)).value for k in ks]
        assert value == pytest.approx(np.mean(runs), abs=1e-12)
    single = _inputs(prepared, "lightgbm", inner="regions")
    expected = [T.evaluate(single, _defaults(single), T.inner_seed(SEED, 0, k)).value for k in (1, 2)]
    assert T.pilot_spread(single, 2) == expected


def test_a_study_with_repeats_pairs_every_trial_on_the_same_assignments(prepared, tmp_path):
    inputs = _inputs(prepared, "lightgbm", inner="regions", inner_repeats=2)
    result = T.run_study(inputs, 2, tmp_path / "r.log", model_index=1)
    assert result["inner_repeats"] == 2
    zero = T.score(inputs, _defaults(inputs))
    assert result["trials"][0]["inner_values"] == zero.values and result["trials"][0]["value"] == zero.value
    for trial in result["trials"]:
        assert len(trial["inner_values"]) == 2
        assert trial["value"] == pytest.approx(np.mean(trial["inner_values"]), abs=1e-12)


@pytest.mark.parametrize("bad", [0, -1])
def test_fewer_than_one_inner_repeat_is_refused(prepared, bad):
    with pytest.raises(ValueError, match="inner repeats"):
        _inputs(prepared, inner_repeats=bad)


# --------------------------------------------------------------------------- the group cap


def test_the_cap_passes_the_synthetic_split_and_names_a_failing_pair():
    groups = np.array([1] * 30 + list(range(2, 72)))
    fold = np.array([0] * 50 + [1] * 50)
    failures = T.cap_failures(groups, fold, [0, 1])
    assert len(failures) == 1
    assert "outer fold 1" in failures[0] and "30 of 50 rows" in failures[0]


def test_the_group_shares_name_each_outer_folds_counts_and_the_largest_groups_fold():
    groups = np.array([1] * 30 + list(range(2, 72)))
    fold = np.array([0] * 50 + [1] * 50)
    shares = T.group_shares(groups, fold, [0, 1])
    assert shares["folds"] == [
        {"fold": 0, "training_rows": 50, "largest_group_rows": 1, "share": 0.02},
        {"fold": 1, "training_rows": 50, "largest_group_rows": 30, "share": 0.6},
    ]
    assert shares["largest_group_fold"] == 0


def test_the_synthetic_split_passes_the_cap(prepared):
    inputs = _inputs(prepared)
    split = OR.OuterSplit.read(prepared[2] / TP.SHARED / TP.SPLIT)
    assert T.cap_failures(inputs.rows.groups, split.fold_of(inputs.rows.groups), range(N_OUTER)) == []


# --------------------------------------------------------------------------- a study


def test_a_study_is_reproducible_and_its_trial_zero_is_the_defaults(prepared, tmp_path):
    inputs = _inputs(prepared, "lightgbm")
    a = T.run_study(inputs, 3, tmp_path / "a.log", model_index=1)
    b = T.run_study(inputs, 3, tmp_path / "b.log", model_index=1)
    assert [t["value"] for t in a["trials"]] == [t["value"] for t in b["trials"]]
    untimed = [{k: v for k, v in r["best"].items() if k != "seconds"} for r in (a, b)]
    assert untimed[0] == untimed[1]
    zero = TS.trial_zero(inputs.cfg, "lightgbm")
    assert a["trials"][0]["values"] == zero
    defaults = T.evaluate(inputs, TS.to_params("lightgbm", zero), T.inner_seed(SEED, 0))
    assert a["trials"][0]["value"] == defaults.value


def test_a_study_scores_the_held_out_fold_for_the_defaults_and_the_best(prepared, tmp_path):
    inputs = _inputs(prepared)
    result = T.run_study(inputs, 2, tmp_path / "s.log", model_index=0)
    for side in ("defaults", "best"):
        outer = result["outer"][side]
        assert 0.0 <= outer["objective"] <= 1.0
        assert len(outer["captures"]) == 4
        assert {"pr_auc", "roc_auc", "pod", "far_rate", "n_test_rows"} <= set(outer)
        assert outer["n_test_rows"] == len(inputs.outer_test)
    assert all(isinstance(t["n_inner_folds_without_ground"], int) for t in result["trials"])
    assert result["inner_design"] == "blocks"
    assert result["seed"] == SEED and result["fold"] == 0 and result["model"] == "random_forest"


def test_the_pilot_spread_uses_other_inner_assignments(prepared):
    inputs = _inputs(prepared)
    values = T.pilot_spread(inputs, 3)
    assert len(values) == 3
    seeds = [T.inner_seed(SEED, 0, k) for k in (1, 2, 3)]
    assert len(set(seeds)) == 3 and T.inner_seed(SEED, 0) not in seeds


def test_a_third_model_runs_through_the_harness_with_a_toy_space(prepared, tmp_path, monkeypatch):
    monkeypatch.setitem(TS.DISTRIBUTIONS, "logistic_regression", {"C": FloatDistribution(0.01, 100.0, log=True)})
    monkeypatch.setitem(TS.SPACES, "logistic_regression", TS._space("logistic_regression"))
    inputs = _inputs(prepared, "logistic_regression")
    result = T.run_study(inputs, 2, tmp_path / "lr.log", model_index=2)
    assert result["trials"][0]["values"] == {"C": 1.0}
    assert len(result["trials"]) == 2


# --------------------------------------------------------------------------- the choice between models


def test_the_model_choice_uses_inner_values_only():
    def study(model, inner, pr_auc, outer):
        return {
            "model": model,
            "best": {"value": inner, "pr_auc": pr_auc},
            "outer": {"best": {"objective": outer}},
        }

    assert T.choose([study("random_forest", 0.30, 0.5, 0.9), study("lightgbm", 0.31, 0.4, 0.1)]) == "lightgbm"
    assert T.choose([study("random_forest", 0.30, 0.5, 0.1), study("lightgbm", 0.30, 0.6, 0.9)]) == "lightgbm"
    assert T.choose([study("lightgbm", 0.30, 0.5, 0.9), study("random_forest", 0.30, 0.5, 0.1)]) == "random_forest"


def test_optuna_logs_quietly():
    T.quiet_optuna()
    assert optuna.logging.get_verbosity() == optuna.logging.WARNING

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from landrelease.evaluation import (
    RISK_LEVELS,
    as_ranking,
    blocked_holdout,
    clf_metrics,
    confusion_counts,
    dataset_masks,
    gate_metrics,
    impurity_importance,
    metrics_from_counts,
    permutation_importance,
    points_in_bounds,
    risk_distribution,
    risk_level_names,
    risk_levels,
    spatial_block_labels,
    spatial_cross_validate,
    strategy_matrix,
    study_area_evaluation,
    variance_inflation_factors,
    wilson_interval,
)
from landrelease.features import FeatureSpec
from landrelease.models import Model, build_preprocessor


def _labelled_frame(n=400, seed=0):
    """A synthetic feature table shaped like the real one, with a learnable spatial signal."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10000, size=n)
    y_coord = rng.uniform(0, 10000, size=n)
    signal = np.sin(x / 1500) + np.cos(y_coord / 1500)
    label = (signal > 0).astype(int)
    source = np.where(
        label == 1,
        "positive",
        rng.choice(["random", "hard_50", "hard_500", "hard_5000"], size=n),
    )
    kind = np.where(label == 1, "positive", np.where(source == "random", "random", "hard"))
    return pd.DataFrame(
        {
            "label": label,
            "source": source,
            "kind": kind,
            "x": x,
            "y": y_coord,
            "f1": signal + rng.normal(0, 0.3, size=n),
            "f2": rng.normal(size=n),
        }
    )


def _factory():
    spec = FeatureSpec(numeric=["f1", "f2"])
    return lambda: Model(
        name="random_forest",
        estimator=RandomForestClassifier(n_estimators=40, random_state=0),
        spec=spec,
        preprocessor=build_preprocessor(spec, scale=False),
    )


# --------------------------------------------------------------------------- metrics


def test_clf_metrics_basic():
    m = clf_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.8, 0.9])
    assert 0.0 <= m["precision"] <= 1.0
    assert m["recall"] == 1.0
    assert m["accuracy"] == pytest.approx(0.75)
    assert "roc_auc" in m and "average_precision" in m


def test_f1_is_macro_averaged_over_both_classes():
    """The paper macro-averages so a model cannot score well by ignoring one class."""
    y = [0] * 90 + [1] * 10
    all_negative = [0] * 100
    m = clf_metrics(y, all_negative)
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["f1_macro"] < 0.5  # macro-F1 refuses to reward the degenerate classifier


def test_clf_metrics_single_class_omits_auc():
    assert "roc_auc" not in clf_metrics([1, 1, 1], [1, 1, 1], [0.9, 0.8, 0.7])


def test_confusion_counts_match_a_hand_computed_answer():
    y = [1, 1, 1, 0, 0, 0, 0]
    pred = [1, 0, 1, 1, 0, 0, 0]
    assert confusion_counts(y, pred) == {"tp": 2, "fn": 1, "fp": 1, "tn": 3}


def test_pod_is_recall_under_its_mine_action_name():
    """One computation, two names. If these ever diverge, a report contradicts itself."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        y = rng.integers(0, 2, size=60)
        pred = rng.integers(0, 2, size=60)
        m = clf_metrics(y, pred)
        assert m["pod"] == pytest.approx(m["recall"])


def test_undefined_gate_metrics_are_none_rather_than_zero():
    """`0.0` would read as "detected nothing"; the truth is "there was nothing to detect"."""
    no_positives = gate_metrics([0, 0, 0], [0, 1, 0])
    assert no_positives["pod"] is None and no_positives["pod_ci95"] is None
    assert no_positives["far_rate"] == pytest.approx(1 / 3)

    no_negatives = gate_metrics([1, 1, 1], [1, 0, 1])
    assert no_negatives["far_rate"] is None
    assert no_negatives["pod"] == pytest.approx(2 / 3)


def test_wilson_interval_solves_the_score_equation():
    """Checked against an independent derivation, not against a restatement of the formula.

    The Wilson interval is by definition the set of proportions the score test does not
    reject, so its endpoints are the roots of ``|p_hat - p| = z * sqrt(p (1 - p) / n)``. Those
    roots are found here numerically; agreement means the closed form was transcribed right.
    """
    from scipy.optimize import brentq
    from scipy.stats import norm

    z = norm.ppf(0.975)
    for successes, trials in [(1, 10), (5, 10), (9, 10), (50, 100), (0, 25), (25, 25), (3, 1000)]:
        lo, hi = wilson_interval(successes, trials)
        p_hat = successes / trials

        def score(p, p_hat=p_hat, trials=trials):
            return abs(p_hat - p) - z * np.sqrt(p * (1 - p) / trials)

        if successes > 0:
            assert brentq(score, 1e-12, p_hat - 1e-12) == pytest.approx(lo, abs=1e-9)
        else:
            assert lo == 0.0
        if successes < trials:
            # Bracketed just off p_hat on both sides: the score function is zero *at* p_hat,
            # and a root finder handed that as an endpoint returns it rather than the bound
            # being sought - which is what happens at p_hat = 0 and p_hat = 1.
            assert brentq(score, p_hat + 1e-12, 1 - 1e-12) == pytest.approx(hi, abs=1e-9)
        else:
            assert hi == 1.0


def test_wilson_interval_brackets_the_estimate_and_narrows_with_evidence():
    assert wilson_interval(0, 0) is None
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    wide = wilson_interval(5, 10)
    narrow = wilson_interval(500, 1000)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])
    # It never leaves [0, 1], which is where the normal approximation goes wrong.
    edge = wilson_interval(10, 10)
    assert edge[0] >= 0.0 and edge[1] <= 1.0


def test_pooled_gate_metrics_come_from_summed_counts_not_averaged_ratios():
    """A mean of ratios is not the ratio of the sums, and only one of them is PoD.

    Two folds, one holding a handful of positives and one holding many, with different hit
    rates. Averaging the fold PoDs weights the small fold as heavily as the large one; the
    pooled figure is what "PoD over this dataset" means to anyone reading it.
    """
    small = confusion_counts([1] * 4, [1] * 4)  # 4/4
    large = confusion_counts([1] * 96, [1] * 24 + [0] * 72)  # 24/96
    folds = [
        {**metrics_from_counts(small), "confusion_matrix": small},
        {**metrics_from_counts(large), "confusion_matrix": large},
    ]
    pooled = metrics_from_counts({k: small[k] + large[k] for k in small})

    mean_of_ratios = float(np.mean([f["pod"] for f in folds]))
    assert pooled["pod"] == pytest.approx(28 / 100)
    assert mean_of_ratios == pytest.approx(0.625)
    assert pooled["pod"] != pytest.approx(mean_of_ratios)


def test_cross_validation_pools_the_folds_it_scored():
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(int)
    groups = spatial_block_labels(rng.uniform(0, 10000, n), rng.uniform(0, 10000, n), 1000)
    res = spatial_cross_validate(
        lambda: RandomForestClassifier(n_estimators=40, random_state=0), X, y, groups, n_splits=4
    )

    totals = res["confusion_matrix_total"]
    for key in ("tp", "fp", "tn", "fn"):
        assert totals[key] == sum(f["confusion_matrix"][key] for f in res["folds"])
    # Folds are disjoint test halves, so the pooled counts are every scored row exactly once.
    assert sum(totals.values()) == n
    assert res["pooled"]["pod"] == pytest.approx(totals["tp"] / (totals["tp"] + totals["fn"]))
    # The mean is a mean of per-fold values and stays available beside the pooled figure.
    assert "pod" in res["mean"] and "pod" in res["pooled"]


def test_a_mean_over_a_subset_of_folds_says_how_many_folds_it_averaged():
    """A fold with no positives defines no PoD. The mean must not pretend otherwise.

    Built directly from fold dictionaries rather than through a model, so the arithmetic is
    the only thing under test: three folds, one of which has nothing to detect.
    """
    from landrelease.evaluation import _aggregate, _fold_counts

    with_positives = confusion_counts([1, 1, 0, 0], [1, 0, 0, 0])
    without = confusion_counts([0, 0, 0, 0], [0, 1, 0, 0])
    folds = [
        {**metrics_from_counts(with_positives), "confusion_matrix": with_positives},
        {**metrics_from_counts(with_positives), "confusion_matrix": with_positives},
        {**metrics_from_counts(without), "confusion_matrix": without},
    ]
    counts = _fold_counts(folds)
    assert counts["pod"] == 2, "the fold with no positives must not count toward mean PoD"
    assert counts["far_rate"] == 3
    # And the mean is the mean of the two folds that defined it, not of three.
    assert _aggregate(folds, np.mean)["pod"] == pytest.approx(0.5)


def test_aggregate_skips_the_values_that_do_not_average():
    """The confusion matrix is pooled, the interval is a pair, an undefined metric is absent."""
    rng = np.random.default_rng(1)
    n = 120
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] > 0).astype(int)
    groups = spatial_block_labels(rng.uniform(0, 6000, n), rng.uniform(0, 6000, n), 1000)
    res = spatial_cross_validate(
        lambda: RandomForestClassifier(n_estimators=20, random_state=0), X, y, groups, n_splits=3
    )
    assert "confusion_matrix" not in res["mean"] and "confusion_matrix" not in res["std"]
    assert "pod_ci95" not in res["mean"]
    assert all(isinstance(v, float) for v in res["mean"].values())


def test_a_ranking_is_an_ordered_list_not_a_mapping():
    """ "Third most important feature" must be a fact of the file, not of the serialiser."""
    ranking = as_ranking({"far": 0.01, "near": 0.9, "middle": 0.4})
    assert [entry["feature"] for entry in ranking] == ["near", "middle", "far"]
    assert all(set(entry) == {"feature", "value"} for entry in ranking)
    assert as_ranking(None) is None


def test_a_ranking_keeps_an_infinite_value_as_a_finding():
    """JSON has no infinity, but "perfectly collinear" is a result worth keeping."""
    ranking = as_ranking({"collinear": float("inf"), "ordinary": 2.0})
    assert ranking[0] == {"feature": "collinear", "value": None, "non_finite": "inf"}
    assert ranking[1] == {"feature": "ordinary", "value": 2.0}


def test_a_ranking_sorts_nan_last_and_writes_it_as_null():
    """A VIF that could not be computed is not a VIF of zero, and NaN is not valid JSON."""
    ranking = as_ranking({"computable": 3.0, "constant_column": float("nan")})
    assert ranking[0]["feature"] == "computable"
    assert ranking[-1] == {"feature": "constant_column", "value": None, "non_finite": "nan"}


def test_permutation_importance_from_the_folds_carries_its_provenance():
    """An importance number without its scorer invites the reader to assume the wrong one."""
    rng = np.random.default_rng(3)
    n = 240
    signal = rng.normal(size=n)
    X = pd.DataFrame({"informative": signal, "noise_a": rng.normal(size=n), "noise_b": rng.normal(size=n)})
    y = (signal + 0.2 * rng.normal(size=n) > 0).astype(int)
    groups = spatial_block_labels(rng.uniform(0, 10000, n), rng.uniform(0, 10000, n), 1000)

    res = spatial_cross_validate(
        lambda: RandomForestClassifier(n_estimators=40, random_state=0),
        X,
        y,
        groups,
        n_splits=4,
        importance=True,
        importance_repeats=3,
        seed=11,
    )
    block = res["importance"]
    assert block["ranking"][0]["feature"] == "informative"
    assert block["scorer"] == "roc_auc"
    assert block["threshold_free"] is True
    assert block["threshold"] is None, "a threshold-free scorer must not claim an operating point"
    assert block["n_repeats"] == 3
    assert block["seed"] == 11
    assert block["n_folds"] == len(res["folds"])
    assert "held-out half" in block["computed_on"]


def test_a_threshold_sensitive_scorer_records_the_threshold_it_used():
    rng = np.random.default_rng(4)
    n = 160
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = (X["a"] > 0).astype(int).to_numpy()
    groups = spatial_block_labels(rng.uniform(0, 8000, n), rng.uniform(0, 8000, n), 1000)
    res = spatial_cross_validate(
        lambda: RandomForestClassifier(n_estimators=20, random_state=0),
        X,
        y,
        groups,
        n_splits=3,
        threshold=0.4,
        importance=True,
        importance_metric="f1_macro",
    )
    assert res["importance"]["threshold_free"] is False
    assert res["importance"]["threshold"] == pytest.approx(0.4)


def test_importance_is_absent_unless_it_was_asked_for():
    rng = np.random.default_rng(5)
    n = 120
    X = pd.DataFrame({"a": rng.normal(size=n)})
    y = (X["a"] > 0).astype(int).to_numpy()
    groups = spatial_block_labels(rng.uniform(0, 6000, n), rng.uniform(0, 6000, n), 1000)
    res = spatial_cross_validate(
        lambda: RandomForestClassifier(n_estimators=20, random_state=0), X, y, groups, n_splits=3
    )
    assert "importance" not in res


def test_spatial_block_labels_group_nearby_points():
    groups = spatial_block_labels(
        np.array([0, 10, 1000, 1010], dtype=float), np.array([0, 10, 0, 10], dtype=float), block_size_m=100
    )
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]


def test_spatial_block_labels_are_dense_and_handle_empty_input():
    groups = spatial_block_labels(np.array([0.0, 5000.0]), np.array([0.0, 5000.0]), 1000)
    assert sorted(set(groups.tolist())) == [0, 1]
    assert len(spatial_block_labels([], [], 100)) == 0


# --------------------------------------------------------------------------- cross-validation


def test_spatial_cross_validate_runs_with_a_bare_sklearn_estimator():
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(int)
    groups = spatial_block_labels(rng.uniform(0, 10000, n), rng.uniform(0, 10000, n), 1000)
    res = spatial_cross_validate(
        lambda: RandomForestClassifier(n_estimators=40, random_state=0), X, y, groups, n_splits=4
    )
    assert res["folds"]
    assert res["mean"]["roc_auc"] > 0.7
    assert set(res) == {
        "n_splits",
        "n_groups",
        "folds",
        "mean",
        "std",
        "n_folds",
        "confusion_matrix_total",
        "pooled",
    }


def test_spatial_cross_validate_keeps_blocks_whole():
    """Two points in the same block must never straddle a fold boundary."""
    frame = _labelled_frame()
    groups = spatial_block_labels(frame["x"], frame["y"], 2000)
    from sklearn.model_selection import GroupKFold

    for train_idx, test_idx in GroupKFold(n_splits=3).split(np.zeros(len(frame)), frame["label"], groups):
        assert not set(groups[train_idx]) & set(groups[test_idx])


def test_spatial_cross_validate_caps_folds_at_the_number_of_blocks():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y = np.arange(40) % 2
    groups = np.repeat([0, 1, 2], [14, 13, 13])
    res = spatial_cross_validate(
        lambda: RandomForestClassifier(n_estimators=5, random_state=0), X, y, groups, n_splits=10
    )
    assert res["n_splits"] == 3


def test_spatial_cross_validate_passes_coordinates_to_graph_models(cfg):
    from landrelease.models import build_model

    frame = _labelled_frame(n=200)
    spec = FeatureSpec(numeric=["f1", "f2"])
    groups = spatial_block_labels(frame["x"], frame["y"], 3000)

    def factory():
        import dataclasses

        model = build_model(cfg, "gnn_weighted")
        return dataclasses.replace(model, spec=spec, preprocessor=build_preprocessor(spec, scale=True))

    res = spatial_cross_validate(
        factory,
        frame[spec.columns],
        frame["label"].to_numpy(),
        groups,
        n_splits=3,
        coords=frame[["x", "y"]].to_numpy(),
    )
    assert res["folds"], "the graph model produced no scored folds"
    assert 0.0 <= res["mean"]["roc_auc"] <= 1.0


# --------------------------------------------------------------------------- strategy matrix


def test_dataset_masks_cover_every_strategy_and_always_include_the_positives():
    frame = _labelled_frame()
    masks = dataset_masks(frame)
    assert {"random", "hard_50", "hard_500", "hard_5000", "hard_mixed", "hybrid"} == set(masks)
    positives = frame["label"].to_numpy() == 1
    for name, mask in masks.items():
        assert mask[positives].all(), f"{name} dropped positives"
    assert masks["hybrid"].all()
    # a per-buffer dataset admits only its own negatives
    negatives = ~positives
    assert set(frame.loc[masks["hard_50"] & negatives, "source"]) == {"hard_50"}


def test_dataset_masks_requires_the_source_column():
    with pytest.raises(KeyError, match="source"):
        dataset_masks(pd.DataFrame({"label": [0, 1]}))


def test_blocked_holdout_partitions_whole_blocks():
    groups = np.repeat(np.arange(20), 5)
    train, test = blocked_holdout(groups, test_fraction=0.25, seed=0)
    assert not (train & test).any() and (train | test).all()
    assert not set(groups[train]) & set(groups[test])
    assert len(set(groups[test].tolist())) == 5


def test_strategy_matrix_never_reuses_a_point_between_train_and_test():
    """Every dataset shares the same positives, so the split must come first."""
    frame = _labelled_frame(n=500)
    groups = spatial_block_labels(frame["x"], frame["y"], 1500)
    train_mask, test_mask = blocked_holdout(groups, 0.25, seed=1)
    masks = dataset_masks(frame)
    for train_dataset in masks.values():
        train_rows = set(np.flatnonzero(train_dataset & train_mask).tolist())
        for test_dataset in masks.values():
            test_rows = set(np.flatnonzero(test_dataset & test_mask).tolist())
            assert not train_rows & test_rows


def test_strategy_matrix_produces_a_full_grid():
    frame = _labelled_frame(n=500)
    groups = spatial_block_labels(frame["x"], frame["y"], 1500)
    result = strategy_matrix(_factory(), frame, ["f1", "f2"], groups, seed=1)
    assert set(result) == set(dataset_masks(frame))
    for train_name, block in result.items():
        assert block["n_train"] > 0
        assert block["tested_on"], f"{train_name} was never scored"
        for metrics in block["tested_on"].values():
            assert 0.0 <= metrics["f1_macro"] <= 1.0
            assert metrics["n_test"] > 0


# --------------------------------------------------------------------------- study areas


def test_points_in_bounds_is_inclusive():
    inside = points_in_bounds([0, 5, 11], [0, 5, 5], [0, 0, 10, 10])
    assert inside.tolist() == [True, True, False]


def test_study_area_evaluation_trains_only_outside_the_area():
    frame = _labelled_frame(n=500)
    bounds = [0, 0, 4000, 4000]
    result = study_area_evaluation(_factory(), frame, ["f1", "f2"], bounds)
    inside = points_in_bounds(frame["x"], frame["y"], bounds)
    assert result["n_test"] == int(inside.sum())
    assert result["n_train"] == int((~inside).sum())
    assert 0.0 <= result["metrics"]["roc_auc"] <= 1.0


def test_study_area_evaluation_reports_rather_than_crashes_when_degenerate():
    frame = _labelled_frame(n=100)
    result = study_area_evaluation(_factory(), frame, ["f1", "f2"], [-100, -100, -50, -50])
    assert result["n_test"] == 0
    assert "skipped" in result and "metrics" not in result


# --------------------------------------------------------------------------- diagnostics


def test_vif_detects_a_collinear_column():
    rng = np.random.default_rng(0)
    a = rng.normal(size=300)
    frame = pd.DataFrame({"a": a, "b": rng.normal(size=300), "c": 2 * a + rng.normal(0, 0.01, size=300)})
    vif = variance_inflation_factors(frame)
    assert vif["a"] > 10 and vif["c"] > 10, vif
    assert vif["b"] < 2, vif


def test_vif_of_independent_columns_is_near_one():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("abcd"))
    assert all(0.9 < v < 1.3 for v in variance_inflation_factors(frame).values())


def test_vif_handles_a_constant_column():
    frame = pd.DataFrame({"a": np.arange(50.0), "const": np.ones(50)})
    assert variance_inflation_factors(frame)["const"] == float("inf")


def test_importances_rank_the_informative_feature_first():
    frame = _labelled_frame(n=400)
    model = _factory()().fit(frame[["f1", "f2"]], frame["label"].to_numpy())
    impurity = impurity_importance(model)
    assert next(iter(impurity)) == "f1"

    perm = permutation_importance(model, frame[["f1", "f2"]], frame["label"].to_numpy(), n_repeats=3)
    assert next(iter(perm)) == "f1"
    assert perm["f1"] > perm["f2"]


def test_impurity_importance_is_none_for_models_without_it(cfg):
    from landrelease.models import build_model

    assert impurity_importance(build_model(cfg, "logistic_regression")) is None


# --------------------------------------------------------------------------- risk banding


def test_risk_levels_use_the_papers_cut_offs():
    prob = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.99])
    codes = risk_levels(prob, [0.1, 0.2, 0.4, 0.6])
    assert codes.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert len(RISK_LEVELS) == 5
    assert risk_level_names(codes)[0] == "very low"
    assert risk_level_names(codes)[-1] == "very high"


def test_risk_levels_flag_nan_rather_than_calling_it_low_risk():
    codes = risk_levels([np.nan, 0.05])
    assert codes[0] == -1
    assert risk_level_names(codes)[0] is None


def test_risk_distribution_sums_to_one_over_valid_cells():
    dist = risk_distribution(risk_levels([np.nan, 0.05, 0.3, 0.9]))
    assert sum(dist.values()) == pytest.approx(1.0)
    assert set(dist) == set(RISK_LEVELS)

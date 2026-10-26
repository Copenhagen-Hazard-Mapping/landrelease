# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Per-cell path contributions of a random forest: additivity, sums, ranking and sentences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from landrelease import explain
from landrelease.config import load_config
from landrelease.features import FeatureSpec, feature_spec
from landrelease.models import Model, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
SPEC = FeatureSpec(numeric=["a", "b", "empty"], categorical=["kind"])


def _frame(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Two numerics (one with gaps), one all-missing numeric and a three-level categorical."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    b[rng.random(n) < 0.1] = np.nan
    kind = rng.choice(["x", "y", "z"], size=n)
    y = ((a + (kind == "x") + rng.normal(scale=0.5, size=n)) > 0.5).astype(int)
    return pd.DataFrame({"a": a, "b": b, "empty": np.nan, "kind": kind}), y


def _forest(estimator=None) -> tuple[Model, pd.DataFrame]:
    X, y = _frame()
    if estimator is None:
        estimator = RandomForestClassifier(n_estimators=25, min_samples_leaf=2, class_weight="balanced", random_state=0)
    model = Model("random_forest", estimator, SPEC, build_preprocessor(SPEC, scale=False))
    with pytest.warns(UserWarning, match="without any observed values"):
        model.fit(X, y)
    return model, X


@pytest.fixture(scope="module")
def forest() -> tuple[Model, pd.DataFrame]:
    return _forest()


# --------------------------------------------------------------- path contributions


def test_bias_plus_contributions_equals_the_forest_score(forest):
    model, X = forest
    result = explain.path_contributions(model, X)
    expected = model.positive_proba(X)
    total = result.bias + result.by_feature.sum(axis=1).to_numpy()
    assert np.max(np.abs(total - expected)) < 1e-12


def test_contributions_are_reported_per_input_feature_in_spec_order(forest):
    model, X = forest
    result = explain.path_contributions(model, X)
    assert list(result.by_feature.columns) == ["a", "b", "empty", "kind"]
    assert list(result.by_feature.index) == list(X.index)


def test_an_all_missing_feature_contributes_exactly_zero(forest):
    model, X = forest
    result = explain.path_contributions(model, X)
    assert (result.by_feature["empty"] == 0.0).all()


def test_the_one_hot_columns_belong_to_their_input_feature(forest):
    model, _ = forest
    # "empty" is dropped by the median imputer; "kind" expands to its three levels.
    assert explain.encoded_owners(model.preprocessor) == ["a", "b", "kind", "kind", "kind"]


def test_the_categorical_carries_the_signal_it_was_given(forest):
    model, X = forest
    result = explain.path_contributions(model, X)
    mean_abs = result.by_feature.abs().mean()
    assert mean_abs["kind"] > mean_abs["b"]


def test_a_model_that_is_not_a_forest_is_refused():
    model, X = _forest(LogisticRegression())
    with pytest.raises(TypeError, match="LogisticRegression"):
        explain.path_contributions(model, X)


# --------------------------------------------------------------- groups


def test_group_members_are_summed_into_the_group_and_removed():
    frame = pd.DataFrame(
        {
            "dist_roads": [0.5],
            "ndvi2020_p10": [0.1],
            "ndvi2020_p50": [0.2],
            "ndvi2020_p90": [-0.05],
            "dist_education": [0.01],
            "dist_health": [0.02],
            "dist_financial": [-0.04],
        }
    )
    grouped = explain.group_contributions(frame)
    assert list(grouped.columns) == ["dist_roads", "group_ndvi2020", "group_services"]
    assert grouped.loc[0, "dist_roads"] == 0.5
    assert grouped.loc[0, "group_ndvi2020"] == pytest.approx(0.25, abs=1e-15)
    assert grouped.loc[0, "group_services"] == pytest.approx(-0.01, abs=1e-15)


def test_a_frame_without_group_members_is_unchanged():
    frame = pd.DataFrame({"dist_roads": [0.5], "slope": [-0.1]})
    pd.testing.assert_frame_equal(explain.group_contributions(frame), frame)


def test_the_groups_are_the_decided_ones():
    assert explain.GROUPS == {
        "group_ndvi2020": ("ndvi2020_p10", "ndvi2020_p50", "ndvi2020_p90"),
        "group_services": ("dist_education", "dist_health", "dist_financial"),
    }


# --------------------------------------------------------------- top three


def test_top_three_ranks_by_absolute_contribution_with_ties_by_name():
    frame = pd.DataFrame(
        {"slope": [0.1, 0.2], "dist_roads": [-0.3, 0.2], "elevation": [0.05, 0.2], "population": [0.0, -0.01]}
    )
    top = explain.top_three(frame)
    assert top.loc[0, ["top1", "top2", "top3"]].tolist() == ["dist_roads", "slope", "elevation"]
    assert top.loc[0, ["top1_contribution", "top2_contribution", "top3_contribution"]].tolist() == [-0.3, 0.1, 0.05]
    # three-way tie at 0.2: alphabetical
    assert top.loc[1, ["top1", "top2", "top3"]].tolist() == ["dist_roads", "elevation", "slope"]


def test_top_three_refuses_fewer_than_three_columns():
    with pytest.raises(ValueError, match=r"3 columns.*got 2.*'a', 'b'"):
        explain.top_three(pd.DataFrame({"a": [0.1], "b": [0.2]}))


# --------------------------------------------------------------- sentences and labels


def test_sentence_states_rank_budget_class_and_directions():
    top = [("group_ndvi2020", 0.12), ("dist_roads", 0.03), ("group_services", -0.02)]
    assert explain.sentence(1234, 700068, 0.10, 1, top) == (
        "Ranked 1,234 of 700,068 in the 10 % budget (1 % class). Path contributions: "
        "vegetation (NDVI 2020) raises the score; distance to roads raises the score; "
        "distance to services (education, health, financial) lowers the score."
    )


def test_sentence_names_the_aoav_feature_by_its_label_without_a_value():
    top = [("dist_aoav_mine", 0.2), ("slope", 0.0), ("cat_aoav_mine", -0.1)]
    assert explain.sentence(7, 50, 0.05, 3, top) == (
        "Ranked 7 of 50 in the 5 % budget (5 % class). Path contributions: "
        "distance to towns with reported mine-related incidents raises the score; "
        "slope leaves the score unchanged; "
        "type of the nearest town-level mine-related incident lowers the score."
    )


@pytest.mark.parametrize("budget_class", [0, 5])
def test_sentence_refuses_a_class_outside_the_budgets(budget_class):
    with pytest.raises(ValueError, match=f"budget class {budget_class}"):
        explain.sentence(1, 10, 0.10, budget_class, [("slope", 0.1)] * 3)


def test_every_feature_of_the_rs_llm_set_and_every_group_has_a_label():
    spec = feature_spec(load_config(ROOT / "configs" / "ml_phase_rs_llm.yaml"))
    assert len(spec.columns) == 31
    missing = [name for name in [*spec.columns, *explain.GROUPS] if name not in explain.LABELS]
    assert missing == []


def test_an_unlabelled_feature_is_refused_by_name():
    with pytest.raises(KeyError, match="dist_unknown_layer"):
        explain.label("dist_unknown_layer")


def test_the_method_is_named_path_contributions_and_never_shapley():
    assert explain.METHOD == "path contributions"
    text = " ".join([explain.METHOD, *explain.LIMITS])
    assert "SH" + "AP" not in text
    assert "not Shapley values" in text
    assert "not cleared" in text

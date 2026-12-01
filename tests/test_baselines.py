# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The baselines of Gate 2 item 2: population alone, and the forest on feature subsets (synthetic only).

Written before :mod:`landrelease.baselines` and the ``columns=`` argument of :func:`landrelease.features.feature_spec`.
"""

from __future__ import annotations

import numpy as np
import pytest

from landrelease import baselines as B
from landrelease import features as F
from landrelease import oof_metrics

# --------------------------------------------------------------------------- population alone: the tie rule


def _seeded_capture(population, overlap, assessed, seed, shares):
    order = oof_metrics.rank_order(B.population_score(population, assessed, seed))
    total = overlap[assessed].sum()
    return [overlap[order[: oof_metrics.budget_count(s, int(assessed.sum()))]].sum() / total for s in shares]


def _ranked(population, order):
    """The population along ``order``, a cell without a value below every value (finite, so ``np.diff`` works)."""
    return np.where(np.isnan(population[order]), np.nanmin(population) - 1, population[order])


def _tied_scene(n=1000):
    rng = np.random.default_rng(7)
    population = rng.geometric(0.35, n).astype("float64") - 1.0  # 0 above all, then 1, 2, ... with many ties
    population[rng.choice(n, 30, replace=False)] = np.nan  # no population value
    overlap = rng.uniform(0, 1, n) * (rng.uniform(0, 1, n) < 0.3)
    assessed = rng.uniform(0, 1, n) < 0.9
    return population, overlap, assessed


def test_the_score_orders_by_population_and_is_nan_where_unassessed():
    population = np.array([5.0, 0.0, 3.0, np.nan, 7.0, 1.0])
    assessed = np.array([True, True, True, True, False, True])
    score = B.population_score(population, assessed, seed=42)
    assert np.isnan(score[4]) and np.isfinite(score[assessed]).all()
    # no tie: the order is the population's, highest first; the cell without a value ranks last
    assert oof_metrics.rank_order(score).tolist() == [0, 2, 5, 1, 3]


def test_ties_are_broken_by_a_seeded_permutation_reproducibly():
    population, _, assessed = _tied_scene()
    first = oof_metrics.rank_order(B.population_score(population, assessed, seed=42))
    again = oof_metrics.rank_order(B.population_score(population, assessed, seed=42))
    other = oof_metrics.rank_order(B.population_score(population, assessed, seed=1))
    assert first.tolist() == again.tolist()
    assert first.tolist() != other.tolist()
    # either way the order never breaks the population's: ties move only among themselves, no value last
    for order in (first, other):
        assert (np.diff(_ranked(population, order)) <= 0).all()
    assert len(first) == assessed.sum()


def test_the_tie_break_is_the_stream_seed_and_one():
    """``SeedSequence([seed, 1])`` (plan section 5): a permutation of the assessed cells breaks each tie."""
    population = np.zeros(50)
    assessed = np.ones(50, dtype=bool)
    permutation = np.random.default_rng(np.random.SeedSequence([42, 1])).permutation(50)
    order = oof_metrics.rank_order(B.population_score(population, assessed, seed=42))
    assert order.tolist() == np.argsort(permutation, kind="stable").tolist()


def test_the_tie_expected_capture_by_hand():
    # the top cell, then one of the two tied at 3: half of their ground is credited
    population = np.array([5.0, 3.0, 3.0, 0.0])
    overlap = np.array([1.0, 2.0, 4.0, 8.0])
    assessed = np.ones(4, dtype=bool)
    assert B.tie_expected_capture(population, overlap, assessed, (0.5,)) == pytest.approx([(1 + 0.5 * 6) / 15])


def test_the_tie_expected_capture_is_the_mean_over_many_tie_orders():
    population, overlap, assessed = _tied_scene()
    shares = oof_metrics.BUDGETS
    order = oof_metrics.rank_order(B.population_score(population, assessed, seed=0))
    ranked = _ranked(population, order)
    for share in shares:  # every budget's cut falls inside a tie, or the test proves nothing
        k = oof_metrics.budget_count(share, int(assessed.sum()))
        assert ranked[k - 1] == ranked[k]
    mean = np.mean([_seeded_capture(population, overlap, assessed, seed, shares) for seed in range(2000)], axis=0)
    expected = B.tie_expected_capture(population, overlap, assessed, shares)
    assert expected == pytest.approx(mean.tolist(), abs=5e-4)


def test_cells_without_a_population_value_tie_among_themselves_at_the_end():
    population = np.array([2.0, np.nan, np.nan, 1.0])
    overlap = np.array([0.0, 3.0, 1.0, 0.0])
    assessed = np.ones(4, dtype=bool)
    # three of four cells: both valued ones, then one of the two without a value
    assert B.tie_expected_capture(population, overlap, assessed, (0.75,)) == pytest.approx([0.5])


# --------------------------------------------------------------------------- scored at the forest's flagged area


def test_the_matched_area_equals_the_forests_flagged_count():
    rng = np.random.default_rng(3)
    forest = rng.uniform(0, 1, 400)
    forest[rng.choice(400, 40, replace=False)] = np.nan  # unassessed
    assessed = np.isfinite(forest)
    population, _, _ = _tied_scene(400)
    score = B.population_score(population, assessed, seed=42)
    flagged = B.at_forest_area(score, forest, threshold=0.4)
    k = int((forest[assessed] >= 0.4).sum())
    assert flagged.dtype == bool and len(flagged) == 400
    assert int(flagged.sum()) == k
    assert set(np.flatnonzero(flagged)) == set(oof_metrics.rank_order(score)[:k].tolist())


def test_the_matched_area_is_refused_on_other_cells():
    forest = np.array([0.9, np.nan, 0.1])
    score = np.array([0.5, 0.2, np.nan])
    with pytest.raises(ValueError, match="same cells"):
        B.at_forest_area(score, forest, threshold=0.4)


# --------------------------------------------------------------------------- the forest on feature subsets


def test_a_subset_gives_exactly_the_named_columns(scene):
    assert F.feature_spec(scene, "expanded", columns=["population"]).columns == ["population"]
    spec = F.feature_spec(scene, "expanded", columns=["population", "dist_roads"])
    assert sorted(spec.columns) == ["dist_roads", "population"]
    assert spec.categorical == []


def test_a_categorical_column_stays_categorical_in_a_subset(scene):
    spec = F.feature_spec(scene, "expanded", columns=["population", "cat_education"])
    assert spec.numeric == ["population"]
    assert spec.categorical == ["cat_education"]


def test_a_subset_naming_a_missing_column_is_refused(scene):
    with pytest.raises(ValueError, match="no_such_layer"):
        F.feature_spec(scene, "expanded", columns=["population", "no_such_layer"])
    with pytest.raises(ValueError, match="elevation_x"):
        F.feature_spec(scene, "base", columns=["elevation_x"])


def test_without_columns_the_spec_is_unchanged(scene):
    for feature_set in ("base", "expanded"):
        assert F.feature_spec(scene, feature_set, columns=None) == F.feature_spec(scene, feature_set)


def test_the_three_forest_baselines_name_their_columns(scene):
    full = F.feature_spec(scene, "expanded")
    assert B.subset_spec(scene, "rf_population", "expanded").columns == ["population"]
    assert sorted(B.subset_spec(scene, "rf_population_roads", "expanded").columns) == ["dist_roads", "population"]
    rest = B.subset_spec(scene, "rf_without_population_roads", "expanded")
    assert rest.columns == [c for c in full.columns if c not in {"population", "dist_roads"}]
    assert rest.categorical == full.categorical


def test_an_unknown_baseline_is_refused(scene):
    with pytest.raises(ValueError, match="rf_everything"):
        B.subset_spec(scene, "rf_everything", "expanded")
    assert set(B.NAMES) == {"population_rank", "rf_population", "rf_population_roads", "rf_without_population_roads"}

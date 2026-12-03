# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The decision figures of a tuning set (plan 6.0, 6.7, 6.8; owner, 2026-12-03), on hand-made study records.

Written before :mod:`landrelease.tuning_decision`. Pinned: the paired difference tuned - defaults in held-out capture
per outer fold, seeds averaged first; its mean and sd across folds, the folds sharing its sign, and the rule (|mean| >
2 sd, at least N - 1 of N folds sharing the sign, |mean| >= 0.01) with its direction; the worst fold; the mean without
the fold holding the largest group; the capture of defaults and tuned over folds; the median of the best values (an
integer rounded, a float as it is, a categorical the most frequent, a tie to the earlier choice of its space); and the
same figures again without the pair (seed 42, outer fold 0), inspected in three pilots before the design was fixed.
"""

from __future__ import annotations

import statistics

import pytest

from landrelease import tuning_decision as TD


def _study(seed, fold, defaults, tuned, values=None, model="lightgbm"):
    return {
        "seed": seed,
        "fold": fold,
        "model": model,
        "best": {"values": values or {}},
        "outer": {"defaults": {"objective": defaults}, "best": {"objective": tuned}},
    }


def _set(per_fold, seeds=(1, 2)):
    """Each fold's two seeds differ by -/+ 0.01 around the fold's difference, so seeds average to it."""
    studies = []
    for fold, difference in enumerate(per_fold):
        for seed, offset in zip(seeds, (-0.01, 0.01), strict=False):
            studies.append(_study(seed, fold, 0.25, 0.25 + difference + offset))
    return studies


def test_the_paired_difference_is_averaged_over_seeds_first():
    differences = TD.fold_differences(_set([0.03, 0.02]))
    assert list(differences) == [0, 1]
    assert differences[0] == (pytest.approx(0.03, abs=1e-12), 2)
    assert differences[1] == (pytest.approx(0.02, abs=1e-12), 2)


@pytest.mark.parametrize(
    "per_fold, verdict",
    [
        ([0.03, 0.03, 0.04, 0.03, 0.02], "yes, tuned better"),
        ([-0.03, -0.03, -0.04, -0.03, -0.02], "yes, tuned worse"),
        ([0.03, 0.02, 0.04, 0.03, -0.01], "no"),  # 4 of 5 share the sign, but the mean is below 2 sd
        ([0.008, 0.009, 0.008, 0.009, 0.008], "no"),  # clearly positive, below the 0.01 floor
        ([0.05, 0.05, 0.05, -0.001, -0.001], "no"),  # 3 of 5, and below 2 sd
    ],
)
def test_the_rule_needs_two_sd_the_sign_count_and_the_floor(per_fold, verdict):
    rule = TD.rule(per_fold)
    assert rule.mean == pytest.approx(statistics.mean(per_fold), abs=1e-12)
    assert rule.sd == pytest.approx(statistics.stdev(per_fold), abs=1e-12)
    assert rule.verdict == verdict


def test_the_rule_counts_the_folds_sharing_the_sign_of_the_mean():
    assert TD.rule([0.03, 0.02, 0.04, 0.03, -0.01]).sharing == 4
    assert TD.rule([0.03, 0.0, 0.04, 0.03, 0.02]).sharing == 4  # zero shares no sign


def test_the_rule_needs_two_folds():
    rule = TD.rule([0.05])
    assert rule.sd is None and rule.verdict == "needs at least 2 outer folds"


def test_the_median_of_the_best_values_follows_the_type_of_each_parameter():
    rows = [
        {"num_leaves": 10, "subsample": 0.5, "extra_trees": True, "max_depth": None},
        {"num_leaves": 13, "subsample": 0.7, "extra_trees": False, "max_depth": 8},
        {"num_leaves": 20, "subsample": 0.9, "extra_trees": True, "max_depth": None},
        {"num_leaves": 11, "subsample": 0.6, "extra_trees": False, "max_depth": 8},
    ]
    kinds = {"num_leaves": "int", "subsample": "float", "extra_trees": [False, True], "max_depth": [None, 8, 12]}
    median = TD.median_values(rows, kinds)
    assert median["num_leaves"] == 12  # median 12.0 of 10, 11, 13, 20
    assert median["subsample"] == pytest.approx(0.65)
    assert median["extra_trees"] is False  # 2 against 2: the earlier choice
    assert median["max_depth"] is None  # 2 against 2: the earlier choice


def test_the_median_of_the_spaces_reads_the_search_space():
    studies = [
        _study(1, 0, 0.2, 0.3, {"min_samples_leaf": 1, "max_features": "sqrt", "max_depth": None, "max_samples": 0.7}),
        _study(1, 1, 0.2, 0.3, {"min_samples_leaf": 4, "max_features": "sqrt", "max_depth": 8, "max_samples": None}),
        _study(1, 2, 0.2, 0.3, {"min_samples_leaf": 2, "max_features": 0.5, "max_depth": None, "max_samples": 0.7}),
    ]
    assert TD.study_median("random_forest", studies) == {
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "max_depth": None,
        "max_samples": 0.7,
    }


def test_the_decision_lines_name_every_figure():
    studies = _set([0.03, 0.03, 0.04, 0.03, 0.02])
    lines = TD.decision_lines("lightgbm", studies, largest_group_fold=1, label="all pairs")
    text = "\n".join(lines)
    assert "fold 0 +0.0300 (2 seeds)" in text and "fold 4 +0.0200 (2 seeds)" in text
    assert "mean +0.0300, sd 0.0071 over 5 folds; folds sharing its sign 5 of 5" in text
    assert "(|mean| > 2 sd, at least 4 of 5 sharing the sign, |mean| >= 0.01): yes, tuned better" in text
    assert "worst fold 4 (+0.0200)" in text
    assert "mean without outer fold 1 (holds the largest group): +0.0300" in text
    assert "defaults 0.2500 -> tuned 0.2800" in text
    assert all(line.startswith("  decision, all pairs: ") for line in lines)


def test_the_decision_lines_say_when_the_largest_groups_fold_is_unknown_or_absent():
    studies = _set([0.03, 0.03])
    assert "the fold holding the largest group: not recorded" in "\n".join(
        TD.decision_lines("lightgbm", studies, None, "all pairs")
    )
    assert "outer fold 4 holds the largest group and is not in this set" in "\n".join(
        TD.decision_lines("lightgbm", studies, 4, "all pairs")
    )


def test_the_second_version_leaves_out_the_inspected_pair_only():
    studies = _set([0.03, 0.03, 0.04, 0.03, 0.02], seeds=(42, 1)) + [_study(2, 0, 0.25, 0.30)]
    lines = TD.set_lines("lightgbm", studies, largest_group_fold=1)
    first = [line for line in lines if line.startswith("  decision, all pairs: ")]
    second = [line for line in lines if line.startswith("  decision, without seed 42, outer fold 0: ")]
    assert first and len(second) == len(first)
    assert TD.INSPECTED_PAIR == (42, 0)
    kept = [s for s in studies if (s["seed"], s["fold"]) != (42, 0)]
    assert TD.fold_differences(kept)[0] == (pytest.approx((0.03 + 0.01 + 0.05) / 2, abs=1e-12), 2)
    assert "fold 0 +0.0450 (2 seeds)" in "\n".join(second)


def test_one_seed_is_named_in_the_singular():
    lines = TD.decision_lines("lightgbm", [_study(1, 0, 0.25, 0.27), _study(1, 1, 0.25, 0.26)], None, "all pairs")
    assert "fold 0 +0.0200 (1 seed), fold 1 +0.0100 (1 seed)" in lines[0]


def test_without_the_inspected_pair_in_the_set_there_is_one_version():
    lines = TD.set_lines("lightgbm", _set([0.03, 0.03]), largest_group_fold=None)
    assert not any("without seed 42" in line for line in lines)

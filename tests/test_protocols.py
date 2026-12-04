# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/protocols.py``: three evaluation protocols side by side on the sample rows (owner, 2026-12-04).

Written before the script. Pinned: the metrics (ROC and PR AUC, accuracy and macro-F1 at 0.5 and 0.4, a probability
at or above the threshold flagged) and the ROC AUC of all positives against each kind of negative; the seeded random
75/25 split; P2 read from a repeat set's ``oof_predictions.parquet`` when its columns fit, else refitted, and the two
equal; P3 on the tuning set's region folds; the counts of each negative kind; and that the output names no path and
no coordinate.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

from landrelease import tuning_prepare as TP

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("protocols", REPO / "scripts" / "protocols.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["protocols"] = module
    spec.loader.exec_module(module)
    return module


P = _load()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("protocols")
    path, cfg = build_run(root)
    set_dir = root / "tuning_set"
    TP.prepare(cfg, set_dir, [(42, 0)], TP.Settings(km=KM, n_folds=N_OUTER, outer_seed=OUTER_SEED, background=30))
    return path, cfg, set_dir, root


# --------------------------------------------------------------------------- metrics


def test_the_metrics_of_four_rows():
    y = np.array([1, 1, 0, 0])
    prob = np.array([0.9, 0.3, 0.42, 0.1])
    kind = np.array(["positive", "positive", "hard", "random"])
    m = P.metrics(y, prob, kind)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["pr_auc"] == pytest.approx(0.8333333, abs=1e-6)
    assert m["accuracy_0.5"] == pytest.approx(0.75)
    assert m["f1_macro_0.5"] == pytest.approx(0.7333333, abs=1e-6)
    assert m["accuracy_0.4"] == pytest.approx(0.5)  # 0.42 is flagged: at or above the threshold
    assert m["f1_macro_0.4"] == pytest.approx(0.5)
    assert m["roc_auc_vs_hard"] == pytest.approx(0.5)
    assert m["roc_auc_vs_random"] == pytest.approx(1.0)
    assert m["n_hard"] == 1 and m["n_random"] == 1 and m["n_positive"] == 2


def test_one_class_has_no_auc():
    m = P.metrics(np.array([1, 1]), np.array([0.2, 0.7]), np.array(["positive", "positive"]))
    assert m["roc_auc"] is None and m["pr_auc"] is None
    assert m["accuracy_0.5"] == pytest.approx(0.5)


def test_mean_and_sd_skip_none_and_need_two_values():
    assert P.mean_sd([0.2, 0.4, None]) == (pytest.approx(0.3), pytest.approx(0.1414214, abs=1e-6), 2)
    assert P.mean_sd([0.2]) == (pytest.approx(0.2), None, 1)
    assert P.mean_sd([None]) == (None, None, 0)


# --------------------------------------------------------------------------- P1 split


def test_the_random_split_is_a_seeded_quarter_ignoring_groups():
    train, test = P.random_split(100, 42)
    assert len(test) == 25 and len(train) == 75
    assert sorted(np.concatenate([train, test]).tolist()) == list(range(100))
    again = P.random_split(100, 42)
    assert np.array_equal(test, again[1])
    assert not np.array_equal(test, P.random_split(100, 1)[1])


# --------------------------------------------------------------------------- P2 source


def test_a_stored_file_is_used_only_when_its_columns_fit(tmp_path):
    seed_dir = tmp_path / "seed_42"
    seed_dir.mkdir()
    frame = pd.DataFrame(
        {"model": ["lightgbm"] * 2, "label": [1, 0], "kind": ["positive", "hard"], "probability": [0.6, 0.2]}
    )
    frame.to_parquet(seed_dir / "oof_predictions.parquet", index=False)
    found, why = P.stored_oof(tmp_path, 42, "lightgbm")
    assert len(found) == 2 and why == "stored"
    assert P.stored_oof(tmp_path, 42, "random_forest") == (None, "stored file has no rows of random_forest")
    assert P.stored_oof(tmp_path, 1, "lightgbm") == (None, "no stored file")
    frame.drop(columns="kind").to_parquet(seed_dir / "oof_predictions.parquet", index=False)
    assert P.stored_oof(tmp_path, 42, "lightgbm") == (None, "stored file lacks kind")
    assert P.stored_oof(None, 42, "lightgbm") == (None, "no repeat set given")


# --------------------------------------------------------------------------- end to end


def test_stored_and_refitted_block_cv_give_the_same_figures(run):
    path, _, _, root = run
    inputs = P.read_rows(path)
    refitted = P.block_cv_frame(inputs, "random_forest", 42)
    repeat_set = root / "repeat_set"
    (repeat_set / "seed_42").mkdir(parents=True)
    refitted.to_parquet(repeat_set / "seed_42" / "oof_predictions.parquet", index=False)
    stored, why = P.stored_oof(repeat_set, 42, "random_forest")
    assert why == "stored"
    a = P.metrics(refitted["label"].to_numpy(), refitted["probability"].to_numpy(), refitted["kind"].to_numpy())
    b = P.metrics(stored["label"].to_numpy(), stored["probability"].to_numpy(), stored["kind"].to_numpy())
    assert a == b


def test_region_folds_train_without_the_held_out_fold(run):
    path, _, set_dir, _ = run
    inputs = P.read_rows(path)
    folds = P.region_folds(inputs, set_dir)
    assert sorted(folds) == list(range(N_OUTER))
    for train, test in folds.values():
        assert len(test) and not set(train) & set(test)
        assert not set(inputs.rows.groups[train]) & set(inputs.rows.groups[test])


def test_the_report_prints_every_protocol_and_the_kinds(run, capsys):
    path, _, set_dir, root = run
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest"]
    argv += ["--p1-seeds", "42,1", "--seeds", "42"]
    assert P.main(argv) == 0
    out = capsys.readouterr().out
    assert "negatives by kind:" in out
    assert "P1 random 75/25 split of the rows, groups ignored, 2 repeats" in out
    assert "P2 spatial block CV, groups whole, seeds 42 (refitted: no repeat set given)" in out
    assert "P3 held-out region folds" in out and "P3 region fold 0" in out
    for name in ("ROC AUC", "PR AUC", "accuracy at 0.5", "macro-F1 at 0.5", "accuracy at 0.4", "macro-F1 at 0.4"):
        assert name in out
    assert "ROC AUC of all positives against hard" in out
    assert "held-out negatives of that kind per run: mean" in out
    assert str(root) not in out and str(path) not in out


def test_without_random_negatives_the_report_says_what_a_paper_like_set_needs(run, capsys):
    path = run[0]
    kinds = P.read_rows(path).rows.clean["kind"].astype(str)
    lines = P.kind_lines(kinds[kinds != "random"].to_numpy(), np.zeros(int((kinds != "random").sum()), dtype=int))
    text = "\n".join(lines)
    assert "no random negatives" in text and "sampling strategy" in text

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Out-of-fold evaluation, group 1: the fold models and their probabilities survive training.

Unit tests on hand-built arrays pin the fold mechanics; the pipeline tests run the synthetic
scene through ``sample``, ``features`` and ``train`` and read back what training wrote.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from landrelease import oof, sampling
from landrelease.evaluation import fit_folds, spatial_block_labels, summarise_folds
from landrelease.model_store import ModelIntegrityError, _load_model
from landrelease.pipeline import Pipeline


def _forest():
    return RandomForestClassifier(n_estimators=30, random_state=0)


def _blocked_data(n: int = 240, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = (X["a"] + 0.3 * rng.normal(size=n) > 0).astype(int).to_numpy()
    groups = spatial_block_labels(rng.uniform(0, 10000, n), rng.uniform(0, 10000, n), 1000)
    return X, y, groups


def _frame(X, y):
    """A training table: every one carries the sample's coordinates beside its features."""
    return X.assign(sample_id=np.arange(len(y)), label=y, label_state="positive", kind="positive", x=0.0, y=0.0)


# --------------------------------------------------------------------------- fold mechanics


def test_each_out_of_fold_probability_is_the_held_out_models_prediction():
    X, y, groups = _blocked_data()
    run = fit_folds(_forest, X, y, groups, n_splits=4)

    splits = list(GroupKFold(n_splits=4).split(np.zeros(len(y)), y, groups))
    assert [fit.fold for fit in run.fits] == [0, 1, 2, 3]
    for fit in run.fits:
        train_idx, test_idx = splits[fit.fold]
        independent = _forest().fit(X.iloc[train_idx], y[train_idx])
        np.testing.assert_array_equal(fit.test_idx, test_idx)
        np.testing.assert_allclose(
            fit.probability, independent.predict_proba(X.iloc[test_idx])[:, 1], rtol=0, atol=1e-12
        )


def test_the_summary_of_the_fold_fits_is_what_cross_validation_reports():
    from landrelease.evaluation import spatial_cross_validate

    X, y, groups = _blocked_data()
    assert summarise_folds(fit_folds(_forest, X, y, groups, n_splits=4)) == spatial_cross_validate(
        _forest, X, y, groups, n_splits=4
    )


def test_a_single_class_fold_has_no_rows_and_is_counted():
    # Four groups of ten, each its own fold: group 0 all positive and group 1 all negative leave
    # their folds' test halves single-class, so only folds 2 and 3 are scored.
    y = np.array([1] * 10 + [0] * 10 + [1, 0] * 5 + [0, 1] * 5)
    groups = np.repeat([0, 1, 2, 3], 10)
    X = pd.DataFrame({"a": y + np.linspace(0, 0.1, 40), "b": np.linspace(0, 1, 40)})
    run = fit_folds(_forest, X, y, groups, n_splits=4)

    frame = oof.oof_frame(run, _frame(X, y), "random_forest", "run-1")
    skipped_rows = np.concatenate([idx for _, idx in run.skipped])
    assert sorted(len(idx) for _, idx in run.skipped) == [10, 10]
    assert len(frame) == 20
    assert frame["sample_id"].is_unique
    assert not set(frame["sample_id"]) & set(skipped_rows.tolist())

    located = _frame(X, y).assign(x=groups * 1000.0 + 500.0, y=500.0)  # one 1 km block per group
    assignment = oof.fold_assignment(run, located, (0.0, 0.0), 1000.0, "run-1")
    assert assignment["rows_in_skipped_folds"] == 20
    assert len(assignment["skipped_folds"]) == 2


def test_every_scored_row_appears_once_per_model():
    X, y, groups = _blocked_data()
    run = fit_folds(_forest, X, y, groups, n_splits=4)
    frame = oof.oof_frame(run, _frame(X, y), "random_forest", "run-1")
    assert sorted(frame["sample_id"]) == list(range(len(y)))
    assert set(frame.columns) == {
        "run_id", "model", "fold", "sample_id", "label", "label_state", "kind", "x", "y", "probability"
    }  # fmt: skip


# --------------------------------------------------------------------------- through training


@pytest.fixture
def trained(scene):
    pipe = Pipeline(scene)
    features = pipe.run_features(pipe.run_sampling())
    pipe.run_training(features)
    return scene, pipe, features


def test_training_writes_the_out_of_fold_probabilities_under_the_run_id(trained):
    scene, _, _ = trained
    frame = pd.read_parquet(scene.path("oof_predictions"))
    metrics = json.loads(scene.path("metrics").read_text())

    assert set(frame["run_id"]) == {metrics["run_id"]}
    assert set(frame["model"]) == set(scene.models.enabled)
    assert set(frame.columns) == {
        "run_id", "model", "fold", "sample_id", "label", "label_state", "kind", "x", "y", "probability"
    }  # fmt: skip
    for name in scene.models.enabled:
        rows = frame[frame["model"] == name]
        assert rows["sample_id"].is_unique
        scored = sum(
            int(f["confusion_matrix"][k])
            for f in metrics["models"][name]["cv"]["folds"]
            for k in ("tp", "fp", "tn", "fn")
        )
        assert len(rows) == scored


def test_each_persisted_fold_model_reproduces_its_out_of_fold_probabilities(trained):
    scene, _, features = trained
    frame = pd.read_parquet(scene.path("oof_predictions"))
    folds_dir = scene.path("models") / oof.FOLDS_DIR
    for (name, fold), rows in frame.groupby(["model", "fold"]):
        bundle = _load_model(folds_dir / f"{name}_fold{fold}.joblib")
        assert bundle["fold"] == fold
        assert bundle["run_id"] == rows["run_id"].iloc[0]
        X = features.set_index("sample_id").loc[rows["sample_id"], bundle["feature_columns"]]
        np.testing.assert_allclose(bundle["model"].positive_proba(X), rows["probability"], rtol=0, atol=1e-12)


def test_a_tampered_fold_model_is_refused(trained):
    scene, _, _ = trained
    paths = sorted((scene.path("models") / oof.FOLDS_DIR).glob("*.joblib"))
    assert paths
    for path in paths:
        assert path.with_suffix(path.suffix + ".sha256").exists(), path
    paths[0].write_bytes(paths[0].read_bytes() + b"\x00")
    with pytest.raises(ModelIntegrityError, match="does not match its recorded digest"):
        _load_model(paths[0])


def test_the_fold_is_the_one_cross_validation_used_not_the_recorded_column(scene):
    pipe = Pipeline(scene)
    features = pipe.run_features(pipe.run_sampling())
    tampered = features.assign(**{sampling.FOLD_COL: 99})
    pipe.run_training(tampered)

    frame = pd.read_parquet(scene.path("oof_predictions"))
    groups = features[sampling.GROUP_COL].to_numpy()
    y = features[sampling.LABEL_COL].to_numpy()
    expected = np.full(len(features), -1)
    for number, (_, test_idx) in enumerate(
        GroupKFold(n_splits=scene.evaluation.n_splits).split(np.zeros(len(y)), y, groups)
    ):
        expected[test_idx] = number
    by_sample = dict(zip(features["sample_id"], expected))
    assert 99 not in set(frame["fold"])
    assert all(by_sample[s] == f for s, f in zip(frame["sample_id"], frame["fold"]))


def test_the_assignment_reproduces_every_sample_block_from_its_anchor(trained):
    scene, _, features = trained
    assignment = json.loads((scene.path("models") / oof.FOLDS_DIR / oof.ASSIGNMENT_NAME).read_text())
    ax, ay = assignment["anchor"]
    size = assignment["block_size_m"]
    cells = list(
        zip(
            np.floor((features["x"] - ax) / size).astype(int),
            np.floor((features["y"] - ay) / size).astype(int),
        )
    )
    # one recorded block id per grid cell and one grid cell per block id: the same partition
    cell_to_block = {}
    for cell, block in zip(cells, features[sampling.BLOCK_COL]):
        assert cell_to_block.setdefault(cell, block) == block
    assert len(set(cell_to_block.values())) == features[sampling.BLOCK_COL].nunique()

    fold_of_block = {(bx, by): fold for bx, by, fold in assignment["blocks"]}
    frame = pd.read_parquet(scene.path("oof_predictions"))
    fold_of_sample = dict(zip(frame["sample_id"], frame["fold"]))
    for sample_id, cell in zip(features["sample_id"], cells):
        if sample_id in fold_of_sample:
            assert fold_of_block[cell] == fold_of_sample[sample_id]
    assert assignment["run_id"] == json.loads(scene.path("metrics").read_text())["run_id"]
    assert assignment["records"], "record keys reach the assignment"

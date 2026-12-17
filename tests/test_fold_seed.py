# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``evaluation.fold_seed`` and ``models.seed``: unset, every fold and prediction is what it was; set, they move.

The golden values below were captured from the code **before** the two settings existed (2026-11-23), on the
conftest scene with four models (random forest, logistic regression, LightGBM, XGBoost), small enough to train in
seconds. A change that moves them changes what an unseeded run - a reference run among them - reports.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging

import numpy as np
import pandas as pd
import pytest
from conftest import _small_config_dict
from sklearn.model_selection import GroupKFold

from landrelease import evaluation as E
from landrelease import folds, sampling, synthetic
from landrelease.config import Config
from landrelease.models import _resolve_params, build_model, model_seed
from landrelease.pipeline import Pipeline, _development_fingerprint

#: Captured from the code before the change; see the module docstring.
GOLDEN = {
    "n_rows": 144,
    "folds_sha": "4c5e6eaa9b06e2213c760eed4054e2540535381fce4c8cf1c05f7d4e79611402",
    "fold_counts": [48, 48, 48],
    "oof_lightgbm": "4be960fd57cccbfac16784f20909fa8a3b2c47a8d242bbf8787de136e4b20f87",
    "oof_logistic_regression": "bb9c8a57d274553090a04c4285ade14974c9d54ea3677297e3e7511d9039663b",
    "oof_random_forest": "404f590414bddd3f17f077852314b24bb916e9d14df03eb47d4a9c2fa714de3a",
    "oof_xgboost": "1c4f8ec3550f16406f97c416494f0e4ab59b386eef4fc7651406786f8f786ad6",
}
#: The settings fingerprint of the conftest config, captured before the change.
GOLDEN_FINGERPRINT = "c0df1779b3b44701"

FOUR_MODELS = ["random_forest", "logistic_regression", "lightgbm", "xgboost"]


def _four_model_dict() -> dict:
    d = _small_config_dict()
    d["models"]["enabled"] = list(FOUR_MODELS)
    d["models"]["lightgbm"] = {"n_estimators": 50, "learning_rate": 0.05, "num_leaves": 7, "class_weight": "balanced"}
    d["models"]["xgboost"] = {"n_estimators": 50, "learning_rate": 0.1, "max_depth": 3}
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    return d


def _train(tmp_path, d: dict) -> tuple[Config, pd.DataFrame, pd.DataFrame]:
    cfg = Config.from_dict(d, root=tmp_path)
    synthetic.generate(cfg)
    pipe = Pipeline(cfg)
    samples = pipe.run_sampling()
    pipe.run_training(pipe.run_features(samples))
    oof = pd.read_parquet(cfg.path("oof_predictions")).sort_values(["model", "sample_id"])
    return cfg, samples, oof


def _folds_sha(samples: pd.DataFrame) -> str:
    column = np.ascontiguousarray(samples[sampling.FOLD_COL].to_numpy(), dtype=np.int64)
    return hashlib.sha256(column.tobytes()).hexdigest()


def _oof_sha(part: pd.DataFrame) -> str:
    return hashlib.sha256(np.round(part["probability"].to_numpy(), 10).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def unseeded(tmp_path_factory):
    logging.disable(logging.WARNING)
    try:
        return _train(tmp_path_factory.mktemp("unseeded"), _four_model_dict())
    finally:
        logging.disable(logging.NOTSET)


# --------------------------------------------------------------------------- unset: today's behaviour


def test_unset_seeds_keep_the_folds_of_today(unseeded):
    _, samples, _ = unseeded
    assert len(samples) == GOLDEN["n_rows"]
    assert _folds_sha(samples) == GOLDEN["folds_sha"]
    assert np.unique(samples[sampling.FOLD_COL], return_counts=True)[1].tolist() == GOLDEN["fold_counts"]


@pytest.mark.parametrize("model", FOUR_MODELS)
def test_unset_seeds_keep_the_out_of_fold_probabilities_of_today(unseeded, model):
    _, _, oof = unseeded
    assert _oof_sha(oof[oof["model"] == model]) == GOLDEN[f"oof_{model}"]


def test_unset_fold_seed_is_group_k_fold_exactly():
    rng = np.random.default_rng(3)
    groups = rng.integers(0, 40, size=400)
    y = rng.integers(0, 2, size=400)
    expected = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups))
    got = list(folds.split_indices(groups, y, 5, fold_seed=None))
    assert len(got) == len(expected)
    for (train_a, test_a), (train_b, test_b) in zip(got, expected, strict=True):
        assert np.array_equal(train_a, train_b) and np.array_equal(test_a, test_b)


def test_unset_model_seed_is_the_project_seed(cfg):
    assert model_seed(cfg) == cfg.project.seed
    assert _resolve_params(cfg, "random_forest")["random_state"] == cfg.project.seed


def test_the_fingerprint_of_a_config_without_the_new_keys_is_unchanged(cfg):
    assert _development_fingerprint(cfg) == GOLDEN_FINGERPRINT


# --------------------------------------------------------------------------- set: the seeded rule


def _groups_and_labels(n_groups: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 12, size=n_groups)
    groups = np.repeat(np.arange(n_groups), sizes)
    y = rng.integers(0, 2, size=len(groups))
    return groups, y


def _fold_of(groups: np.ndarray, y: np.ndarray, seed: int, n_splits: int = 5) -> np.ndarray:
    out = np.full(len(groups), -1)
    for number, (_, test_idx) in enumerate(folds.split_indices(groups, y, n_splits, fold_seed=seed)):
        out[test_idx] = number
    return out


def test_the_same_fold_seed_gives_the_same_folds_and_another_seed_others():
    groups, y = _groups_and_labels()
    assert np.array_equal(_fold_of(groups, y, 7), _fold_of(groups, y, 7))
    assert not np.array_equal(_fold_of(groups, y, 7), _fold_of(groups, y, 8))


@pytest.mark.parametrize("seed", [0, 1, 42, 2**32 - 1])
def test_seeded_folds_keep_groups_whole_cover_every_row_and_stay_balanced(seed):
    groups, y = _groups_and_labels()
    fold = _fold_of(groups, y, seed)
    assert (fold >= 0).all()
    for g in np.unique(groups):
        assert len(np.unique(fold[groups == g])) == 1
    rows = np.bincount(fold, minlength=5)
    assert rows.max() - rows.min() <= np.bincount(groups).max()


def test_seeded_split_is_a_partition_with_disjoint_halves():
    groups, y = _groups_and_labels()
    seen = []
    for train_idx, test_idx in folds.split_indices(groups, y, 5, fold_seed=11):
        assert not set(train_idx) & set(test_idx)
        assert len(train_idx) + len(test_idx) == len(groups)
        seen.extend(test_idx.tolist())
    assert sorted(seen) == list(range(len(groups)))


def test_fold_labels_and_fit_folds_iterate_the_same_seeded_split():
    groups, y = _groups_and_labels()
    X = pd.DataFrame({"a": np.random.default_rng(0).normal(size=len(y))})
    labels = E.fold_labels(groups, y, 5, fold_seed=5)
    from sklearn.linear_model import LogisticRegression

    run = E.fit_folds(LogisticRegression, X, y, groups, n_splits=5, fold_seed=5)
    for fit in run.fits:
        assert (labels[fit.test_idx] == fit.fold).all()
    assert sum(len(fit.test_idx) for fit in run.fits) + sum(len(i) for _, i in run.skipped) == len(y)


def test_inner_fold_seed_depends_on_the_fold_seed_and_the_outer_index():
    seeds = {folds.inner_fold_seed(s, o) for s in (1, 2) for o in range(5)}
    assert len(seeds) == 10
    assert folds.inner_fold_seed(1, 3) == folds.inner_fold_seed(1, 3)
    assert folds.inner_fold_seed(None, 3) == folds.inner_fold_seed(0, 3)
    assert all(0 <= s < 2**32 for s in seeds)


# --------------------------------------------------------------------------- config and where each seed goes


def test_config_reads_both_seeds_and_leaves_them_unset_by_default(tmp_path):
    d = _small_config_dict()
    assert Config.from_dict(d, root=tmp_path).evaluation.fold_seed is None
    assert Config.from_dict(d, root=tmp_path).models.seed is None
    d["evaluation"]["fold_seed"] = 9
    d["models"]["seed"] = 9
    cfg = Config.from_dict(d, root=tmp_path)
    assert cfg.evaluation.fold_seed == 9 and cfg.models.seed == 9
    assert "seed" not in cfg.models.params, "models.seed must not be read as a model named 'seed'"


@pytest.mark.parametrize("section", ["evaluation", "models"])
@pytest.mark.parametrize("value", [-1, 2**32, 1.5, True, "1"])
def test_a_seed_outside_its_bounds_is_refused(tmp_path, section, value):
    d = _small_config_dict()
    d[section]["fold_seed" if section == "evaluation" else "seed"] = value
    with pytest.raises(ValueError, match="seed"):
        Config.from_dict(d, root=tmp_path)


def test_models_seed_reaches_random_state_and_random_seed(tmp_path):
    d = _small_config_dict()
    d["models"]["seed"] = 123
    cfg = Config.from_dict(d, root=tmp_path)
    assert model_seed(cfg) == 123
    assert _resolve_params(cfg, "random_forest")["random_state"] == 123
    assert _resolve_params(cfg, "catboost")["random_seed"] == 123
    assert build_model(cfg, "random_forest").estimator.random_state == 123


def test_a_seed_named_in_the_model_block_still_wins(tmp_path):
    d = _small_config_dict()
    d["models"]["seed"] = 123
    d["models"]["random_forest"]["random_state"] = 5
    assert _resolve_params(Config.from_dict(d, root=tmp_path), "random_forest")["random_state"] == 5


def test_the_project_seed_alone_decides_the_samples(tmp_path):
    shas = []
    for model_seed_value in (None, 77):
        d = _small_config_dict()
        if model_seed_value is not None:
            d["models"]["seed"] = model_seed_value
            d["evaluation"]["fold_seed"] = model_seed_value
        cfg = Config.from_dict(d, root=tmp_path / str(model_seed_value))
        synthetic.generate(cfg)
        samples = sampling.build_samples(cfg)
        table = samples.drop(columns="geometry").astype(str)  # the records column holds lists
        shas.append(pd.util.hash_pandas_object(table, index=False).sum())
    assert shas[0] == shas[1]


def test_permutation_importance_follows_the_model_seed(tmp_path, monkeypatch):
    d = _small_config_dict()
    d["models"]["seed"] = 31
    d["evaluation"]["permutation_importance"] = {"enabled": True, "n_repeats": 1}
    cfg = Config.from_dict(d, root=tmp_path)
    synthetic.generate(cfg)
    seen: list[int] = []
    original = E.fit_folds

    def spy(*args, **kwargs):
        seen.append(kwargs["seed"])
        return original(*args, **kwargs)

    monkeypatch.setattr(E, "fit_folds", spy)
    pipe = Pipeline(cfg)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    assert seen == [31]


def test_a_seeded_run_folds_its_samples_with_the_fold_seed(tmp_path):
    d = _small_config_dict()
    d["evaluation"]["fold_seed"] = 4
    cfg = Config.from_dict(d, root=tmp_path)
    synthetic.generate(cfg)
    samples = Pipeline(cfg).run_sampling()
    expected = E.fold_labels(
        samples[sampling.GROUP_COL].to_numpy(), samples[sampling.LABEL_COL].to_numpy(), 3, fold_seed=4
    )
    assert np.array_equal(samples[sampling.FOLD_COL].to_numpy(), expected)


def test_the_new_keys_enter_the_fingerprint_only_when_set(cfg):
    seeded = dataclasses.replace(cfg, evaluation=dataclasses.replace(cfg.evaluation, fold_seed=1))
    assert _development_fingerprint(seeded) != _development_fingerprint(cfg)
    reseeded = dataclasses.replace(cfg, models=dataclasses.replace(cfg.models, seed=1))
    assert _development_fingerprint(reseeded) != _development_fingerprint(cfg)

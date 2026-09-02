# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from landrelease.features import UNKNOWN, FeatureSpec, feature_spec
from landrelease.models import REGISTRY, Model, build_estimator, build_model, build_preprocessor, get_model
from landrelease.nn import GCNClassifier


def _toy_frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            # dist_a is monotone in the signal, so the label is genuinely learnable from it
            "dist_a": signal * 100.0 + rng.normal(0, 5.0, size=n),
            "dist_b": rng.normal(size=n) * 10,
            "cat_c": rng.choice(["x", "y", "z"], size=n),
        }
    )
    frame.loc[frame.index[:5], "dist_b"] = np.nan  # exercise the imputer
    y = (signal > 0).astype(int)
    coords = rng.uniform(0, 1000, size=(n, 2))
    spec = FeatureSpec(numeric=["dist_a", "dist_b"], categorical=["cat_c"])
    return frame, y, coords, spec


def test_registry_and_unknown_model():
    assert {"logistic_regression", "random_forest", "fnn", "gnn", "gnn_weighted"} <= set(REGISTRY)
    with pytest.raises(ValueError, match="Unknown model"):
        build_estimator("does_not_exist")
    from landrelease.config import Config

    with pytest.raises(ValueError, match="Unknown model"):
        build_model(Config.from_dict({}, root="."), "does_not_exist")


def test_get_model_is_the_historical_alias():
    assert get_model is build_estimator
    assert isinstance(get_model("random_forest", n_estimators=10), RandomForestClassifier)


def test_build_model_injects_defaults_seed_and_config_overrides(cfg):
    model = build_model(cfg, "random_forest")
    assert isinstance(model, Model)
    assert isinstance(model.estimator, RandomForestClassifier)
    assert model.estimator.random_state == cfg.project.seed
    assert model.estimator.class_weight == "balanced"
    assert model.estimator.n_estimators == 60  # from the config, not the 500 default
    # an empty YAML value (max_depth:) is dropped rather than passed through
    assert "max_depth" not in cfg.models.get_params("random_forest")


def test_graph_settings_reach_the_gnn_models(cfg):
    plain = build_model(cfg, "gnn")
    weighted = build_model(cfg, "gnn_weighted")
    assert isinstance(plain.estimator, GCNClassifier)
    # "GNN" is the unweighted neighbour connection; "GNN with weights" uses the distances
    assert plain.estimator.weight == "none"
    assert weighted.estimator.weight == cfg.graph.weight
    assert weighted.estimator.k == cfg.graph.k
    assert weighted.estimator.weight_scale_m == cfg.graph.weight_scale_m
    assert plain.requires_coords and weighted.requires_coords


def test_only_the_scaling_models_are_scaled(cfg):
    assert not REGISTRY["random_forest"]["scale"]
    assert REGISTRY["logistic_regression"]["scale"]
    assert REGISTRY["fnn"]["scale"]
    lr = build_model(cfg, "logistic_regression")
    assert isinstance(lr.estimator, LogisticRegression)
    numeric_pipeline = next(t for name, t, _ in lr.preprocessor.transformers if name == "num")
    assert "scale" in numeric_pipeline.named_steps
    rf_numeric = next(t for name, t, _ in build_model(cfg, "random_forest").preprocessor.transformers if name == "num")
    assert "scale" not in rf_numeric.named_steps


def test_feature_set_selection_changes_the_spec(cfg):
    assert len(build_model(cfg, "random_forest", "base").spec) == 7
    assert len(build_model(cfg, "random_forest", "expanded").spec) == 18


def test_preprocessor_imputes_and_one_hot_encodes():
    frame, _, _, spec = _toy_frame()
    pre = build_preprocessor(spec, scale=True)
    matrix = pre.fit_transform(frame)
    assert np.isfinite(matrix).all()
    # two numeric columns plus one one-hot column per category
    assert matrix.shape == (len(frame), 2 + 3)
    assert matrix[:, 0].mean() == pytest.approx(0.0, abs=1e-9)
    assert matrix[:, 0].std() == pytest.approx(1.0, abs=1e-9)


def test_unseen_category_at_predict_time_is_ignored_not_fatal():
    frame, y, _, spec = _toy_frame()
    model = Model(
        name="random_forest",
        estimator=RandomForestClassifier(n_estimators=10, random_state=0),
        spec=spec,
        preprocessor=build_preprocessor(spec, scale=False),
    ).fit(frame, y)
    unseen = frame.copy()
    unseen["cat_c"] = "a_province_not_in_training"
    assert model.positive_proba(unseen).shape == (len(frame),)


@pytest.mark.parametrize("name", ["random_forest", "logistic_regression", "fnn", "gnn", "gnn_weighted"])
def test_every_model_fits_and_predicts_calibrated_probabilities(cfg, name):
    frame, y, coords, spec = _toy_frame()
    model = build_model(cfg, name)
    model = dataclasses.replace(model, spec=spec, preprocessor=build_preprocessor(spec, REGISTRY[name]["scale"]))
    model.fit(frame, y, coords=coords)

    proba = model.predict_proba(frame, coords)
    assert proba.shape == (len(frame), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)

    positive = model.positive_proba(frame, coords)
    assert ((positive >= 0.0) & (positive <= 1.0)).all()
    # the toy label is a clean function of dist_a, so every model should beat chance
    assert roc_auc_score(y, positive) > 0.85


def test_coordinate_requiring_models_refuse_to_run_blind(cfg):
    frame, y, _, spec = _toy_frame()
    model = build_model(cfg, "gnn")
    model = dataclasses.replace(model, spec=spec, preprocessor=build_preprocessor(spec, True))
    with pytest.raises(ValueError, match="coordinates"):
        model.fit(frame, y)


def test_model_rejects_a_frame_missing_columns(cfg):
    frame, y, _, spec = _toy_frame()
    model = build_model(cfg, "random_forest")
    model = dataclasses.replace(model, spec=spec, preprocessor=build_preprocessor(spec, False))
    with pytest.raises(KeyError, match="dist_b"):
        model.fit(frame.drop(columns=["dist_b"]), y)


def test_encoded_feature_names_expand_categoricals():
    frame, y, _, spec = _toy_frame()
    model = Model(
        name="random_forest",
        estimator=RandomForestClassifier(n_estimators=5, random_state=0),
        spec=spec,
        preprocessor=build_preprocessor(spec, scale=False),
    ).fit(frame, y)
    names = model.encoded_feature_names()
    assert "dist_a" in names
    assert any(n.startswith("cat_c") for n in names)
    assert len(names) == len(model.estimator.feature_importances_)


def test_build_lightgbm_if_available(cfg):
    lgbm = pytest.importorskip("lightgbm")
    models = dataclasses.replace(
        cfg.models, enabled=["lightgbm"], params={"lightgbm": {"n_estimators": 20, "num_leaves": 7}}
    )
    model = build_model(dataclasses.replace(cfg, models=models), "lightgbm")
    assert isinstance(model.estimator, lgbm.LGBMClassifier)
    assert model.estimator.n_estimators == 20


def test_unknown_placeholder_is_shared_with_the_feature_builder(cfg):
    assert UNKNOWN == "unknown"
    assert feature_spec(cfg, "expanded").categorical

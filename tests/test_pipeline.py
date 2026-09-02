# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import json

import joblib
import numpy as np
import pytest

from landrelease import io
from landrelease.config import StudyAreaCfg
from landrelease.evaluation import RISK_LEVELS
from landrelease.pipeline import Pipeline


def test_run_all_produces_artifacts(scene):
    cfg = scene
    result = Pipeline(cfg).run_all()

    assert cfg.path("samples").exists()
    assert cfg.path("features").exists()
    assert cfg.path("metrics").exists()
    assert result.model_paths["random_forest"].exists()
    assert result.predictions_path is not None and result.predictions_path.exists()

    metrics = json.loads(cfg.path("metrics").read_text())
    assert 0.5 < metrics["random_forest"]["mean"]["roc_auc"] <= 1.0

    preds = io.read_vec(result.predictions_path)
    valid = preds["risk"].dropna()
    assert len(valid) > 0
    assert valid.between(0.0, 1.0).all()


def test_predictions_carry_the_five_risk_bands(scene):
    result = Pipeline(scene).run_all()
    preds = io.read_vec(result.predictions_path)
    assert {"risk", "risk_level", "risk_label", "model"} <= set(preds.columns)
    labels = set(preds["risk_label"].dropna().unique())
    assert labels <= set(RISK_LEVELS)
    # the band must agree with the probability and the configured cut-offs
    thresholds = scene.evaluation.risk_thresholds
    valid = preds.dropna(subset=["risk"])
    expected = np.digitize(valid["risk"].to_numpy(), thresholds)
    assert (valid["risk_level"].to_numpy() == expected).all()


def test_model_bundle_records_provenance(scene):
    result = Pipeline(scene).run_training(Pipeline(scene).run_features(Pipeline(scene).run_sampling()))
    bundle = joblib.load(result.model_paths["random_forest"])
    assert bundle["model_name"] == "random_forest"
    assert bundle["feature_set"] == "expanded"
    assert len(bundle["feature_columns"]) == 18
    assert bundle["crs"].startswith("EPSG:")
    assert bundle["n_positives"] > 0
    assert bundle["created_utc"].endswith("+00:00")  # timezone-aware, not a naive utcnow()
    assert bundle["landrelease_version"]


def test_stages_can_run_independently(scene):
    pipe = Pipeline(scene)
    samples = pipe.run_sampling()
    assert len(samples) > 0
    feats = pipe.run_features()
    assert len(feats) == len(samples)
    result = pipe.run_training()
    assert "random_forest" in result.metrics
    assert pipe.run_predict().exists()


@pytest.mark.parametrize("model_name", ["random_forest", "gnn_weighted"])
def test_chunked_prediction_matches_a_single_pass(scene, model_name):
    """The chunk size is a memory knob; it must not change a single probability.

    The graph models are the ones this can bite: their neighbourhood is built over the points
    handed to them at once, so scoring chunk by chunk would make a cell's risk depend on which
    chunk it landed in.
    """
    cfg = dataclasses.replace(
        scene,
        models=dataclasses.replace(scene.models, enabled=[model_name]),
        predict=dataclasses.replace(scene.predict, chunk_size=17),
    )
    pipe = Pipeline(cfg)
    pipe.run_sampling()
    pipe.run_features()
    pipe.run_training()
    chunked = io.read_vec(pipe.run_predict(model_name))
    assert cfg.predict.chunk_size < len(chunked), "the fixture must actually exercise chunking"

    big = dataclasses.replace(cfg, predict=dataclasses.replace(cfg.predict, chunk_size=1_000_000))
    single = io.read_vec(Pipeline(big).run_predict(model_name))

    assert len(chunked) == len(single)
    assert np.allclose(chunked["risk"].to_numpy(), single["risk"].to_numpy(), equal_nan=True)


def test_training_on_the_base_feature_set_uses_seven_features(scene):
    pipe = Pipeline(scene)
    pipe.run_sampling()
    features = pipe.run_features()
    result = pipe.run_training(features, feature_set="base")
    bundle = joblib.load(result.model_paths["random_forest"])
    assert bundle["feature_set"] == "base"
    assert len(bundle["feature_columns"]) == 7


def test_run_experiments_covers_every_axis_of_the_paper(scene):
    minx, miny = scene.synthetic.bounds[0], scene.synthetic.bounds[1]
    cfg = dataclasses.replace(
        scene,
        models=dataclasses.replace(scene.models, enabled=["random_forest"]),
        evaluation=dataclasses.replace(
            scene.evaluation,
            study_areas=[
                StudyAreaCfg(
                    name="SA1",
                    bounds=[minx, miny, minx + 8000, miny + 8000],
                    description="a quarter of the scene, held out entirely",
                )
            ],
        ),
    )
    pipe = Pipeline(cfg)
    pipe.run_sampling()
    features = pipe.run_features()
    report = pipe.run_experiments(features, holdout=True)

    assert set(report["feature_sets"]) == {"base", "expanded"}
    assert report["feature_sets"]["base"]["n_features"] == 7
    assert report["feature_sets"]["expanded"]["n_features"] == 18
    assert report["strategy_matrix"]["random_forest"]
    assert report["study_areas"]["evaluated"] is True
    assert "SA1" in report["study_areas"]["areas"]
    assert report["diagnostics"]["vif"]
    assert report["diagnostics"]["impurity_importance"]["random_forest"]
    assert cfg.path("experiments").exists()
    # the report must survive a JSON round trip (numpy types, inf, Paths)
    json.loads(cfg.path("experiments").read_text())


def test_single_class_training_data_is_rejected(scene):
    pipe = Pipeline(scene)
    pipe.run_sampling()
    features = pipe.run_features()
    positives_only = features[features["label"] == 1]
    with pytest.raises(ValueError, match="single class"):
        pipe.run_training(positives_only)


def test_feature_table_missing_a_column_is_reported(scene):
    pipe = Pipeline(scene)
    pipe.run_sampling()
    features = pipe.run_features().drop(columns=["dist_roads"])
    with pytest.raises(KeyError, match="dist_roads"):
        pipe.run_training(features)


def test_cli_run_all(scene):
    import yaml

    from landrelease.cli import main

    cfg_path = scene.root / "configs" / "test.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(scene.raw))

    assert main(["run-all", "--config", str(cfg_path)]) == 0
    assert scene.path("predictions").exists()


def test_cli_experiment(scene):
    import yaml

    from landrelease.cli import main

    cfg_path = scene.root / "configs" / "test.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(scene.raw))

    assert main(["sample", "--config", str(cfg_path)]) == 0
    assert main(["features", "--config", str(cfg_path)]) == 0
    assert main(["train", "--config", str(cfg_path), "--feature-set", "base"]) == 0
    assert main(["experiment", "--config", str(cfg_path)]) == 0
    assert scene.path("experiments").exists()


def test_study_area_bounds_are_reprojected_from_lon_lat(scene):
    """The paper states its study areas in degrees; they must land in the metric CRS."""
    pipe = Pipeline(scene)
    metric = StudyAreaCfg(name="M", bounds=[400000, 3700000, 410000, 3710000])
    assert pipe._area_bounds(metric) == [400000.0, 3700000.0, 410000.0, 3710000.0]

    degrees = StudyAreaCfg(name="SA2", bounds=[68.17, 35.29, 68.37, 35.46], crs="EPSG:4326")
    bounds = pipe._area_bounds(degrees)
    assert all(abs(v) > 1000 for v in bounds), f"still in degrees: {bounds}"
    assert bounds[0] < bounds[2] and bounds[1] < bounds[3]
    # the bounds must contain every corner of the requested lon/lat rectangle
    import geopandas as gpd
    from shapely.geometry import Point

    corners = gpd.GeoSeries(
        [Point(68.17, 35.29), Point(68.37, 35.29), Point(68.17, 35.46), Point(68.37, 35.46)],
        crs="EPSG:4326",
    ).to_crs(pipe.crs)
    assert bounds[0] <= min(corners.x) + 1e-6 and bounds[2] >= max(corners.x) - 1e-6
    assert bounds[1] <= min(corners.y) + 1e-6 and bounds[3] >= max(corners.y) - 1e-6


def test_study_area_bounds_cover_a_box_straddling_the_central_meridian(scene):
    """Corner-only reprojection under-covers here: the northing extremum is mid-edge."""
    pipe = Pipeline(scene)
    area = StudyAreaCfg(name="straddle", bounds=[68.5, 35.0, 69.5, 35.5], crs="EPSG:4326")
    bounds = pipe._area_bounds(area)

    import geopandas as gpd
    import shapely

    dense = gpd.GeoSeries(
        [shapely.segmentize(shapely.box(68.5, 35.0, 69.5, 35.5), 0.002)], crs="EPSG:4326"
    ).to_crs(pipe.crs).total_bounds
    assert bounds[1] == pytest.approx(dense[1], abs=1.0)
    corner_only = gpd.GeoSeries([shapely.box(68.5, 35.0, 69.5, 35.5)], crs="EPSG:4326").to_crs(pipe.crs).total_bounds
    assert bounds[1] < corner_only[1] - 50, "densification made no difference; the guard is dead"


def test_importances_are_measured_on_held_out_data(scene):
    """Permuting a column on the rows a model was fitted on measures memorisation, not reliance.

    It also silently fails for the graph models, whose spatial context still holds the
    unpermuted copy of every training row.
    """
    pipe = Pipeline(scene)
    pipe.run_sampling()
    report = pipe.run_experiments(pipe.run_features())
    holdout = report["diagnostics"]["importance_holdout"]
    assert holdout["n_train"] > 0 and holdout["n_test"] > 0
    assert holdout["n_train"] + holdout["n_test"] == report["n_samples"]

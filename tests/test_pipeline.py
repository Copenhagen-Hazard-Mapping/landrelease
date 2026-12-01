# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pytest

from landrelease import evaluation as E
from landrelease import features as F
from landrelease import io, sampling
from landrelease.config import PermutationImportanceCfg, StudyAreaCfg
from landrelease.evaluation import RISK_LEVELS
from landrelease.paths import shown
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
    assert 0.5 < metrics["models"]["random_forest"]["cv"]["mean"]["roc_auc"] <= 1.0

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

    dense = (
        gpd.GeoSeries([shapely.segmentize(shapely.box(68.5, 35.0, 69.5, 35.5), 0.002)], crs="EPSG:4326")
        .to_crs(pipe.crs)
        .total_bounds
    )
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


def test_permutation_importance_is_skipped_on_a_single_class_block(featured):
    """ROC AUC is undefined on one class, so `experiment` says why there is no ranking instead of inventing one."""
    scene, features = featured
    pipe = Pipeline(scene)
    spec = F.feature_spec(scene, scene.features.feature_set)
    usable = np.flatnonzero(features[spec.columns].notna().any(axis=1).to_numpy())
    groups = pipe._block_groups(pipe._usable_rows(features, spec))
    _, held_out = E.blocked_holdout(groups, test_fraction=0.25, seed=scene.project.seed)
    features.iloc[usable[held_out], features.columns.get_loc(sampling.LABEL_COL)] = 0

    report = pipe.run_experiments(features)

    assert report["diagnostics"]["importance_holdout"]["n_test"] == int(held_out.sum())
    expected = {"random_forest": {"skipped": "held-out block has a single class"}}
    assert report["diagnostics"]["permutation_importance"] == expected
    assert _strict(scene.path("experiments"))["diagnostics"]["permutation_importance"] == expected


def test_permutation_importance_off_reaches_training_through_the_pipeline(featured):
    """`enabled: false` has to arrive at the cross-validation, not only be honoured by the function behind it."""
    scene, features = featured
    Pipeline(scene).run_training(features=features)
    assert "importance" in _strict(scene.path("metrics"))["models"]["random_forest"]["cv"], "the control must have it"

    off = dataclasses.replace(
        scene,
        evaluation=dataclasses.replace(
            scene.evaluation, permutation_importance=PermutationImportanceCfg(enabled=False)
        ),
    )
    Pipeline(off).run_training(features=features)

    assert "importance" not in _strict(off.path("metrics"))["models"]["random_forest"]["cv"]


# ------------------------------------------------------------------- evaluation artefacts


def _strict(path):
    """Parse the way a strict consumer would: `NaN` and `Infinity` are not JSON."""

    def refuse(constant):
        raise AssertionError(f"{path.name} contains the non-JSON literal {constant!r}")

    return json.loads(path.read_text(), parse_constant=refuse)


HEADER = ("run_id", "threshold", "risk_thresholds", "flagged_band_min", "positive_label_states", "caveats")


def test_both_artefacts_carry_the_header_and_parse_strictly(scene):
    pipe = Pipeline(scene)
    pipe.run_all()

    metrics = _strict(scene.path("metrics"))
    areal = _strict(scene.path("areal_metrics"))
    for key in HEADER:
        assert key in metrics, key
        assert key in areal, key
    assert metrics["flagged_band_min"] == "high"
    assert metrics["positive_label_states"], "mission principle 2: the label policy travels with the numbers"
    assert any("upper bound" in c for c in metrics["caveats"])


def test_a_separate_predict_pairs_with_the_training_run_that_made_the_model(featured):
    """The case a per-instance run id would fail: two processes, two Pipelines, one model."""
    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    metrics = _strict(scene.path("metrics"))

    Pipeline(scene).run_predict()  # a *different* Pipeline instance, as a second CLI call is
    areal = _strict(scene.path("areal_metrics"))

    for key in ("run_id", "threshold", "risk_thresholds", "flagged_band_min"):
        assert areal[key] == metrics[key], key


def test_changing_the_threshold_between_train_and_predict_is_refused(featured):
    """A YAML edit between the two commands would otherwise produce two operating points."""
    from landrelease.predict import OperatingPointError

    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    moved = dataclasses.replace(
        scene,
        evaluation=dataclasses.replace(scene.evaluation, risk_thresholds=[0.1, 0.2, 0.35, 0.6], threshold=0.35),
    )
    with pytest.raises(OperatingPointError, match="retrain"):
        Pipeline(moved).run_predict()


def test_a_bundle_without_an_operating_point_demands_a_retrain(featured):
    """A model trained before the operating point was recorded has metrics measured at an unrecorded
    threshold."""
    from landrelease.model_store import _load_model, _model_path, _write_model
    from landrelease.predict import OperatingPointError

    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    path = _model_path(scene.path("models"), "random_forest")
    bundle = _load_model(path)
    for key in ("run_id", "threshold", "risk_thresholds"):
        bundle.pop(key)
    _write_model(bundle, path)

    with pytest.raises(OperatingPointError, match="retrain required"):
        Pipeline(scene).run_predict()


def test_a_workspace_without_a_hazard_layer_still_gets_an_areal_file(featured):
    """No hazards is a finding, not a crash: the file says so, with the same header.

    The scene declares its metric CRS explicitly, as a deployment on a national grid does.
    With `crs_metric: auto` the CRS is derived from the hazard layer, so its absence stops the
    run well before the areal metrics - a different failure, and not the one under test.
    """
    scene, feats = featured
    scene = dataclasses.replace(scene, project=dataclasses.replace(scene.project, crs_metric="EPSG:32642"))
    Pipeline(scene).run_training(features=feats)
    scene.path("hazards").unlink()

    Pipeline(scene).run_predict()
    areal = _strict(scene.path("areal_metrics"))
    assert areal["status"] == "skipped"
    assert "hazard" in areal["reason"]
    for key in HEADER:  # the pairing test must pass on a skipped file too
        assert key in areal, key
    assert areal["run_id"] == _strict(scene.path("metrics"))["run_id"]


def test_the_writer_refuses_nan_and_leaves_no_file(cfg, tmp_path):
    """`NaN` is not JSON. A file a strict parser rejects is worse than no file at all."""
    target = tmp_path / "outputs" / "broken.json"
    with pytest.raises(ValueError):
        Pipeline(cfg)._write_json({"metric": float("nan")}, target)
    assert not target.exists(), "a refused serialisation must not leave a half-written artefact"


def test_the_metrics_envelope_holds_each_cv_fact_once(featured):
    """Pooled counts and fold counts live inside `cv`; nothing is copied out beside it.

    ``params`` (2026-11-23) is not a cross-validation fact: it records what the final model was built with.
    """
    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    model = _strict(scene.path("metrics"))["models"]["random_forest"]
    assert set(model) == {"cv", "impurity_importance", "params"}
    assert {"pooled", "confusion_matrix_total", "n_folds"} <= set(model["cv"])


def test_artefact_floats_are_rounded_at_the_boundary_only(cfg, tmp_path):
    """One rule for every float on the way out; nothing computed from them is rounded."""
    target = tmp_path / "outputs" / "rounded.json"
    payload = {
        "scalar": 1.0 / 3.0,
        "nested": {"deep": [0.1234567891, {"deeper": 2.0000000004}]},
        "untouched": {"count": 7, "name": "text", "flag": True},
    }
    Pipeline(cfg)._write_json(payload, target)
    written = json.loads(target.read_text())

    assert written["scalar"] == 0.333333
    assert written["nested"]["deep"][0] == 0.123457
    assert written["nested"]["deep"][1]["deeper"] == 2.0
    assert written["untouched"] == {"count": 7, "name": "text", "flag": True}
    # The payload itself is untouched: rounding happens on the way out, not in place.
    assert payload["scalar"] == 1.0 / 3.0


def test_a_ranking_is_ordered_before_it_is_rounded(cfg, tmp_path):
    """Rounding must never be able to reorder a ranking, only to shorten its numbers."""
    target = tmp_path / "outputs" / "ranking.json"
    ranking = [
        {"feature": "first", "value": 0.12345678},
        {"feature": "second", "value": 0.12345612},
    ]
    Pipeline(cfg)._write_json({"ranking": ranking}, target)
    written = json.loads(target.read_text())["ranking"]
    assert [entry["feature"] for entry in written] == ["first", "second"]
    assert written[0]["value"] == 0.123457 and written[1]["value"] == 0.123456


def test_the_run_id_is_a_fingerprint_and_a_whole_second_utc_stamp(cfg):
    run_id = Pipeline(cfg).run_id
    fingerprint, _, stamp = run_id.partition("-")
    assert len(fingerprint) == 16 and all(c in "0123456789abcdef" for c in fingerprint)
    assert re.fullmatch(r"\d{8}T\d{6}Z", stamp), run_id


def test_the_areal_header_states_which_hazards_it_scored_against(featured):
    """`positive_label_states` governs training positives, not what the areal metrics saw."""
    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    Pipeline(scene).run_predict()
    areal = _strict(scene.path("areal_metrics"))
    assert "label_state" in areal["hazard_filter"]
    assert areal["hazard_filter"] == _strict(scene.path("metrics"))["hazard_filter"]


def test_the_areal_artefact_declares_schema_version_2(featured):
    """`zero` left the areal targets, so polygon-level figures are not comparable with `/1`."""
    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    Pipeline(scene).run_predict()
    assert _strict(scene.path("areal_metrics"))["schema"] == "landrelease/areal_metrics/2"


def test_under_auto_the_crs_comes_from_the_hazard_layer(scene):
    """`auto` must still pick the UTM zone the hazards sit in."""
    assert scene.project.crs_metric == "auto"
    hazards = io.read_vec(scene.path("hazards"))
    from landrelease import crs as crs_mod

    assert Pipeline(scene).crs == crs_mod.utm_crs_for(hazards)


def test_under_an_explicit_crs_the_hazard_file_is_never_opened(scene, monkeypatch):
    """A deployment on a national grid should not need a hazard layer to resolve its CRS."""
    from landrelease import io as io_mod

    opened = []
    real = io_mod.read_vec
    monkeypatch.setattr(io_mod, "read_vec", lambda path, *a, **k: opened.append(Path(path)) or real(path, *a, **k))

    explicit = dataclasses.replace(scene, project=dataclasses.replace(scene.project, crs_metric="EPSG:32642"))
    assert Pipeline(explicit).crs == "EPSG:32642"
    assert not opened, f"resolving an explicit CRS opened {opened}"


# --------------------------------------------------------------------------- recorded inputs


def test_both_artefacts_record_every_input_key(featured):
    """Absent optional layers are `null`, not missing: "not configured" must be readable."""
    from landrelease.config import INPUT_KEYS

    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    Pipeline(scene).run_predict()

    for artefact in ("metrics", "areal_metrics"):
        recorded = _strict(scene.path(artefact))["resolved_inputs"]
        assert set(recorded) == set(INPUT_KEYS), f"{artefact} does not name every input key"
        assert recorded["hazards"] == shown(scene.path("hazards"), scene.root)  # relative to the workspace (L-14)

    scene.path("conflicts").unlink()
    Pipeline(scene).run_predict()
    after = _strict(scene.path("areal_metrics"))["resolved_inputs"]
    assert "conflicts" in after and after["conflicts"] is None


def test_no_run_artefact_holds_the_workspace_s_absolute_path(featured):
    """Model bundles, fold bundles and the metrics files name inputs relative to the workspace root (L-14).

    The config also carries a path-like value that only ``Config.raw`` holds (L-07): it reaches no artefact either.
    """
    scene, feats = featured
    raw_only = "/raw-only-marker-0f7c/notes/boundary_draft.gpkg"
    scene = dataclasses.replace(scene, raw={**scene.raw, "notes": {"draft_boundary": raw_only}})
    Pipeline(scene).run_training(features=feats)
    Pipeline(scene).run_predict()

    roots = {str(scene.root).encode(), str(scene.root.resolve()).encode(), raw_only.encode()}
    folders = {scene.path("metrics").parent, scene.path("models")}
    files = sorted({p for folder in folders for p in folder.rglob("*") if p.is_file()})
    assert any(p.suffix == ".joblib" for p in files) and any(p.name == "oof_metrics.json" for p in files)
    offenders = [p.relative_to(scene.root).as_posix() for p in files if any(r in p.read_bytes() for r in roots)]
    assert offenders == []


def test_the_digests_cover_hazards_and_boundary_and_match_the_files(featured):
    import hashlib

    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    digests = _strict(scene.path("metrics"))["input_digests"]

    assert set(digests) == {"hazards", "boundary"}
    for key, block in digests.items():
        path = scene.path(key)
        assert block["size_bytes"] == path.stat().st_size
        assert block["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_model_bundle_records_the_files_it_was_fitted_on(featured):
    from landrelease.model_store import _load_model, _model_path

    scene, feats = featured
    Pipeline(scene).run_training(features=feats)
    bundle = _load_model(_model_path(scene.path("models"), "random_forest"))

    assert bundle["resolved_inputs"]["hazards"] == shown(scene.path("hazards"), scene.root)  # relative (L-14)
    assert set(bundle["input_digests"]) == {"hazards", "boundary"}


def test_two_runs_on_different_hazard_files_share_a_run_id_and_differ_in_resolved_inputs(stem_cfg):
    """The problem this block exists to solve, stated as a test.

    `run_id` is a fingerprint of the method plus a timestamp; file paths are not in it. Declaring
    a layer by stem therefore makes it possible to read a different file under an identical id.
    The fingerprint half must match - the method did not change - while `resolved_inputs` shows
    the two runs apart.
    """
    from landrelease import synthetic
    from landrelease.pipeline import _development_fingerprint

    synthetic.generate(stem_cfg)
    raw = stem_cfg.path("hazards").parent
    first = raw / "hazards.gpkg"
    assert first.exists()

    # the same scene, read from a second file under the same stem
    second = raw / "hazards.geojson"
    io.write_vec(io.read_vec(first), second)

    a = Pipeline(stem_cfg)._input_provenance()[0]

    first.rename(raw / "hazards.gpkg.parked")  # leave one match: the GeoJSON
    fresh = dataclasses.replace(stem_cfg)
    b = Pipeline(fresh)._input_provenance()[0]

    assert a["hazards"] != b["hazards"], "the two runs read the same file"
    assert a["hazards"].endswith(".gpkg") and b["hazards"].endswith(".geojson")
    assert _development_fingerprint(stem_cfg) == _development_fingerprint(fresh), (
        "the method did not change, so the fingerprint half of run_id must not either"
    )


def test_the_hazard_layer_is_digested_once_per_run(featured, monkeypatch):
    """Two enabled models must not mean two passes over the same file."""
    from landrelease import digest as digest_mod

    scene, _ = featured
    calls = []
    real = digest_mod.sha256
    monkeypatch.setattr(digest_mod, "sha256", lambda path: calls.append(Path(path)) or real(path))

    pipe = Pipeline(scene)
    pipe._input_provenance()
    pipe._input_provenance()
    hazard_digests = [p for p in calls if p == scene.path("hazards")]
    assert len(hazard_digests) == 1, f"hazard layer digested {len(hazard_digests)} times"


def test_a_layer_that_was_read_is_never_recorded_as_null(stem_cfg):
    """The record says what this run read, not what happens to be on disk when it is written.

    A cached resolution is authoritative: the file was there when the pipeline opened it, so a
    later `exists()` check must not be allowed to turn it into "not configured".
    """
    from landrelease import synthetic

    synthetic.generate(stem_cfg)
    pipe = Pipeline(stem_cfg)
    hazards = stem_cfg.path("hazards")  # resolves, and is cached
    assert hazards.exists()

    hazards.unlink()  # the file goes away mid-run
    resolved, digests = pipe._input_provenance()

    assert resolved["hazards"] == shown(hazards, stem_cfg.root), "a layer that was read was recorded as absent"
    assert "hazards" not in digests, "an unreadable file cannot be hashed"
    assert "boundary" in digests, "the layers still present are still hashed"


def test_training_records_the_buffer_that_separated_the_folds(featured):
    """A reader of `metrics.json` learns what separated the halves without finding the config."""
    import dataclasses

    scene, features = featured
    buffered = dataclasses.replace(scene, evaluation=dataclasses.replace(scene.evaluation, block_buffer_m=50.0))
    pipe = Pipeline(buffered)
    result = pipe.run_training(features)

    for name in buffered.models.enabled:
        block = result.metrics[name]["block_buffer"]
        assert block["width_m"] == 50.0
        assert block["disposition"] == "dropped from training only"
        assert len(block["train_rows_dropped"]) == len(result.metrics[name]["folds"])

    written = json.loads(buffered.path("metrics").read_text())
    for name in buffered.models.enabled:
        assert written["models"][name]["cv"]["block_buffer"]["width_m"] == 50.0


def test_a_zero_width_buffer_leaves_training_exactly_as_it_was(featured):
    """The default is off, and off means the folds are the ones every earlier run used."""
    scene, features = featured
    result = Pipeline(scene).run_training(features)

    for name in scene.models.enabled:
        block = result.metrics[name]["block_buffer"]
        assert block["width_m"] == 0.0
        assert block["train_rows_dropped"] == []

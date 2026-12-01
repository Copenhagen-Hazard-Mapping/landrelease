# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""End-to-end orchestration.

Wires the stages (synthetic -> sample -> features -> train -> predict) into one reproducible
pipeline, and adds the paper's experiment suite on top: the negative-sampling matrix, the
held-out study areas, the 7-vs-18 feature-set comparison and the multicollinearity /
importance diagnostics.

Each stage can also be called on its own; intermediate artifacts are written to the paths
declared in the config so stages can be resumed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from landrelease import (
    areal,
    artefacts,
    experiments,
    heatmap,
    io,
    oof,
    oof_io,
    oof_metrics,
    predict,
    records,
    sampling,
    synthetic,
)
from landrelease import crs as crs_mod
from landrelease import evaluation as E
from landrelease import features as F
from landrelease.artefacts import AREAL_BASIS, _label_state_counts, _now, _run_stamp, _version, library_versions
from landrelease.config import Config
from landrelease.model_store import _model_path, _write_model
from landrelease.models import build_model, estimator_params, model_seed

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    metrics: dict[str, dict] = field(default_factory=dict)
    model_paths: dict[str, Path] = field(default_factory=dict)
    predictions_path: Path | None = None


class Pipeline:
    """Stateful runner around a :class:`Config`."""

    def __init__(self, cfg: Config):
        # Computed once, here, and handed to every artefact this run writes. A writer that
        # timestamps itself would pair correctly on a `run-all` and disagree on every real run,
        # where `train` and `predict` are separate invocations days apart.
        self.run_id = f"{_development_fingerprint(cfg)}-{_run_stamp()}"
        self._input_provenance_cache: tuple[dict[str, str | None], dict[str, dict[str, Any]]] | None = None
        self.cfg = cfg
        self._crs: str | None = None

    @property
    def crs(self) -> str:
        """The resolved metric CRS, derived once.

        The hazard layer is read only when `crs_metric: auto` needs it to pick a UTM zone. A
        deployment that names its national grid explicitly should not have to hold a hazard
        layer just to have its CRS resolved - and `predict` must still run when that layer has
        gone missing, so that the areal metrics can report the absence rather than crash on it.
        """
        if self._crs is None:
            reference = None
            if str(self.cfg.project.crs_metric).strip().lower() == "auto":
                reference = io.read_vec(self.cfg.path("hazards"), assume_crs=self.cfg.declared_crs("hazards"))
            self._crs = crs_mod.resolve(self.cfg.project.crs_metric, reference, strict=self.cfg.project.strict_crs)
        return self._crs

    # ------------------------------------------------------------------ stages
    def generate_synthetic(self, *, overwrite_real: bool = False) -> None:
        """Write the synthetic scene, refusing to clobber data it did not create.

        ``overwrite_real`` is a passthrough to :func:`landrelease.synthetic.generate` and is
        deliberately absent from the CLI - see that function for the reasoning.
        """
        synthetic.generate(self.cfg, overwrite_real=overwrite_real)
        self._crs = None  # the new scene may resolve to a different zone
        self._input_provenance_cache = None  # and the layers it just wrote are the ones to record

    #: Which hazard records the areal metrics are scored against: every polygon but released land
    #: (`label_state` zero), which `areal` applies and reports apart - unlike training, which admits
    #: only `sampling.positive_label_states`. Stated in the header so the two are not confused.
    HAZARD_FILTER = areal.HAZARD_FILTER

    #: Input layers whose exact bytes decide what the model learned and where it looked. Only
    #: these two are digested: hashing a country-scale raster on every artefact write is a cost
    #: with no matching benefit.
    DIGESTED_INPUTS = ("hazards", "boundary")

    def _input_provenance(self) -> tuple[dict[str, str | None], dict[str, dict[str, Any]]]:
        return artefacts._input_provenance(self)

    def _artefact_header(self, run_id: str, threshold: float, risk_thresholds: list[float]) -> dict[str, Any]:
        return artefacts._artefact_header(self, run_id, threshold, risk_thresholds)

    #: What the split export carries. Enough to read a partition in QGIS on its own: which fold
    #: a point is in, which block put it there, and what kind of point it is.
    SPLIT_COLUMNS = (
        "sample_id",
        sampling.LABEL_COL,
        sampling.SOURCE_COL,
        sampling.KIND_COL,
        sampling.LABEL_STATE_COL,
        sampling.BLOCK_COL,
        sampling.GROUP_COL,
        sampling.FOLD_COL,
    )

    def run_sampling(self) -> gpd.GeoDataFrame:
        samples = sampling.build_samples(self.cfg)
        blocks = E.spatial_block_labels(samples["x"], samples["y"], self.cfg.evaluation.block_size_m)
        groups = records.record_groups(blocks, samples[sampling.RECORDS_COL], sampling.hazard_record_overlaps(self.cfg))
        records.refuse_oversized_groups(groups)
        log.info("split: %d block(s) in %d cross-validation group(s)", len(np.unique(blocks)), len(np.unique(groups)))
        samples[sampling.BLOCK_COL] = blocks
        samples[sampling.GROUP_COL] = groups
        samples[sampling.FOLD_COL] = E.fold_labels(
            groups, samples[sampling.LABEL_COL], self.cfg.evaluation.n_splits, fold_seed=self.cfg.evaluation.fold_seed
        )
        sampling.save_samples(samples, self.cfg)
        self._write_split(samples)
        return samples

    def _write_split(self, samples: gpd.GeoDataFrame) -> Path:
        """Write the split as GeoJSON, with its CRS in a sidecar as the samples record theirs."""
        path = self.cfg.path("splits")
        columns = [name for name in self.SPLIT_COLUMNS if name in samples.columns]
        io.write_vec(samples[[*columns, "geometry"]], path)
        (path.parent / f"{path.stem}.crs.txt").write_text(str(samples.crs))
        scored = sorted({int(fold) for fold in samples[sampling.FOLD_COL] if int(fold) >= 0})
        log.info("split -> %s (%d point(s), fold(s) %s)", path, len(samples), scored)
        return path

    def _block_grid(self, frame: pd.DataFrame, groups: np.ndarray) -> E.BlockGrid | None:
        """The grid behind ``groups``, or ``None`` when no dead zone is configured.

        Built only when it is needed: rebuilding it asserts that the recorded blocks and these
        rows agree, and a run with ``block_buffer_m`` at 0 has nothing to place.
        """
        if self.cfg.evaluation.block_buffer_m <= 0:
            return None
        return E.BlockGrid.build(frame["x"], frame["y"], groups, self.cfg.evaluation.block_size_m)

    def _block_groups(self, frame: pd.DataFrame) -> np.ndarray:
        """Cross-validation groups: the ones the sampling stage recorded, refused if one is too large.

        Checked here as well as at sampling, so a sample set written before the size limit existed
        is not trained on unchecked. See :func:`landrelease.records.refuse_oversized_groups`.
        """
        groups = self._recorded_groups(frame)
        records.refuse_oversized_groups(groups)
        return groups

    def _recorded_groups(self, frame: pd.DataFrame) -> np.ndarray:
        """The groups the sampling stage recorded - falling back to its blocks, then to new blocks.

        Recomputing here would re-anchor the grid on whichever rows survived feature dropping, so
        the same samples could fold two ways depending on a raster's footprint. Each fallback is
        for sample sets written before a column existed, and says so.
        """
        if sampling.GROUP_COL in frame.columns:
            return frame[sampling.GROUP_COL].to_numpy()
        if sampling.BLOCK_COL in frame.columns:
            log.warning(
                "no %r column in the feature table: these samples were written before record grouping, "
                "so they fold on blocks alone and one hazard record can fall on both sides of a split. "
                "Re-run `sample` to record the groups.",
                sampling.GROUP_COL,
            )
            return frame[sampling.BLOCK_COL].to_numpy()
        log.warning(
            "no %r column in the feature table, so blocks are recomputed here on the rows that "
            "survived feature dropping - which can anchor the grid differently from the sampling "
            "stage. Re-run `sample` to record the split once.",
            sampling.BLOCK_COL,
        )
        return E.spatial_block_labels(frame["x"], frame["y"], self.cfg.evaluation.block_size_m)

    def run_features(self, samples: gpd.GeoDataFrame | None = None) -> pd.DataFrame:
        if samples is None:
            samples = sampling.load_samples(self.cfg)
        feats = F.build_features(self.cfg, samples)
        F.save_features(feats, self.cfg)
        return feats

    def run_training(self, features: pd.DataFrame | None = None, feature_set: str | None = None) -> PipelineResult:
        if features is None:
            features = F.load_features(self.cfg)
        feature_set = feature_set or self.cfg.features.feature_set
        spec = F.feature_spec(self.cfg, feature_set)
        features = oof_io.with_record_keys(features, self.cfg.path("samples"))
        clean = self._usable_rows(features, spec)

        X = clean[spec.columns]
        y = clean[sampling.LABEL_COL].to_numpy()
        coords = clean[["x", "y"]].to_numpy(dtype="float64")
        groups = self._block_groups(clean)
        grid = self._block_grid(clean, groups)

        result = PipelineResult()
        models_dir = self.cfg.path("models")
        models_dir.mkdir(parents=True, exist_ok=True)

        importance_cfg = self.cfg.evaluation.permutation_importance
        impurity: dict[str, Any] = {}
        params: dict[str, Any] = {}
        held_out: list[pd.DataFrame] = []
        runs: dict[str, E.CrossValidation] = {}
        for name in self.cfg.models.enabled:
            log.info("training %s on %d samples (%s feature set, %d columns)", name, len(clean), feature_set, len(spec))
            if importance_cfg.enabled and build_model(self.cfg, name, feature_set).requires_coords:
                log.warning(
                    "%s rebuilds its neighbourhood on every scored point, so permutation "
                    "importance over %d features costs %d re-scorings per fold; disable "
                    "evaluation.permutation_importance if this run is meant to be quick",
                    name,
                    len(spec),
                    importance_cfg.n_repeats * len(spec),
                )
            runs[name] = E.fit_folds(
                lambda n=name: build_model(self.cfg, n, feature_set),
                X,
                y,
                groups,
                n_splits=self.cfg.evaluation.n_splits,
                grid=grid,
                block_buffer_m=self.cfg.evaluation.block_buffer_m,
                threshold=self.cfg.evaluation.threshold,
                coords=coords,
                importance=importance_cfg.enabled,
                importance_repeats=importance_cfg.n_repeats,
                seed=model_seed(self.cfg),
                fold_seed=self.cfg.evaluation.fold_seed,
            )
            cv = E.summarise_folds(runs[name])
            model = build_model(self.cfg, name, feature_set)  # final model, trained on everything
            model.fit(X, y, coords=coords)
            bundle = {
                "model": model,
                "model_name": name,
                "feature_set": feature_set,
                "feature_columns": spec.columns,
                "feature_spec": spec,
                "crs": str(self.crs),
                # What "label = 1" meant for this model. Without it a bundle cannot be
                # compared with one trained under a different positive-evidence policy.
                "positive_label_states": list(self.cfg.sampling.positive_label_states),
                "label_state_counts": _label_state_counts(clean),
                # The operating point the cross-validation numbers were measured at. `predict`
                # reads these back rather than the config: moving the threshold changes what
                # every reported figure means, so it is a reason to retrain, not to re-read a
                # YAML file.
                "run_id": self.run_id,
                "threshold": float(self.cfg.evaluation.threshold),
                "risk_thresholds": [float(v) for v in self.cfg.evaluation.risk_thresholds],
                # Which files this model was fitted on. `run_id` does not carry them.
                "resolved_inputs": self._input_provenance()[0],
                "input_digests": self._input_provenance()[1],
                "cv_metrics": cv,
                # Two different questions, so two keys and never one merged ranking: impurity
                # is how often the fitted trees split on a column, permutation is how much
                # held-out performance leans on it.
                "impurity_importance": E.as_ranking(E.impurity_importance(model)),
                "n_samples": len(clean),
                "n_positives": int((y == 1).sum()),
                "created_utc": _now(),
                "landrelease_version": _version(),
            }
            path = _write_model(bundle, _model_path(models_dir, name))
            result.model_paths[name] = path
            oof_io.write_fold_models(self.cfg.path("models"), runs[name], bundle)
            held_out.append(oof.oof_frame(runs[name], clean, name, self.run_id))
            result.metrics[name] = cv
            impurity[name] = bundle["impurity_importance"]
            params[name] = estimator_params(model.estimator)
            log.info("[%s] spatial-CV mean: %s", name, json.dumps(cv.get("mean", {}), sort_keys=True))

        envelope = {
            "schema": "landrelease/metrics/1",
            **self._artefact_header(self.run_id, self.cfg.evaluation.threshold, self.cfg.evaluation.risk_thresholds),
            "feature_set": feature_set,
            "label_state_counts": _label_state_counts(clean),
            "n_samples": len(clean),
            "n_positives": int((y == 1).sum()),
            # The resolved parameters hold only with these: an unnamed parameter is the library's default.
            "library_versions": library_versions(),
            "models": {
                name: {
                    # `cv` is exactly what `spatial_cross_validate` returned: the pooled counts,
                    # the fold counts and the permutation block live inside it and are not
                    # copied out, so there is never a second version to disagree with.
                    "cv": cv,
                    "impurity_importance": impurity[name],
                    # What the final model was built with, every parameter resolved: config, DEFAULTS, library.
                    "params": params[name],
                }
                for name, cv in result.metrics.items()
            },
        }
        self._write_json(envelope, self.cfg.path("metrics"))
        oof_io.write_out_of_fold(self.cfg, self.run_id, features, clean, runs, held_out)
        return result

    def run_predict(self, model_name: str | None = None) -> Path:
        return predict.run_predict(self, model_name)

    def _write_oof(
        self, grid: gpd.GeoDataFrame, feats: pd.DataFrame, run_id: str, threshold: float, thresholds: list[float]
    ) -> dict[str, np.ndarray]:
        """The out-of-fold surface and ``oof_metrics.json``; the surface's scores, empty without one."""
        surface = oof_io.write_oof_surface(self.cfg, run_id, grid, feats)
        if surface is None:
            return {}
        body = oof_metrics.report(surface, step_m=self.cfg.predict.grid_resolution_m, threshold=threshold)
        header = self._artefact_header(run_id, threshold, thresholds)
        self._write_json({"schema": oof_metrics.SCHEMA, **header, **body}, self.cfg.path("oof_metrics"))
        return surface.scores

    def _write_heatmaps(
        self, bounds: tuple[float, float, float, float], grid: gpd.GeoDataFrame, run_id: str, surfaces: dict
    ) -> None:
        """Both rasters of every surface and model, on the grid's own axes; the run id in the tags."""
        step = self.cfg.predict.grid_resolution_m
        xs, ys = heatmap.grid_axes(bounds, step, max_cells=self.cfg.predict.max_grid_cells)
        lattice = heatmap.Lattice(xs, ys, step, str(grid.crs))
        xy = (grid["x"].to_numpy(), grid["y"].to_numpy())
        # The run id is `<settings fingerprint>-<stamp>` (`Pipeline.__init__`).
        stamp = {"run_id": run_id, "settings_fingerprint": run_id.rsplit("-", 1)[0]}
        for surface, scores in surfaces.items():
            for name, score in scores.items():
                tags = {**stamp, "model": name, "surface": surface}
                heatmap.write_surface(self.cfg.path("heatmap"), lattice, xy, tags, score)

    def _write_areal_metrics(
        self,
        grid: gpd.GeoDataFrame,
        risk: np.ndarray,
        run_id: str,
        threshold: float,
        thresholds: list[float],
        model_name: str,
    ) -> Path:
        """Write `areal_metrics.json`, scored or skipped, but always written.

        A workspace with no hazard layer has nothing to score against. That is a finding, not an
        error: the file is written with the same header and ``status: "skipped"``, because a run
        that produced no areal metrics has to be distinguishable from a run nobody made.
        """
        payload: dict[str, Any] = {
            "schema": "landrelease/areal_metrics/2",
            **self._artefact_header(run_id, threshold, thresholds),
            "model": model_name,
            "basis": AREAL_BASIS,
        }
        hazards_path = self.cfg.path("hazards")
        if not hazards_path.exists():
            payload["status"] = "skipped"
            payload["reason"] = (
                f"no hazard layer at the configured path ({hazards_path.name}), so there is "
                f"nothing for the flagged cells to be scored against"
            )
            log.warning("areal metrics skipped: %s", payload["reason"])
        else:
            hazards = io.read_vec(hazards_path, crs=self.crs, assume_crs=self.cfg.declared_crs("hazards"))
            payload["status"] = "ok"
            payload.update(
                areal.areal_metrics(
                    grid,
                    risk,
                    hazards,
                    step_m=self.cfg.predict.grid_resolution_m,
                    threshold=threshold,
                )
            )
            log.info(
                "areal: FAR %.3f/km2 (upper bound), IoU %s, unflagged share %.3f | "
                "%d flagged partly overlapping | hazards repaired %d, dropped %d | "
                "hazard filter: %s",
                payload["far_per_km2"] if payload["far_per_km2"] is not None else float("nan"),
                payload["polygon_overlap_iou"],
                payload["unflagged_area_share"] if payload["unflagged_area_share"] is not None else float("nan"),
                payload["n_flagged_partial_overlap"],
                payload["n_hazard_made_valid"],
                payload["n_hazard_empty_dropped"],
                payload["hazard_filter"],
            )
        path = self.cfg.path("areal_metrics")
        self._write_json(payload, path)
        log.info("areal metrics -> %s", path)
        return path

    def run_all(self) -> PipelineResult:
        self.run_sampling()
        self.run_features()
        result = self.run_training()
        result.predictions_path = self.run_predict()
        return result

    # ------------------------------------------------------------------ experiments
    def run_experiments(self, features: pd.DataFrame | None = None, *, holdout: bool = False) -> dict[str, Any]:
        return experiments.run_experiments(self, _development_fingerprint, features, holdout=holdout)

    # ------------------------------------------------------------------ helpers
    def _usable_rows(self, features: pd.DataFrame, spec: F.FeatureSpec) -> pd.DataFrame:
        """Drop rows with no usable feature at all; the rest are imputed inside each fold.

        Dropping only all-NaN rows (rather than any-NaN, as a naive ``dropna`` would) keeps
        points that merely fall outside one raster's footprint, which is common along a
        national border.
        """
        present = [c for c in spec.columns if c in features.columns]
        missing = [c for c in spec.columns if c not in features.columns]
        if missing:
            raise KeyError(f"feature table is missing columns {missing}; re-run the features stage")
        keep = features[present].notna().any(axis=1)
        dropped = int((~keep).sum())
        if dropped:
            log.warning("dropped %d sample(s) with no usable features", dropped)
        clean = features[keep].reset_index(drop=True)
        if len(np.unique(clean[sampling.LABEL_COL])) < 2:
            raise ValueError("training data has a single class; check the sampling stage")
        return clean

    def _area_bounds(self, area) -> list[float]:
        return predict._area_bounds(self, area)

    def _prediction_grid(self) -> gpd.GeoDataFrame:
        return predict._prediction_grid(self)

    def prediction_lattice(self) -> heatmap.Lattice:
        return predict.prediction_lattice(self)

    def _write_json(self, payload: Any, path: Path) -> None:
        artefacts._write_json(payload, path)


def _development_fingerprint(cfg: Config) -> str:
    """Stable digest of every setting that can influence model selection.

    Study areas themselves are excluded: changing the region changes which holdout is being
    spent, and that is recorded separately. What this captures is whether two looks at the
    same holdout were at the *same* candidate or at different ones - one repeated look costs
    nothing, ten different ones are ten rounds of selection pressure against a set that is
    supposed to be untouched.
    """
    evaluation = dataclasses.asdict(cfg.evaluation)
    evaluation.pop("study_areas", None)
    # Settings added later enter the digest only when set, so a config that leaves them out keeps the fingerprint
    # it had before they existed.
    if cfg.evaluation.fold_seed is None:
        evaluation.pop("fold_seed")
    models = dataclasses.asdict(cfg.models)
    if cfg.models.seed is None:
        models.pop("seed")
    if not cfg.models.pinned:
        models.pop("pinned")
    payload = {
        "project": dataclasses.asdict(cfg.project),
        "sampling": dataclasses.asdict(cfg.sampling),
        "features": dataclasses.asdict(cfg.features),
        "models": models,
        "graph": dataclasses.asdict(cfg.graph),
        "evaluation": evaluation,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

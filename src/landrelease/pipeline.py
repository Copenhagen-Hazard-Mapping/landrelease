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
import datetime as _dt
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import shapely

from landrelease import areal, heatmap, io, oof, oof_io, oof_metrics, records, sampling, synthetic
from landrelease import crs as crs_mod
from landrelease import evaluation as E
from landrelease import features as F
from landrelease.config import FEATURE_SETS, AmbiguousLayerPathError, Config
from landrelease.models import build_model
from landrelease.paths import shown

log = logging.getLogger(__name__)

#: A model artifact is named after a model, never after a path. Validated before the name is
#: joined onto the models directory, so ``--model ../../etc/whatever`` cannot walk out of it.
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

#: Suffix of the digest written beside every ``.joblib``.
DIGEST_SUFFIX = ".sha256"


class ModelIntegrityError(RuntimeError):
    """Raised when a model artifact does not match the digest recorded beside it."""


class OperatingPointError(RuntimeError):
    """Raised when a model is scored at a different operating point than it was measured at."""


#: Stated beside every false-alarm figure this pipeline writes, in one wording.
FAR_UPPER_BOUND = (
    "Both false-alarm figures are an upper bound. Negative labels are not ground truth: ground "
    "outside a recorded hazard polygon may be uncharted contamination rather than clear land, so "
    "a counted false alarm may be a true detection nobody has surveyed yet."
)


#: What `areal_metrics.json` measures, stated in the file. The out-of-fold figures are in `oof_metrics.json`.
AREAL_BASIS = (
    "in-sample: the final model, fitted on every sample, scored against the hazard layer that "
    "supplied its positives - inside known hazards it reflects the training labels, so no figure "
    "here is a detection rate"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_path(models_dir: Path, model_name: str) -> Path:
    """Resolve ``model_name`` to an artifact path inside ``models_dir``.

    Two independent checks, because either alone is easy to defeat: the name must look like a
    name, and the resolved path must still sit under the models directory. Loading a joblib
    bundle executes whatever is pickled inside it, so the set of files reachable from a CLI
    flag has to be exactly the set of files this pipeline wrote.
    """
    if not MODEL_NAME_RE.fullmatch(model_name or ""):
        raise ValueError(
            f"invalid model name {model_name!r}: expected letters, digits, '_' or '-' (a model name, not a path)"
        )
    base = models_dir.resolve()
    path = (base / f"{model_name}.joblib").resolve()
    if base not in path.parents:
        raise ValueError(f"model {model_name!r} resolves outside {base}")
    return path


def _write_model(bundle: dict[str, Any], path: Path) -> Path:
    """Write a model bundle and record its digest beside it."""
    joblib.dump(bundle, path)
    path.with_suffix(path.suffix + DIGEST_SUFFIX).write_text(f"{_sha256(path)}  {path.name}\n")
    return path


def _load_model(path: Path) -> dict[str, Any]:
    """Load a model bundle, verifying the digest written beside it.

    ``joblib.load`` is ``pickle.load``: it runs code from the file. The digest does not make
    an untrusted artifact safe - it only proves the file is byte-for-byte the one this
    pipeline produced, so a swapped or truncated artifact fails loudly instead of executing.
    An artifact arriving from outside still needs provenance established out of band.
    """
    digest_path = path.with_suffix(path.suffix + DIGEST_SUFFIX)
    if not digest_path.exists():
        raise ModelIntegrityError(
            f"{path.name} has no {DIGEST_SUFFIX} beside it; refusing to unpickle an artifact "
            f"whose origin cannot be checked. Re-run training, or write the digest deliberately "
            f"if you trust this file."
        )
    fields = digest_path.read_text().split()
    recorded = fields[0] if fields else ""
    actual = _sha256(path)
    if recorded != actual:
        raise ModelIntegrityError(
            f"{path.name} does not match its recorded digest "
            f"(expected {recorded[:16]}..., got {actual[:16]}...); refusing to load."
        )
    return joblib.load(path)


def load_model(cfg: Config, model_name: str) -> dict[str, Any]:
    """The final model bundle ``model_name`` of ``cfg``'s run, name- and digest-checked as ``predict`` loads it."""
    return _load_model(_model_path(cfg.path("models"), model_name))


@dataclass
class PipelineResult:
    metrics: dict[str, dict] = field(default_factory=dict)
    model_paths: dict[str, Path] = field(default_factory=dict)
    predictions_path: Path | None = None


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat()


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
        """Which file each input key resolved to, and the bytes behind the two that matter.

        Computed once per run and reused, so training two models does not digest the hazard
        layer twice.

        **Every input key appears, and one that resolved to nothing is ``None``.** Omitting it
        would leave a reader unable to tell "this deployment has no conflict data" from "nobody
        looked". A key that cannot be resolved at all - a stem that became ambiguous after the
        run had already read what it needed - is also ``None``, with the reason logged: the run
        genuinely did not read a file for it, and failing an artefact write over a directory
        that changed underneath is the wrong moment to raise.

        Paths come from :meth:`Config.path`, which answers from its resolution cache, so this
        records what the run actually read rather than a second glob that might disagree.

        Rasters declared under ``paths.rasters`` follow the input keys, and only when declared: a
        config without them keeps the record it always had.
        """
        if self._input_provenance_cache is not None:
            return self._input_provenance_cache

        already = self.cfg.resolved_paths()
        resolved: dict[str, str | None] = {}
        digests: dict[str, dict[str, Any]] = {}
        for key in self.cfg.input_keys():
            path = already.get(key)
            if path is None:
                # Never resolved during this run, so there is nothing to preserve: look now.
                try:
                    candidate = self.cfg.path(key)
                except AmbiguousLayerPathError as exc:
                    log.warning("input %r cannot be resolved for the record: %s", key, exc)
                    resolved[key] = None
                    continue
                path = candidate if candidate.exists() else None
            if path is None:
                resolved[key] = None
                continue
            # Relative to the workspace root, never absolute (L-14): the artefacts are shared, and an absolute
            # path carries the home directory. An input outside the root is `<outside>/<name>`.
            resolved[key] = shown(path, self.cfg.root)
            # `exists` is checked again only to decide whether the file can still be hashed: a
            # layer read earlier in the run and removed since is still the layer that was read,
            # and recording it as absent would be a lie about what produced these numbers.
            if key in self.DIGESTED_INPUTS and path.exists():
                digests[key] = {"size_bytes": path.stat().st_size, "sha256": _sha256(path)}

        self._input_provenance_cache = (resolved, digests)
        return self._input_provenance_cache

    def _artefact_header(self, run_id: str, threshold: float, risk_thresholds: list[float]) -> dict[str, Any]:
        """What every metrics artefact must carry to be readable on its own.

        Mission principle 2: a metric that does not name the label policy it was produced under
        is not a result. The operating point travels with it for the same reason - a PoD without
        a threshold is not a number anyone can act on.
        """
        resolved, digests = self._input_provenance()
        return {
            "run_id": run_id,
            "created_utc": _now(),
            "landrelease_version": _version(),
            "threshold": float(threshold),
            "risk_thresholds": [float(v) for v in risk_thresholds],
            "flagged_band_min": E.flagged_band_min(threshold, risk_thresholds),
            "positive_label_states": list(self.cfg.sampling.positive_label_states),
            # Next to the label policy on purpose: `positive_label_states` governs which hazard
            # records supplied training positives, `hazard_filter` which ones the areal metrics
            # are scored against. They are not the same set, and the header would otherwise
            # imply the label policy applied to both.
            "hazard_filter": self.HAZARD_FILTER,
            # Input paths are outside `run_id`: `_development_fingerprint` digests the method,
            # not the data. Two runs can therefore read different files under one identical id,
            # which is exactly what declaring a layer by stem makes possible. Recording the
            # resolution is what closes the hole that resolution opens.
            "resolved_inputs": resolved,
            "input_digests": digests,
            "caveats": [FAR_UPPER_BOUND],
        }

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
        samples[sampling.FOLD_COL] = E.fold_labels(groups, samples[sampling.LABEL_COL], self.cfg.evaluation.n_splits)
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
                seed=self.cfg.project.seed,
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
            log.info("[%s] spatial-CV mean: %s", name, json.dumps(cv.get("mean", {}), sort_keys=True))

        envelope = {
            "schema": "landrelease/metrics/1",
            **self._artefact_header(self.run_id, self.cfg.evaluation.threshold, self.cfg.evaluation.risk_thresholds),
            "feature_set": feature_set,
            "label_state_counts": _label_state_counts(clean),
            "n_samples": len(clean),
            "n_positives": int((y == 1).sum()),
            "models": {
                name: {
                    # `cv` is exactly what `spatial_cross_validate` returned: the pooled counts,
                    # the fold counts and the permutation block live inside it and are not
                    # copied out, so there is never a second version to disagree with.
                    "cv": cv,
                    "impurity_importance": impurity[name],
                }
                for name, cv in result.metrics.items()
            },
        }
        self._write_json(envelope, self.cfg.path("metrics"))
        oof_io.write_out_of_fold(self.cfg, self.run_id, features, clean, runs, held_out)
        return result

    def _operating_point(self, bundle: dict[str, Any], model_name: str) -> tuple[str, float, list[float]]:
        """The operating point to score at, taken from the bundle and checked against the config.

        The bundle wins. Every number the training run reported - PoD, FAR, the confusion matrix -
        was measured at the threshold recorded in it, and scoring the grid at a different one
        would produce a map and a metrics file that describe different models while sharing a
        `run_id`. Editing the YAML between `train` and `predict` is exactly the way that happens,
        and it leaves no trace to notice afterwards, so it is refused here.
        """
        missing = [k for k in ("run_id", "threshold", "risk_thresholds") if k not in bundle]
        if missing:
            raise OperatingPointError(
                f"model {model_name!r} was trained before the operating point was recorded "
                f"(missing {', '.join(missing)}); retrain required. Falling back to the current "
                f"config would attach today's threshold to yesterday's metrics."
            )
        threshold = float(bundle["threshold"])
        bands = [float(v) for v in bundle["risk_thresholds"]]
        cfg_threshold = float(self.cfg.evaluation.threshold)
        cfg_bands = [float(v) for v in self.cfg.evaluation.risk_thresholds]
        if threshold != cfg_threshold or bands != cfg_bands:
            raise OperatingPointError(
                f"model {model_name!r} was trained at threshold {threshold} with bands {bands}, "
                f"but the config now says threshold {cfg_threshold} with bands {cfg_bands}. "
                f"Changing the operating point changes what every reported metric means: retrain, "
                f"or restore the config this model was measured under."
            )
        return str(bundle["run_id"]), threshold, bands

    def run_predict(self, model_name: str | None = None) -> Path:
        model_name = model_name or self.cfg.models.enabled[0]
        bundle = _load_model(_model_path(self.cfg.path("models"), model_name))
        model = bundle["model"]
        cols: list[str] = bundle["feature_columns"]
        run_id, threshold, thresholds = self._operating_point(bundle, model_name)

        area = self._prediction_area()
        grid = self._grid_in(area)
        builder = F.FeatureBuilder(self.cfg, crs=self.crs)
        chunk = max(int(self.cfg.predict.chunk_size), 1)

        # Feature building is the expensive, index-heavy step, so it runs in chunks; scoring
        # then happens in a single call. That ordering matters for the graph models: their
        # neighbourhood is built over whatever points are handed to them at once, so scoring
        # chunk by chunk would make a cell's risk depend on the chunk size it happened to land
        # in. One call keeps `predict.chunk_size` a pure memory knob.
        parts = [builder.transform(grid.iloc[start : start + chunk]) for start in range(0, len(grid), chunk)]
        feats = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)

        risk = np.full(len(grid), np.nan)
        usable = np.flatnonzero(feats[cols].notna().any(axis=1).to_numpy()) if len(feats) else np.zeros(0, dtype=int)
        if len(usable):
            if model.requires_coords and len(usable) > 200_000:
                log.warning(
                    "%s builds a graph over %d grid cells at once; consider a coarser "
                    "predict.grid_resolution_m or a tabular model for country-scale exports",
                    model_name,
                    len(usable),
                )
            coords = grid[["x", "y"]].to_numpy(dtype="float64")[usable]
            risk[usable] = model.positive_proba(feats.iloc[usable][cols], coords)

        codes = E.risk_levels(risk, thresholds)
        out = grid.drop(columns=["x", "y"]).copy()
        out["risk"] = risk
        out["risk_level"] = codes
        out["risk_label"] = E.risk_level_names(codes)
        out["model"] = model_name
        path = self.cfg.path("predictions")
        io.write_vec(out, path, layer_metadata={"run_id": run_id})
        log.info("risk distribution %s", json.dumps(E.risk_distribution(codes)))
        self._write_areal_metrics(grid, risk, run_id, threshold, thresholds, model_name)
        surfaces = {
            "final": self._write_final_surface(grid, feats, run_id, (model_name, model, risk)),
            "oof": self._write_oof(grid, feats, run_id, threshold, thresholds),
        }
        self._write_heatmaps(area.bounds, grid, run_id, surfaces)
        return path

    def _write_final_surface(
        self, grid: gpd.GeoDataFrame, feats: pd.DataFrame, run_id: str, mapped: tuple[str, Any, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Every enabled tabular model's final score per cell, written to ``final_surface.parquet``.

        ``predictions.gpkg`` holds one model; the heat maps draw them all. That model's ``risk`` is
        taken as it is, the others are loaded and scored on the same features, each refused unless it
        comes from ``run_id``. Graph models get no surface here either, as for the out-of-fold one.
        """
        mapped_name, mapped_model, risk = mapped
        scores: dict[str, np.ndarray] = {}
        for name in self.cfg.models.enabled:
            bundle = {"model": mapped_model, "run_id": run_id} if name == mapped_name else self._bundle(name)
            if bundle.get("run_id") != run_id:
                raise OperatingPointError(
                    f"model {name!r} comes from run {bundle.get('run_id')!r}, the mapped model from run {run_id!r}; "
                    f"re-run `train`, so every enabled model comes from one run."
                )
            if bundle["model"].requires_coords:
                log.info("%s is a graph model: no final surface for the heat maps", name)
                continue
            scores[name] = risk if name == mapped_name else _tabular_score(bundle, feats)
        if scores:
            path = self.cfg.path("final_surface")
            path.parent.mkdir(parents=True, exist_ok=True)
            heatmap.surface_frame(run_id, grid["cell_id"].to_numpy(), scores).to_parquet(path, index=False)
        return scores

    def _bundle(self, name: str) -> dict[str, Any]:
        return _load_model(_model_path(self.cfg.path("models"), name))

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
        """Reproduce the paper's experiment structure over the configured models.

        Three axes are covered: negative-sampling strategy (train dataset x test dataset),
        feature-set size (7 base features vs 18 expanded), and generalisation to held-out
        study areas.

        **Study areas are not scored unless ``holdout=True``.** Everything else here -
        cross-validation, the strategy matrix, the multicollinearity and importance
        diagnostics - runs on the *development* rows only, with every point inside a declared
        study area removed. Two separate things make that necessary:

        * a number you look at is a number you can tune against, and a held-out region scored
          on every run stops being held out by about the third run; and
        * even without looking, cross-validating over rows that lie inside the study area
          lets that region influence which model, feature set and hyper-parameters get
          chosen. Withholding a region from the final fit while tuning on data drawn from it
          is not a holdout, it is a holdout-shaped report.

        With no study areas declared - the shipped default - development is the whole dataset
        and nothing here changes.

        Each evaluation with ``holdout=True`` is appended to ``paths.holdout_log`` with a
        fingerprint of the settings it was run under, so the number of looks, and whether
        they were at the same candidate or different ones, stays countable afterwards.
        """
        if features is None:
            features = F.load_features(self.cfg)

        report: dict[str, Any] = {
            "created_utc": _now(),
            "crs": str(self.crs),
            "n_samples": len(features),
            "sampling": {
                "strategy": self.cfg.sampling.strategy,
                "hard_mode": self.cfg.sampling.hard_mode,
                "hard_buffers_m": list(self.cfg.sampling.hard_buffers_m),
                "counts": features[sampling.SOURCE_COL].value_counts().to_dict(),
                "positive_label_states": list(self.cfg.sampling.positive_label_states),
                "label_state_counts": _label_state_counts(features),
            },
            "feature_sets": {},
            "strategy_matrix": {},
            "study_areas": {},
            "diagnostics": {},
        }

        # ------------------------------------------------------------ development split
        areas = list(self.cfg.evaluation.study_areas)
        in_holdout = self._holdout_mask(features) if areas else np.zeros(len(features), dtype=bool)
        development = features[~in_holdout].reset_index(drop=True)
        fingerprint = _development_fingerprint(self.cfg)
        report["development"] = {
            "n_development": int(len(development)),
            "n_holdout": int(in_holdout.sum()),
            "held_out_areas": [a.name for a in areas],
            "fingerprint": fingerprint,
        }
        if areas:
            log.info(
                "holding out %d of %d row(s) across %d study area(s); every tuning number below "
                "is computed without them",
                int(in_holdout.sum()),
                len(features),
                len(areas),
            )
            if len(development) == 0:
                raise ValueError("every sample falls inside a study area; nothing is left to develop on")

        for feature_set in FEATURE_SETS:
            spec = F.feature_spec(self.cfg, feature_set)
            if not len(spec):
                continue
            clean = self._usable_rows(development, spec)
            groups = self._block_groups(clean)
            grid = self._block_grid(clean, groups)
            X = clean[spec.columns]
            y = clean[sampling.LABEL_COL].to_numpy()
            coords = clean[["x", "y"]].to_numpy(dtype="float64")

            report["feature_sets"][feature_set] = {"n_features": len(spec), "columns": spec.columns, "models": {}}
            for name in self.cfg.models.enabled:
                cv = E.spatial_cross_validate(
                    lambda n=name, fs=feature_set: build_model(self.cfg, n, fs),
                    X,
                    y,
                    groups,
                    n_splits=self.cfg.evaluation.n_splits,
                    grid=grid,
                    block_buffer_m=self.cfg.evaluation.block_buffer_m,
                    threshold=self.cfg.evaluation.threshold,
                    coords=coords,
                )
                report["feature_sets"][feature_set]["models"][name] = cv.get("mean", {})

            if feature_set != self.cfg.features.feature_set:
                continue

            # The remaining experiments run on the configured feature set only.
            if self.cfg.evaluation.strategy_matrix:
                for name in self.cfg.models.enabled:
                    report["strategy_matrix"][name] = E.strategy_matrix(
                        lambda n=name, fs=feature_set: build_model(self.cfg, n, fs),
                        clean,
                        spec.columns,
                        groups,
                        seed=self.cfg.project.seed,
                        threshold=self.cfg.evaluation.threshold,
                    )

            # Scored from the *full* frame, not `development`: study_area_evaluation makes the
            # train-outside / test-inside split itself, and there is nothing inside to test on
            # once the holdout rows have been removed.
            if areas and not holdout:
                report["study_areas"] = {
                    "evaluated": False,
                    "reason": (
                        "study areas are not scored unless holdout=True (CLI: "
                        "`landrelease experiment --holdout`). Every look spends part of what "
                        "makes them held out, so scoring is a deliberate, logged act."
                    ),
                    "areas": [a.name for a in areas],
                }
            elif areas:
                scored = {}
                full = self._usable_rows(features, spec)
                for area in areas:
                    bounds = self._area_bounds(area)
                    scored[area.name] = {
                        "bounds_metric": bounds,
                        "description": area.description,
                        "models": {
                            name: E.study_area_evaluation(
                                lambda n=name, fs=feature_set: build_model(self.cfg, n, fs),
                                full,
                                spec.columns,
                                bounds,
                                threshold=self.cfg.evaluation.threshold,
                            )
                            for name in self.cfg.models.enabled
                        },
                    }
                prior = self._record_holdout_evaluation(
                    {
                        "utc": _now(),
                        "areas": [a.name for a in areas],
                        "models": list(self.cfg.models.enabled),
                        "feature_set": feature_set,
                        "fingerprint": fingerprint,
                        "n_development": int(len(development)),
                        "n_holdout": int(in_holdout.sum()),
                    }
                )
                report["study_areas"] = {
                    "evaluated": True,
                    "n_prior_evaluations": prior,
                    "fingerprint": fingerprint,
                    "areas": scored,
                }
                if prior:
                    log.warning(
                        "this holdout has been scored %d time(s) before (see %s). Each look at a "
                        "different candidate is another round of selection pressure on a set that "
                        "is meant to be untouched; report the count alongside the metric.",
                        prior,
                        self.cfg.path("holdout_log"),
                    )

            # Exported as a ranking beside the importances: multicollinearity is what makes a
            # Logistic Regression coefficient untrustworthy, so it is read together with them.
            report["diagnostics"]["vif"] = E.as_ranking(E.variance_inflation_factors(clean, spec.numeric))
            reference = self.cfg.models.enabled[0]

            # Importances are measured on a held-out spatial block, not on the training rows.
            # Permuting a column and re-scoring the data the model was fitted on measures
            # memorisation rather than reliance; and for the graph models it does not even do
            # that, because the training points stay in the model's spatial context and hand
            # the unpermuted value straight back to its own permuted copy.
            train_mask, test_mask = E.blocked_holdout(groups, test_fraction=0.25, seed=self.cfg.project.seed)
            train_rows = np.flatnonzero(train_mask)
            test_rows = np.flatnonzero(test_mask)
            model = build_model(self.cfg, reference, feature_set).fit(
                X.iloc[train_rows], y[train_rows], coords=coords[train_rows]
            )
            report["diagnostics"]["importance_holdout"] = {
                "n_train": len(train_rows),
                "n_test": len(test_rows),
            }
            report["diagnostics"]["impurity_importance"] = {reference: E.as_ranking(E.impurity_importance(model))}
            if len(np.unique(y[test_rows])) > 1:
                repeats = self.cfg.evaluation.permutation_importance.n_repeats
                drops = E.permutation_importance(
                    model,
                    X.iloc[test_rows],
                    y[test_rows],
                    coords[test_rows],
                    n_repeats=repeats,
                    seed=self.cfg.project.seed,
                )
                report["diagnostics"]["permutation_importance"] = {
                    reference: {
                        "ranking": E.as_ranking(drops),
                        "scorer": "roc_auc",
                        "threshold_free": True,
                        "threshold": None,
                        "n_repeats": repeats,
                        "seed": self.cfg.project.seed,
                        "computed_on": (
                            f"a single blocked holdout: {len(test_rows)} rows held out of "
                            f"{len(train_rows) + len(test_rows)}, test_fraction=0.25"
                        ),
                        "units": "mean drop in roc_auc when the column is shuffled",
                    }
                }
            else:
                report["diagnostics"]["permutation_importance"] = {
                    reference: {"skipped": "held-out block has a single class"}
                }

        self._write_json(report, self.cfg.path("experiments"))
        return report

    # ------------------------------------------------------------------ holdout
    def _holdout_mask(self, features: pd.DataFrame) -> np.ndarray:
        """Rows falling inside any declared study area."""
        inside = np.zeros(len(features), dtype=bool)
        for area in self.cfg.evaluation.study_areas:
            inside |= E.points_in_bounds(features["x"], features["y"], self._area_bounds(area))
        return inside

    def _record_holdout_evaluation(self, entry: dict[str, Any]) -> int:
        """Append one evaluation to the audit log; return how many preceded it.

        Append-only and one JSON object per line, so a partly written file costs at most the
        last record and the history cannot be quietly rewritten in place.
        """
        path = self.cfg.path("holdout_log")
        path.parent.mkdir(parents=True, exist_ok=True)
        previous: list[dict[str, Any]] = []
        if path.exists():
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    previous.append(json.loads(line))
                except ValueError:  # pragma: no cover - a truncated tail is not fatal here
                    log.warning("%s has an unparseable line; it is excluded from the count", path.name)
        entry["evaluation_index"] = len(previous) + 1
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, default=_json_default) + "\n")
        return len(previous)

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

    #: Edge densification (in source-CRS units) applied before reprojecting study-area bounds.
    _AREA_DENSIFY_STEPS = 100

    def _area_bounds(self, area) -> list[float]:
        """Study-area bounds in the metric CRS, converting from lon/lat when declared.

        The edges of a lon/lat rectangle are not straight lines in a projected CRS, and their
        extremum is not always at a corner: along a constant-latitude edge the UTM northing is
        minimal *at the central meridian*, so a box straddling it dips ~100 m below the bbox of
        its four corners. The outline is therefore densified before transforming, which makes
        the resulting bounds cover the requested region whatever its position in the zone.
        """
        bounds = [float(b) for b in area.bounds]
        if area.crs and str(area.crs) != str(self.crs):
            outline = shapely.box(bounds[0], bounds[1], bounds[2], bounds[3])
            step = max(bounds[2] - bounds[0], bounds[3] - bounds[1]) / self._AREA_DENSIFY_STEPS
            if step > 0:
                outline = shapely.segmentize(outline, step)
            reprojected = gpd.GeoSeries([outline], crs=area.crs).to_crs(self.crs)
            bounds = [float(v) for v in reprojected.total_bounds]
        return bounds

    def _prediction_grid(self) -> gpd.GeoDataFrame:
        return self._grid_in(self._prediction_area())

    def prediction_lattice(self) -> heatmap.Lattice:
        """The prediction grid as a raster: one pixel per cell of `_prediction_grid`, centred on its point.

        For rasters built to be sampled at those cells (`scripts/fetch_rasters.py`): written on this
        lattice, a cell reads the value of its own square, and a training sample that of the square
        containing it. The axes are `heatmap.grid_axes`, as for the cells and the heat maps.
        """
        step = self.cfg.predict.grid_resolution_m
        xs, ys = heatmap.grid_axes(self._prediction_area().bounds, step, max_cells=self.cfg.predict.max_grid_cells)
        return heatmap.Lattice(xs, ys, step, self.crs)

    def _prediction_area(self) -> shapely.Geometry:
        boundary = io.read_vec(self.cfg.path("boundary"), crs=self.crs, assume_crs=self.cfg.declared_crs("boundary"))
        return (
            boundary.geometry.union_all() if hasattr(boundary.geometry, "union_all") else boundary.geometry.unary_union
        )

    def _grid_in(self, area: shapely.Geometry) -> gpd.GeoDataFrame:
        """Cell centres inside ``area`` on the axes of :func:`heatmap.grid_axes`, which the rasters share."""
        step = self.cfg.predict.grid_resolution_m
        xs, ys = heatmap.grid_axes(area.bounds, step, max_cells=self.cfg.predict.max_grid_cells)
        gx, gy = np.meshgrid(xs, ys)
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=self.crs)
        inside = pts[pts.geometry.within(area)].reset_index(drop=True)
        inside["cell_id"] = np.arange(len(inside))
        inside["x"] = inside.geometry.x
        inside["y"] = inside.geometry.y
        log.info("prediction grid: %d cells at %g m", len(inside), step)
        return inside

    def _write_json(self, payload: Any, path: Path) -> None:
        """Round, serialise strictly, then write. Never the other way round.

        ``allow_nan=False`` refuses to emit the ``NaN`` and ``Infinity`` literals, which are not
        JSON and which a strict parser on the other end will reject - after the file has been
        handed to a partner. Because the whole string is built before anything is written, a
        refusal leaves no half-written artefact behind. Floats are rounded to
        :data:`ARTEFACT_DECIMALS` on the way out (:func:`_round_floats`) - at the boundary
        only, never in the computation.
        """
        text = json.dumps(_round_floats(payload), indent=2, default=_json_default, allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _tabular_score(bundle: dict[str, Any], feats: pd.DataFrame) -> np.ndarray:
    """A tabular model's score per row of ``feats``, NaN where no feature is usable - as ``run_predict`` scores."""
    columns = bundle["feature_columns"]
    score = np.full(len(feats), np.nan)
    usable = np.flatnonzero(feats[columns].notna().any(axis=1).to_numpy()) if len(feats) else np.zeros(0, dtype=int)
    if len(usable):
        score[usable] = bundle["model"].positive_proba(feats.iloc[usable][columns])
    return score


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
    payload = {
        "project": dataclasses.asdict(cfg.project),
        "sampling": dataclasses.asdict(cfg.sampling),
        "features": dataclasses.asdict(cfg.features),
        "models": dataclasses.asdict(cfg.models),
        "graph": dataclasses.asdict(cfg.graph),
        "evaluation": evaluation,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _run_stamp() -> str:
    """UTC, whole seconds, ISO 8601 basic form with a trailing ``Z`` - e.g. ``20260908T103818Z``.

    Microseconds and a ``+00:00`` offset add nothing to an identifier and make it awkward to
    quote, sort by eye, or paste into a file name.
    """
    return _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def _label_state_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Positives broken down by the evidence behind them, so a metric can be read in context."""
    if sampling.LABEL_STATE_COL not in frame.columns:
        return {}
    positives = frame[frame[sampling.LABEL_COL] == 1]
    return {str(k): int(v) for k, v in positives[sampling.LABEL_STATE_COL].value_counts().items()}


#: Decimal places every float is rounded to when it is written to an artefact.
ARTEFACT_DECIMALS = 6


def _round_floats(value: Any) -> Any:
    """Round every float in a payload, uniformly, as the last step before serialisation.

    Two figures that are equal in principle can differ in the fifteenth decimal for no better
    reason than the order the floating-point additions happened in - the clipped hazard area
    is summed cell by cell, the total is one polygon operation. Printing that difference
    invites a reader to look for meaning in noise. Six decimals is finer than anything here is
    measured to: a square metre in km2 is 1e-6.

    One rule for every float, not a list of keys to treat specially, so a field added later
    cannot be forgotten. The rounding happens **only on the way out**: nothing computed from
    these values is ever rounded, and the ordering of a ranking is fixed before this runs.
    """
    if isinstance(value, float):
        return round(value, ARTEFACT_DECIMALS)
    if isinstance(value, dict):
        return {k: _round_floats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(v) for v in value]
    if isinstance(value, np.floating):
        return round(float(value), ARTEFACT_DECIMALS)
    return value


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if np.isfinite(value) else str(value)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, F.FeatureSpec):
        return {"numeric": obj.numeric, "categorical": obj.categorical}
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _version() -> str:
    from landrelease import __version__

    return __version__

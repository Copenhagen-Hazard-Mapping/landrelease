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
from typing import Any, Dict, List, Optional

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import shapely

from landrelease import crs as crs_mod
from landrelease import evaluation as E
from landrelease import features as F
from landrelease import io, sampling, synthetic
from landrelease.config import FEATURE_SETS, Config
from landrelease.models import build_model

log = logging.getLogger(__name__)

#: A model artifact is named after a model, never after a path. Validated before the name is
#: joined onto the models directory, so ``--model ../../etc/whatever`` cannot walk out of it.
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

#: Suffix of the digest written beside every ``.joblib``.
DIGEST_SUFFIX = ".sha256"


class ModelIntegrityError(RuntimeError):
    """Raised when a model artifact does not match the digest recorded beside it."""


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
            f"invalid model name {model_name!r}: expected letters, digits, '_' or '-' "
            f"(a model name, not a path)"
        )
    base = models_dir.resolve()
    path = (base / f"{model_name}.joblib").resolve()
    if base not in path.parents:
        raise ValueError(f"model {model_name!r} resolves outside {base}")
    return path


def _write_model(bundle: Dict[str, Any], path: Path) -> Path:
    """Write a model bundle and record its digest beside it."""
    joblib.dump(bundle, path)
    path.with_suffix(path.suffix + DIGEST_SUFFIX).write_text(f"{_sha256(path)}  {path.name}\n")
    return path


def _load_model(path: Path) -> Dict[str, Any]:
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


@dataclass
class PipelineResult:
    metrics: Dict[str, dict] = field(default_factory=dict)
    model_paths: Dict[str, Path] = field(default_factory=dict)
    predictions_path: Optional[Path] = None


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat()


class Pipeline:
    """Stateful runner around a :class:`Config`."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._crs: Optional[str] = None

    @property
    def crs(self) -> str:
        """The resolved metric CRS, derived once from the hazard layer."""
        if self._crs is None:
            reference = io.read_vec(self.cfg.path("hazards"))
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

    def run_sampling(self) -> gpd.GeoDataFrame:
        samples = sampling.build_samples(self.cfg)
        sampling.save_samples(samples, self.cfg)
        return samples

    def run_features(self, samples: Optional[gpd.GeoDataFrame] = None) -> pd.DataFrame:
        if samples is None:
            samples = sampling.load_samples(self.cfg)
        feats = F.build_features(self.cfg, samples)
        F.save_features(feats, self.cfg)
        return feats

    def run_training(self, features: Optional[pd.DataFrame] = None, feature_set: Optional[str] = None) -> PipelineResult:
        if features is None:
            features = F.load_features(self.cfg)
        feature_set = feature_set or self.cfg.features.feature_set
        spec = F.feature_spec(self.cfg, feature_set)
        clean = self._usable_rows(features, spec)

        X = clean[spec.columns]
        y = clean[sampling.LABEL_COL].to_numpy()
        coords = clean[["x", "y"]].to_numpy(dtype="float64")
        groups = E.spatial_block_labels(clean["x"], clean["y"], self.cfg.evaluation.block_size_m)

        result = PipelineResult()
        models_dir = self.cfg.path("models")
        models_dir.mkdir(parents=True, exist_ok=True)

        for name in self.cfg.models.enabled:
            log.info("training %s on %d samples (%s feature set, %d columns)", name, len(clean), feature_set, len(spec))
            cv = E.spatial_cross_validate(
                lambda n=name: build_model(self.cfg, n, feature_set),
                X,
                y,
                groups,
                n_splits=self.cfg.evaluation.n_splits,
                coords=coords,
            )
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
                "cv_metrics": cv,
                "n_samples": len(clean),
                "n_positives": int((y == 1).sum()),
                "created_utc": _now(),
                "landrelease_version": _version(),
            }
            path = _write_model(bundle, _model_path(models_dir, name))
            result.model_paths[name] = path
            result.metrics[name] = cv
            log.info("[%s] spatial-CV mean: %s", name, json.dumps(cv.get("mean", {}), sort_keys=True))

        self._write_json(result.metrics, self.cfg.path("metrics"))
        return result

    def run_predict(self, model_name: Optional[str] = None) -> Path:
        model_name = model_name or self.cfg.models.enabled[0]
        bundle = _load_model(_model_path(self.cfg.path("models"), model_name))
        model = bundle["model"]
        cols: List[str] = bundle["feature_columns"]

        grid = self._prediction_grid()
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

        thresholds = self.cfg.evaluation.risk_thresholds
        codes = E.risk_levels(risk, thresholds)
        out = grid.drop(columns=["x", "y"]).copy()
        out["risk"] = risk
        out["risk_level"] = codes
        out["risk_label"] = E.risk_level_names(codes)
        out["model"] = model_name
        path = self.cfg.path("predictions")
        io.write_vec(out, path)
        log.info("risk distribution %s", json.dumps(E.risk_distribution(codes)))
        return path

    def run_all(self) -> PipelineResult:
        self.run_sampling()
        self.run_features()
        result = self.run_training()
        result.predictions_path = self.run_predict()
        return result

    # ------------------------------------------------------------------ experiments
    def run_experiments(self, features: Optional[pd.DataFrame] = None, *, holdout: bool = False) -> Dict[str, Any]:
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

        report: Dict[str, Any] = {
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
                int(in_holdout.sum()), len(features), len(areas),
            )
            if len(development) == 0:
                raise ValueError("every sample falls inside a study area; nothing is left to develop on")

        for feature_set in FEATURE_SETS:
            spec = F.feature_spec(self.cfg, feature_set)
            if not len(spec):
                continue
            clean = self._usable_rows(development, spec)
            groups = E.spatial_block_labels(clean["x"], clean["y"], self.cfg.evaluation.block_size_m)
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
                        prior, self.cfg.path("holdout_log"),
                    )

            report["diagnostics"]["vif"] = E.variance_inflation_factors(clean, spec.numeric)
            reference = self.cfg.models.enabled[0]

            # Importances are measured on a held-out spatial block, not on the training rows.
            # Permuting a column and re-scoring the data the model was fitted on measures
            # memorisation rather than reliance; and for the graph models it does not even do
            # that, because the training points stay in the model's spatial context and hand
            # the unpermuted value straight back to its own permuted copy.
            train_mask, test_mask = E.blocked_holdout(
                groups, test_fraction=0.25, seed=self.cfg.project.seed
            )
            train_rows = np.flatnonzero(train_mask)
            test_rows = np.flatnonzero(test_mask)
            model = build_model(self.cfg, reference, feature_set).fit(
                X.iloc[train_rows], y[train_rows], coords=coords[train_rows]
            )
            report["diagnostics"]["importance_holdout"] = {
                "n_train": len(train_rows),
                "n_test": len(test_rows),
            }
            report["diagnostics"]["impurity_importance"] = {reference: E.impurity_importance(model)}
            if len(np.unique(y[test_rows])) > 1:
                report["diagnostics"]["permutation_importance"] = {
                    reference: E.permutation_importance(
                        model, X.iloc[test_rows], y[test_rows], coords[test_rows], seed=self.cfg.project.seed
                    )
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

    def _record_holdout_evaluation(self, entry: Dict[str, Any]) -> int:
        """Append one evaluation to the audit log; return how many preceded it.

        Append-only and one JSON object per line, so a partly written file costs at most the
        last record and the history cannot be quietly rewritten in place.
        """
        path = self.cfg.path("holdout_log")
        path.parent.mkdir(parents=True, exist_ok=True)
        previous: List[Dict[str, Any]] = []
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

    def _area_bounds(self, area) -> List[float]:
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
        boundary = io.read_vec(self.cfg.path("boundary"), crs=self.crs)
        area = boundary.geometry.union_all() if hasattr(boundary.geometry, "union_all") else boundary.geometry.unary_union
        minx, miny, maxx, maxy = area.bounds
        step = self.cfg.predict.grid_resolution_m
        xs = np.arange(minx + step / 2, maxx, step)
        ys = np.arange(miny + step / 2, maxy, step)
        gx, gy = np.meshgrid(xs, ys)
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(gx.ravel(), gy.ravel()), crs=self.crs)
        inside = pts[pts.geometry.within(area)].reset_index(drop=True)
        inside["cell_id"] = np.arange(len(inside))
        inside["x"] = inside.geometry.x
        inside["y"] = inside.geometry.y
        log.info("prediction grid: %d cells at %g m", len(inside), step)
        return inside

    def _write_json(self, payload: Any, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=_json_default))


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


def _label_state_counts(frame: pd.DataFrame) -> Dict[str, int]:
    """Positives broken down by the evidence behind them, so a metric can be read in context."""
    if sampling.LABEL_STATE_COL not in frame.columns:
        return {}
    positives = frame[frame[sampling.LABEL_COL] == 1]
    return {str(k): int(v) for k, v in positives[sampling.LABEL_STATE_COL].value_counts().items()}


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

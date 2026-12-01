# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The paper's experiment suite, run by ``landrelease experiment``.

Cross-validation of every enabled model on each feature set, the negative-sampling strategy matrix, the held-out
study areas (scored only on request, every look logged) and the multicollinearity and importance diagnostics, all
written to ``experiments.json``. What it deliberately does not do: train the models a run maps with, or tune
anything - it reports, and the choices stay with whoever reads the report.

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

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from landrelease import evaluation as E
from landrelease import features as F
from landrelease import sampling
from landrelease.artefacts import _json_default, _label_state_counts, _now
from landrelease.config import FEATURE_SETS, Config
from landrelease.models import build_model

if TYPE_CHECKING:
    from landrelease.pipeline import Pipeline

log = logging.getLogger(__name__)


class _Split(NamedTuple):
    """The development rows, which rows were held out of them, and the settings fingerprint."""

    development: pd.DataFrame
    in_holdout: np.ndarray
    fingerprint: str


class _Rows(NamedTuple):
    """One feature set's usable development rows, their spatial blocks and the model inputs."""

    clean: pd.DataFrame
    groups: np.ndarray
    grid: E.BlockGrid | None
    X: pd.DataFrame
    y: np.ndarray
    coords: np.ndarray


def run_experiments(
    pipe: Pipeline,
    fingerprint_of: Callable[[Config], str],
    features: pd.DataFrame | None = None,
    *,
    holdout: bool = False,
) -> dict[str, Any]:
    """Reproduce the paper's experiment structure over the configured models.

    Three axes: negative-sampling strategy (train x test dataset), feature-set size (7 base vs 18 expanded) and
    held-out study areas. ``fingerprint_of`` is ``pipeline._development_fingerprint``, passed in: no pipeline import.
    Why study areas are scored only with ``holdout=True``, and every look is logged: see the module docstring.
    """
    if features is None:
        features = F.load_features(pipe.cfg)

    report = _report_skeleton(pipe, features)
    areas = list(pipe.cfg.evaluation.study_areas)
    split = _development_split(pipe, features, areas, fingerprint_of)
    report["development"] = _development_record(split, areas)
    if areas:
        _announce_holdout(features, split, areas)

    for feature_set in FEATURE_SETS:
        spec = F.feature_spec(pipe.cfg, feature_set)
        if not len(spec):
            continue
        rows = _prepare_rows(pipe, split.development, spec)
        models = _cross_validate_models(pipe, feature_set, rows)
        report["feature_sets"][feature_set] = {"n_features": len(spec), "columns": spec.columns, "models": models}

        if feature_set != pipe.cfg.features.feature_set:
            continue
        # The remaining experiments run on the configured feature set only.
        if pipe.cfg.evaluation.strategy_matrix:
            report["strategy_matrix"] = _strategy_matrix(pipe, feature_set, spec, rows)

        # Scored from the *full* frame, not `development`: study_area_evaluation makes the
        # train-outside / test-inside split itself, and there is nothing inside to test on
        # once the holdout rows have been removed.
        if areas and not holdout:
            report["study_areas"] = _study_areas_not_scored(areas)
        elif areas:
            report["study_areas"], prior = _score_study_areas(pipe, features, spec, feature_set, areas, split)
            _warn_if_scored_before(pipe, prior)

        report["diagnostics"] = _diagnostics(pipe, feature_set, spec, rows)

    pipe._write_json(report, pipe.cfg.path("experiments"))
    return report


def _report_skeleton(pipe: Pipeline, features: pd.DataFrame) -> dict[str, Any]:
    """The report's header and sampling summary, with the experiment sections still empty."""
    return {
        "created_utc": _now(),
        "crs": str(pipe.crs),
        "n_samples": len(features),
        "sampling": {
            "strategy": pipe.cfg.sampling.strategy,
            "hard_mode": pipe.cfg.sampling.hard_mode,
            "hard_buffers_m": list(pipe.cfg.sampling.hard_buffers_m),
            "counts": features[sampling.SOURCE_COL].value_counts().to_dict(),
            "positive_label_states": list(pipe.cfg.sampling.positive_label_states),
            "label_state_counts": _label_state_counts(features),
        },
        "feature_sets": {},
        "strategy_matrix": {},
        "study_areas": {},
        "diagnostics": {},
    }


def _development_split(
    pipe: Pipeline, features: pd.DataFrame, areas: list, fingerprint_of: Callable[[Config], str]
) -> _Split:
    """The rows outside every study area, the mask of those inside, and the settings fingerprint."""
    in_holdout = _holdout_mask(pipe, features) if areas else np.zeros(len(features), dtype=bool)
    development = features[~in_holdout].reset_index(drop=True)
    fingerprint = fingerprint_of(pipe.cfg)
    return _Split(development, in_holdout, fingerprint)


def _development_record(split: _Split, areas: list) -> dict[str, Any]:
    """The report's ``development`` section."""
    return {
        "n_development": int(len(split.development)),
        "n_holdout": int(split.in_holdout.sum()),
        "held_out_areas": [a.name for a in areas],
        "fingerprint": split.fingerprint,
    }


def _announce_holdout(features: pd.DataFrame, split: _Split, areas: list) -> None:
    """Log what is held out; refuse a split that leaves nothing to develop on."""
    log.info(
        "holding out %d of %d row(s) across %d study area(s); every tuning number below is computed without them",
        int(split.in_holdout.sum()),
        len(features),
        len(areas),
    )
    if len(split.development) == 0:
        raise ValueError("every sample falls inside a study area; nothing is left to develop on")


def _prepare_rows(pipe: Pipeline, development: pd.DataFrame, spec: F.FeatureSpec) -> _Rows:
    """One feature set's usable rows, blocked as cross-validation blocks them."""
    clean = pipe._usable_rows(development, spec)
    groups = pipe._block_groups(clean)
    grid = pipe._block_grid(clean, groups)
    X = clean[spec.columns]
    y = clean[sampling.LABEL_COL].to_numpy()
    coords = clean[["x", "y"]].to_numpy(dtype="float64")
    return _Rows(clean, groups, grid, X, y, coords)


def _cross_validate_models(pipe: Pipeline, feature_set: str, rows: _Rows) -> dict[str, Any]:
    """The mean spatial-CV figures of every enabled model on one feature set."""
    models: dict[str, Any] = {}
    for name in pipe.cfg.models.enabled:
        cv = E.spatial_cross_validate(
            lambda n=name, fs=feature_set: build_model(pipe.cfg, n, fs),
            rows.X,
            rows.y,
            rows.groups,
            n_splits=pipe.cfg.evaluation.n_splits,
            grid=rows.grid,
            block_buffer_m=pipe.cfg.evaluation.block_buffer_m,
            threshold=pipe.cfg.evaluation.threshold,
            coords=rows.coords,
            fold_seed=pipe.cfg.evaluation.fold_seed,
        )
        models[name] = cv.get("mean", {})
    return models


def _strategy_matrix(pipe: Pipeline, feature_set: str, spec: F.FeatureSpec, rows: _Rows) -> dict[str, Any]:
    """The negative-sampling strategy matrix of every enabled model."""
    matrix: dict[str, Any] = {}
    for name in pipe.cfg.models.enabled:
        matrix[name] = E.strategy_matrix(
            lambda n=name, fs=feature_set: build_model(pipe.cfg, n, fs),
            rows.clean,
            spec.columns,
            rows.groups,
            seed=pipe.cfg.project.seed,
            threshold=pipe.cfg.evaluation.threshold,
        )
    return matrix


def _study_areas_not_scored(areas: list) -> dict[str, Any]:
    """The ``study_areas`` section when the holdout was not requested."""
    return {
        "evaluated": False,
        "reason": (
            "study areas are not scored unless holdout=True (CLI: "
            "`landrelease experiment --holdout`). Every look spends part of what "
            "makes them held out, so scoring is a deliberate, logged act."
        ),
        "areas": [a.name for a in areas],
    }


def _score_study_areas(
    pipe: Pipeline, features: pd.DataFrame, spec: F.FeatureSpec, feature_set: str, areas: list, split: _Split
) -> tuple[dict[str, Any], int]:
    """Every study area scored by every enabled model, the look logged; the section and the prior looks."""
    scored = {}
    full = pipe._usable_rows(features, spec)
    for area in areas:
        bounds = pipe._area_bounds(area)
        scored[area.name] = {
            "bounds_metric": bounds,
            "description": area.description,
            "models": {
                name: E.study_area_evaluation(
                    lambda n=name, fs=feature_set: build_model(pipe.cfg, n, fs),
                    full,
                    spec.columns,
                    bounds,
                    threshold=pipe.cfg.evaluation.threshold,
                )
                for name in pipe.cfg.models.enabled
            },
        }
    prior = _record_holdout_evaluation(
        pipe,
        {
            "utc": _now(),
            "areas": [a.name for a in areas],
            "models": list(pipe.cfg.models.enabled),
            "feature_set": feature_set,
            "fingerprint": split.fingerprint,
            "n_development": int(len(split.development)),
            "n_holdout": int(split.in_holdout.sum()),
        },
    )
    section = {"evaluated": True, "n_prior_evaluations": prior, "fingerprint": split.fingerprint, "areas": scored}
    return section, prior


def _warn_if_scored_before(pipe: Pipeline, prior: int) -> None:
    """Say how often this holdout has been looked at before, if at all."""
    if prior:
        log.warning(
            "this holdout has been scored %d time(s) before (see %s). Each look at a "
            "different candidate is another round of selection pressure on a set that "
            "is meant to be untouched; report the count alongside the metric.",
            prior,
            pipe.cfg.path("holdout_log"),
        )


def _diagnostics(pipe: Pipeline, feature_set: str, spec: F.FeatureSpec, rows: _Rows) -> dict[str, Any]:
    """Multicollinearity and the importances of the first enabled model, on a held-out spatial block."""
    diagnostics: dict[str, Any] = {}
    # Exported as a ranking beside the importances: multicollinearity is what makes a
    # Logistic Regression coefficient untrustworthy, so it is read together with them.
    diagnostics["vif"] = E.as_ranking(E.variance_inflation_factors(rows.clean, spec.numeric))
    reference = pipe.cfg.models.enabled[0]

    # Importances are measured on a held-out spatial block, not on the training rows.
    # Permuting a column and re-scoring the data the model was fitted on measures
    # memorisation rather than reliance; and for the graph models it does not even do
    # that, because the training points stay in the model's spatial context and hand
    # the unpermuted value straight back to its own permuted copy.
    train_mask, test_mask = E.blocked_holdout(rows.groups, test_fraction=0.25, seed=pipe.cfg.project.seed)
    train_rows = np.flatnonzero(train_mask)
    test_rows = np.flatnonzero(test_mask)
    model = build_model(pipe.cfg, reference, feature_set).fit(
        rows.X.iloc[train_rows], rows.y[train_rows], coords=rows.coords[train_rows]
    )
    diagnostics["importance_holdout"] = {
        "n_train": len(train_rows),
        "n_test": len(test_rows),
    }
    diagnostics["impurity_importance"] = {reference: E.as_ranking(E.impurity_importance(model))}
    diagnostics["permutation_importance"] = {
        reference: _permutation_importance(pipe, model, rows, train_rows, test_rows)
    }
    return diagnostics


def _permutation_importance(
    pipe: Pipeline, model: Any, rows: _Rows, train_rows: np.ndarray, test_rows: np.ndarray
) -> dict[str, Any]:
    """The reference model's permutation importance on the held-out block, or why it was skipped."""
    if len(np.unique(rows.y[test_rows])) > 1:
        repeats = pipe.cfg.evaluation.permutation_importance.n_repeats
        drops = E.permutation_importance(
            model,
            rows.X.iloc[test_rows],
            rows.y[test_rows],
            rows.coords[test_rows],
            n_repeats=repeats,
            seed=pipe.cfg.project.seed,
        )
        return {
            "ranking": E.as_ranking(drops),
            "scorer": "roc_auc",
            "threshold_free": True,
            "threshold": None,
            "n_repeats": repeats,
            "seed": pipe.cfg.project.seed,
            "computed_on": (
                f"a single blocked holdout: {len(test_rows)} rows held out of "
                f"{len(train_rows) + len(test_rows)}, test_fraction=0.25"
            ),
            "units": "mean drop in roc_auc when the column is shuffled",
        }
    return {"skipped": "held-out block has a single class"}


def _holdout_mask(pipe: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Rows falling inside any declared study area."""
    inside = np.zeros(len(features), dtype=bool)
    for area in pipe.cfg.evaluation.study_areas:
        inside |= E.points_in_bounds(features["x"], features["y"], pipe._area_bounds(area))
    return inside


def _record_holdout_evaluation(pipe: Pipeline, entry: dict[str, Any]) -> int:
    """Append one evaluation to the audit log; return how many preceded it.

    Append-only and one JSON object per line, so a partly written file costs at most the
    last record and the history cannot be quietly rewritten in place.
    """
    path = pipe.cfg.path("holdout_log")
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

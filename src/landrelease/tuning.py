# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""One study of the nested search: a model, a search seed and an outer fold (plan sections 6.0 and 6.1).

- **Outer training rows** are those whose group is not in the held-out fold (:mod:`landrelease.outer_regions`).
- **Inner folds** are the seeded balanced assignment of their groups (seed ``SeedSequence([s, o])``,
  ``evaluation.n_splits`` folds), with the block buffer around each inner test fold, as ``evaluation.fit_folds``
  trains; a fold whose training or test half holds one class only is skipped, as there.
- **Inner objective:** each inner fold's model scores the cells of the inner sample whose group it held out
  (:mod:`landrelease.tuning_prepare`); the objective is the mean capture at the four budgets over the scored cells
  (:mod:`landrelease.cell_sample`). Nothing of the held-out fold enters: no row, no cell, no ground, and every
  imputer, scaler or encoder is fitted inside the inner fold (``models.Model.fit``).
- **The study** is Optuna's TPE (seed ``SeedSequence([s, o, model index])``), sequential, the model on one core;
  **trial 0 is the current defaults** (:func:`landrelease.tuning_spaces.trial_zero`). The best trial is the highest
  inner objective, a tie going to the earlier trial.
- **Outer score:** the defaults and the best parameters are each fitted on all outer training rows (block buffer
  around the held-out fold) and scored on the held-out fold: capture on its cell sample, PR and ROC AUC, and PoD and
  the false-alarm rate at the threshold on its samples.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    import optuna
except ImportError as missing:  # pragma: no cover - the optional extra is installed where the search runs
    raise ImportError("the nested search needs the optional 'tuning' extra (Optuna)") from missing

from landrelease import cell_sample as CS
from landrelease import outer_regions as OR
from landrelease import records, repeats
from landrelease import tuning_prepare as TP
from landrelease import tuning_spaces as TS
from landrelease.config import Config, load_config
from landrelease.folds import split_indices
from landrelease.pipeline import Pipeline
from landrelease.sampling import LABEL_COL

log = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Inputs:
    """Everything one study reads: the seeded config, the rows, the outer split's rows and the two cell samples."""

    cfg: Config
    model: str
    seed: int
    fold: int
    rows: repeats.Rows
    outer_train: np.ndarray
    outer_test: np.ndarray
    inner: CS.CellSample
    inner_X: pd.DataFrame
    outer: CS.CellSample
    outer_X: pd.DataFrame


@dataclasses.dataclass(frozen=True)
class InnerFold:
    number: int
    train: np.ndarray
    test: np.ndarray


@dataclasses.dataclass(frozen=True)
class Evaluation:
    value: float
    captures: list[float]
    pr_auc: float | None
    n_folds: int
    seconds: float


def quiet_optuna() -> None:
    """Optuna's per-trial lines would fill the logs; warnings stay."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def inner_seed(seed: int, fold: int, k: int | None = None) -> int:
    """The inner folds' seed: ``SeedSequence([s, o])``; the pilot's other assignments add ``k``."""
    entropy = [int(seed), int(fold)] + ([] if k is None else [int(k)])
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def sampler_seed(seed: int, fold: int, model_index: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(fold), int(model_index)]).generate_state(1)[0])


def load_inputs(config: Path, set_dir: Path, seed: int, fold: int, model: str, full: bool = False) -> Inputs:
    """A study's inputs; ``full`` takes the whole inner area at weight 1 instead of the prepared sample."""
    cfg = repeats.repeat_config(load_config(config), repeats.SEEDED, seed, [model])
    repeats.require_samples(cfg, set_dir)
    rows = repeats.training_rows(Pipeline(cfg))
    split = OR.OuterSplit.read(set_dir / TP.SHARED / TP.SPLIT)
    row_fold = split.fold_of(rows.groups)
    inner, inner_X = TP.full_inner(cfg, set_dir, fold) if full else TP.read_sample(set_dir, TP.INNER, seed, fold)
    outer, outer_X = TP.read_sample(set_dir, TP.OUTER, seed, fold)
    train, test = np.flatnonzero((row_fold != fold) & (row_fold != OR.NO_FOLD)), np.flatnonzero(row_fold == fold)
    return Inputs(cfg, model, int(seed), int(fold), rows, train, test, inner, inner_X, outer, outer_X)


def _two_classes(y: np.ndarray, *parts: np.ndarray) -> bool:
    return all(len(np.unique(y[p])) == 2 for p in parts)


def _buffered(inputs: Inputs, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    grid, buffer_m = inputs.rows.grid, float(inputs.cfg.evaluation.block_buffer_m)
    if grid is None or buffer_m <= 0:
        return train
    return grid.training_rows(train, set(np.unique(inputs.rows.groups[test]).tolist()), buffer_m)


def inner_folds(inputs: Inputs, seed: int) -> list[InnerFold]:
    """The scored inner folds of the outer training rows, buffered; ``seed`` orders the groups."""
    groups, y = inputs.rows.groups, inputs.rows.clean[LABEL_COL].to_numpy()
    sub = inputs.outer_train
    n_splits = max(2, min(int(inputs.cfg.evaluation.n_splits), len(np.unique(groups[sub]))))
    out = []
    for number, (tr, te) in enumerate(split_indices(groups[sub], y[sub], n_splits, seed)):
        train, test = sub[tr], sub[te]
        if not _two_classes(y, train, test):
            continue
        train = _buffered(inputs, train, test)
        if _two_classes(y, train):
            out.append(InnerFold(number, train, test))
    return out


def _fit(inputs: Inputs, params: dict[str, Any], train: np.ndarray):
    X, y = inputs.rows.clean[inputs.rows.spec.columns], inputs.rows.clean[LABEL_COL].to_numpy()
    model = TS.build(inputs.cfg, inputs.model, params)
    model.fit(X.iloc[train], y[train])
    return model


def evaluate(inputs: Inputs, params: dict[str, Any], seed: int) -> Evaluation:
    """The inner objective of ``params`` under the inner folds of ``seed``."""
    started = time.monotonic()
    columns = inputs.rows.spec.columns
    X, y = inputs.rows.clean[columns], inputs.rows.clean[LABEL_COL].to_numpy()
    folds = inner_folds(inputs, seed)
    scores = np.full(len(inputs.inner.cell), np.nan)
    labels, probabilities = [], []
    for fold in folds:
        model = _fit(inputs, params, fold.train)
        labels.append(y[fold.test])
        probabilities.append(model.positive_proba(X.iloc[fold.test]))
        held = np.isin(inputs.inner.group, np.unique(inputs.rows.groups[fold.test]))
        if held.any():
            scores[held] = model.positive_proba(inputs.inner_X.iloc[np.flatnonzero(held)][columns])
    scored = np.isfinite(scores)
    captures = CS.capture(scores[scored], inputs.inner.subset(scored))
    value = CS.objective(captures)
    if value is None:
        raise ValueError(f"seed {inputs.seed}, outer fold {inputs.fold}: the inner area holds no scored hazard ground")
    label, probability = np.concatenate(labels), np.concatenate(probabilities)
    pr_auc = float(average_precision_score(label, probability)) if len(np.unique(label)) == 2 else None
    return Evaluation(value, captures, pr_auc, len(folds), time.monotonic() - started)


def outer_scores(inputs: Inputs, params: dict[str, Any]) -> dict[str, Any]:
    """``params`` fitted on every outer training row and scored on the held-out fold's samples and cells."""
    y = inputs.rows.clean[LABEL_COL].to_numpy()
    test = inputs.outer_test
    model = _fit(inputs, params, _buffered(inputs, inputs.outer_train, test))
    columns = inputs.rows.spec.columns
    probability = model.positive_proba(inputs.rows.clean[columns].iloc[test])
    captures = CS.capture(model.positive_proba(inputs.outer_X[columns]), inputs.outer)
    flagged, truth = probability >= float(inputs.cfg.evaluation.threshold), y[test]
    both = len(np.unique(truth)) == 2
    return {
        "objective": CS.objective(captures),
        "captures": captures,
        "pr_auc": float(average_precision_score(truth, probability)) if both else None,
        "roc_auc": float(roc_auc_score(truth, probability)) if both else None,
        "pod": float(flagged[truth == 1].mean()) if (truth == 1).any() else None,
        "far_rate": float(flagged[truth == 0].mean()) if (truth == 0).any() else None,
        "n_test_rows": len(test),
    }


def _trial_record(trial: optuna.Trial, values: dict[str, Any], evaluation: Evaluation) -> dict[str, Any]:
    return {
        "number": trial.number,
        "values": values,
        "value": evaluation.value,
        "captures": evaluation.captures,
        "pr_auc": evaluation.pr_auc,
        "n_inner_folds": evaluation.n_folds,
        "seconds": evaluation.seconds,
    }


def run_study(inputs: Inputs, trials: int, journal: Path, model_index: int) -> dict[str, Any]:
    """``trials`` trials of ``inputs.model`` from trial 0 = defaults; the best trial and both outer scores."""
    quiet_optuna()
    journal.unlink(missing_ok=True)  # an unfinished study restarts from its first trial (plan section 6.11)
    storage = optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(journal)))
    sampler = optuna.samplers.TPESampler(seed=sampler_seed(inputs.seed, inputs.fold, model_index))
    study = optuna.create_study(storage=storage, sampler=sampler, direction="maximize")
    zero = TS.trial_zero(inputs.cfg, inputs.model)
    study.enqueue_trial(zero)
    seed = inner_seed(inputs.seed, inputs.fold)
    done: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        values = TS.SPACES[inputs.model](trial)
        evaluation = evaluate(inputs, TS.to_params(inputs.model, values), seed)
        done.append(_trial_record(trial, values, evaluation))
        return evaluation.value

    study.optimize(objective, n_trials=int(trials), n_jobs=1, catch=())
    best = max(done, key=lambda r: (r["value"], -r["number"]))
    outer = {
        "defaults": outer_scores(inputs, TS.to_params(inputs.model, zero)),
        "best": outer_scores(inputs, TS.to_params(inputs.model, best["values"])),
    }
    return {
        "seed": inputs.seed,
        "fold": inputs.fold,
        "model": inputs.model,
        "trials": done,
        "best": best,
        "outer": outer,
        "n_outer_train_rows": len(inputs.outer_train),
        "n_inner_cells": len(inputs.inner.cell),
        "inner_area": inputs.inner.n_area,
    }


def pilot_spread(inputs: Inputs, n: int) -> list[float]:
    """The defaults' inner objective under ``n`` other inner fold assignments, ``SeedSequence([s, o, k])``."""
    params = TS.to_params(inputs.model, TS.trial_zero(inputs.cfg, inputs.model))
    return [evaluate(inputs, params, inner_seed(inputs.seed, inputs.fold, k)).value for k in range(1, n + 1)]


def cap_failures(
    groups: np.ndarray, fold: np.ndarray, folds: Iterable[int], max_share: float | None = None
) -> list[str]:
    """Each outer fold whose training rows' largest group is above the cap, with its counts (plan 6.11b)."""
    share = records.MAX_GROUP_SHARE if max_share is None else max_share
    failures = []
    for o in folds:
        training = np.asarray(groups)[np.asarray(fold) != o]
        try:
            records.refuse_oversized_groups(training, share)
        except ValueError:
            counts = pd.Series(training).value_counts()
            failures.append(
                f"outer fold {o}: the largest group holds {int(counts.max())} of {len(training)} rows "
                f"({counts.max() / len(training):.1%}), above {share:.0%}"
            )
    return failures


def choose(studies: Sequence[dict[str, Any]]) -> str:
    """The model whose best trial has the higher inner objective; ties: inner PR AUC, then the random forest."""

    def key(study: dict[str, Any]) -> tuple:
        best = study["best"]
        return (
            best["value"],
            best["pr_auc"] if best["pr_auc"] is not None else -1.0,
            study["model"] == "random_forest",
        )

    return max(studies, key=key)["model"]


def write_json(document: dict[str, Any], path: Path) -> None:
    """Written aside and renamed, so that a file that exists is complete."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(document, indent=2, default=float))
    partial.rename(path)

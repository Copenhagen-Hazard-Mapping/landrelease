# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""One study of the nested search: a model, a search seed and an outer fold (plan sections 6.0 and 6.1).

- **Outer training rows** are those whose group is not in the held-out fold (:mod:`landrelease.outer_regions`).
- **Inner folds** (:data:`INNER_DESIGNS`), seed ``SeedSequence([s, o])``, ``evaluation.n_splits`` folds, with the
  block buffer around each inner test fold, as ``evaluation.fit_folds`` trains; a fold whose training or test half
  holds one class only is skipped, as there.
  - ``blocks`` (the default; the first pilot): the seeded balanced assignment of the cross-validation groups.
  - ``regions`` (owner, 2026-12-02): the same assignment of the outer split's grid regions, so every inner fold holds
    whole regions, as the outer folds do, and the inner test asks the outer one's question: a new region.
- **Inner objective:** each inner fold's model scores the cells of the inner sample whose group it held out
  (:mod:`landrelease.tuning_prepare`); the capture at the four budgets (:mod:`landrelease.cell_sample`) is pooled over
  all scored cells under ``blocks``, and under ``regions`` taken per inner fold over its own cells and averaged over
  the folds, as the outer score is per region fold. A fold whose cells hold no hazard ground has no capture: it is
  left out of the mean and counted. Nothing of the held-out fold enters: no row, no cell, no ground, and every
  imputer, scaler or encoder is fitted inside the inner fold (``models.Model.fit``).
- **Inner repeats** (owner, 2026-12-03): with ``inner_repeats`` N the objective is the mean over N seeded inner
  assignments, k = 0 .. N-1 (:func:`assignment_seeds`; k = 0 is the single assignment's seed), the same N for every
  trial of a study, so trials stay paired. N = 1 is the single assignment exactly.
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
from landrelease import oof_metrics, records, repeats
from landrelease import outer_regions as OR
from landrelease import tuning_prepare as TP
from landrelease import tuning_spaces as TS
from landrelease.config import Config, load_config
from landrelease.folds import split_indices
from landrelease.pipeline import Pipeline
from landrelease.sampling import LABEL_COL

log = logging.getLogger(__name__)

#: The inner fold designs: by cross-validation group (the default) or by the outer split's regions.
INNER_DESIGNS = ("blocks", "regions")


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
    inner_design: str = "blocks"
    region: np.ndarray | None = None
    inner_repeats: int = 1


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
    n_without_ground: int = 0
    values: list[float] = dataclasses.field(default_factory=list)


def quiet_optuna() -> None:
    """Optuna's per-trial lines would fill the logs; warnings stay."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def inner_seed(seed: int, fold: int, k: int | None = None) -> int:
    """The inner folds' seed: ``SeedSequence([s, o])``; the pilot's other assignments add ``k``."""
    entropy = [int(seed), int(fold)] + ([] if k is None else [int(k)])
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def sampler_seed(seed: int, fold: int, model_index: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(fold), int(model_index)]).generate_state(1)[0])


def load_inputs(
    config: Path,
    set_dir: Path,
    seed: int,
    fold: int,
    model: str,
    full: bool = False,
    inner: str = "blocks",
    inner_repeats: int = 1,
) -> Inputs:
    """A study's inputs under the ``inner`` fold design and ``inner_repeats`` assignments; ``full`` takes the whole
    inner area at weight 1."""
    if inner not in INNER_DESIGNS:
        raise ValueError(f"inner fold design {inner!r}; one of {', '.join(INNER_DESIGNS)}")
    if int(inner_repeats) < 1:
        raise ValueError(f"inner repeats {inner_repeats}: at least 1")
    cfg = repeats.repeat_config(load_config(config), repeats.SEEDED, seed, [model])
    repeats.require_samples(cfg, set_dir)
    rows = repeats.training_rows(Pipeline(cfg))
    split = OR.OuterSplit.read(set_dir / TP.SHARED / TP.SPLIT)
    row_fold = split.fold_of(rows.groups)
    sample, inner_X = TP.full_inner(cfg, set_dir, fold) if full else TP.read_sample(set_dir, TP.INNER, seed, fold)
    outer, outer_X = TP.read_sample(set_dir, TP.OUTER, seed, fold)
    train, test = np.flatnonzero((row_fold != fold) & (row_fold != OR.NO_FOLD)), np.flatnonzero(row_fold == fold)
    region = split.region_of_group.reindex(rows.groups).to_numpy(dtype=np.int64)
    parts = (cfg, model, int(seed), int(fold), rows, train, test, sample, inner_X, outer, outer_X)
    return Inputs(*parts, inner_design=inner, region=region, inner_repeats=int(inner_repeats))


def _two_classes(y: np.ndarray, *parts: np.ndarray) -> bool:
    return all(len(np.unique(y[p])) == 2 for p in parts)


def _buffered(inputs: Inputs, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    grid, buffer_m = inputs.rows.grid, float(inputs.cfg.evaluation.block_buffer_m)
    if grid is None or buffer_m <= 0:
        return train
    return grid.training_rows(train, set(np.unique(inputs.rows.groups[test]).tolist()), buffer_m)


def inner_folds(inputs: Inputs, seed: int) -> list[InnerFold]:
    """The scored inner folds of the outer training rows, buffered; ``seed`` orders the groups or the regions."""
    units = inputs.region if inputs.inner_design == "regions" else inputs.rows.groups
    y = inputs.rows.clean[LABEL_COL].to_numpy()
    sub = inputs.outer_train
    n_splits = max(2, min(int(inputs.cfg.evaluation.n_splits), len(np.unique(units[sub]))))
    out = []
    for number, (tr, te) in enumerate(split_indices(units[sub], y[sub], n_splits, seed)):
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


def inner_objective(
    scores: np.ndarray, held: np.ndarray, sample: CS.CellSample, design: str
) -> tuple[float | None, list, int]:
    """The objective, its captures and the inner folds without hazard ground among their cells.

    ``held`` is the number of the inner fold that scored each cell of ``sample`` (-1: none). ``blocks`` pools every
    scored cell; ``regions`` averages the folds' own captures over the folds with ground.
    """
    per_fold = {f: CS.capture(scores[held == f], sample.subset(held == f)) for f in np.unique(held[held >= 0])}
    with_ground = [c for c in per_fold.values() if CS.objective(c) is not None]
    empty = len(per_fold) - len(with_ground)
    if design == "regions":
        if not with_ground:
            return None, [None] * len(oof_metrics.BUDGETS), empty
        captures = [float(np.mean(c)) for c in zip(*with_ground, strict=True)]
        return CS.objective(captures), captures, empty
    scored = held >= 0
    captures = CS.capture(scores[scored], sample.subset(scored))
    return CS.objective(captures), captures, empty


def evaluate(inputs: Inputs, params: dict[str, Any], seed: int) -> Evaluation:
    """The inner objective of ``params`` under the inner folds of ``seed``."""
    started = time.monotonic()
    columns = inputs.rows.spec.columns
    X, y = inputs.rows.clean[columns], inputs.rows.clean[LABEL_COL].to_numpy()
    folds = inner_folds(inputs, seed)
    scores = np.full(len(inputs.inner.cell), np.nan)
    held_by = np.full(len(inputs.inner.cell), -1, dtype=np.int64)
    labels, probabilities = [], []
    for fold in folds:
        model = _fit(inputs, params, fold.train)
        labels.append(y[fold.test])
        probabilities.append(model.positive_proba(X.iloc[fold.test]))
        held = np.isin(inputs.inner.group, np.unique(inputs.rows.groups[fold.test]))
        if held.any():
            scores[held] = model.positive_proba(inputs.inner_X.iloc[np.flatnonzero(held)][columns])
            held_by[held] = fold.number
    value, captures, empty = inner_objective(scores, held_by, inputs.inner, inputs.inner_design)
    if value is None:
        raise ValueError(f"seed {inputs.seed}, outer fold {inputs.fold}: the inner area holds no scored hazard ground")
    label, probability = np.concatenate(labels), np.concatenate(probabilities)
    pr_auc = float(average_precision_score(label, probability)) if len(np.unique(label)) == 2 else None
    return Evaluation(value, captures, pr_auc, len(folds), time.monotonic() - started, empty, [value])


def assignment_seeds(inputs: Inputs, first: int = 0) -> list[int]:
    """The seeds of the ``inputs.inner_repeats`` assignments from k = ``first``; k = 0 is ``SeedSequence([s, o])``."""
    ks = range(first, first + inputs.inner_repeats)
    return [inner_seed(inputs.seed, inputs.fold, k if k else None) for k in ks]


def score(inputs: Inputs, params: dict[str, Any], first: int = 0) -> Evaluation:
    """The inner objective of ``params``: the mean over the assignments from k = ``first`` (one: that assignment's).

    Captures and PR AUC are means too; the inner folds scored are the fewest and those without ground the most of
    any assignment; seconds are the sum.
    """
    runs = [evaluate(inputs, params, s) for s in assignment_seeds(inputs, first)]
    aucs = [r.pr_auc for r in runs if r.pr_auc is not None]
    return Evaluation(
        float(np.mean([r.value for r in runs])),
        [float(np.mean(c)) for c in zip(*(r.captures for r in runs), strict=True)],
        float(np.mean(aucs)) if aucs else None,
        min(r.n_folds for r in runs),
        sum(r.seconds for r in runs),
        max(r.n_without_ground for r in runs),
        [r.value for r in runs],
    )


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
        "n_inner_folds_without_ground": evaluation.n_without_ground,
        "inner_values": evaluation.values,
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
    done: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        values = TS.SPACES[inputs.model](trial)
        evaluation = score(inputs, TS.to_params(inputs.model, values))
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
        "inner_design": inputs.inner_design,
        "inner_repeats": inputs.inner_repeats,
        "trials": done,
        "best": best,
        "outer": outer,
        "n_outer_train_rows": len(inputs.outer_train),
        "n_inner_cells": len(inputs.inner.cell),
        "inner_area": inputs.inner.n_area,
    }


def pilot_spread(inputs: Inputs, n: int) -> list[float]:
    """The defaults' inner objective under ``n`` other sets of ``inner_repeats`` assignments each.

    Set j (1 .. n) is k = j N .. j N + N - 1, ``SeedSequence([s, o, k])``: disjoint from the objective's k = 0 .. N-1
    and from each other, so each value is one more draw of the objective itself; for N = 1 they are k = 1 .. n.
    """
    params = TS.to_params(inputs.model, TS.trial_zero(inputs.cfg, inputs.model))
    return [score(inputs, params, first=j * inputs.inner_repeats).value for j in range(1, n + 1)]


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


def group_shares(groups: np.ndarray, fold: np.ndarray, folds: Iterable[int]) -> dict[str, Any]:
    """Each outer fold's training rows, largest group and its share; and the outer fold holding the largest group."""
    groups, fold = np.asarray(groups), np.asarray(fold)
    rows = []
    for o in folds:
        counts = pd.Series(groups[fold != o]).value_counts()
        largest, n = int(counts.max()) if len(counts) else 0, int(counts.sum())
        share = largest / n if n else 0.0
        rows.append({"fold": int(o), "training_rows": n, "largest_group_rows": largest, "share": share})
    values, counts = np.unique(groups, return_counts=True)
    largest_fold = int(fold[groups == values[int(np.argmax(counts))]][0]) if len(values) else None
    return {"folds": rows, "largest_group_fold": largest_fold}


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

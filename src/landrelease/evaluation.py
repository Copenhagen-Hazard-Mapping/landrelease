# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Evaluation utilities.

Five groups of things live here. A sixth - the metrics that need the prediction grid and the
hazard polygons rather than a table of samples - lives in :mod:`landrelease.areal`, which
depends on geopandas and shapely where this module deliberately does not.

1. :func:`clf_metrics` - a compact, robust set of binary-classification metrics. F1 is
   macro-averaged over both classes, as the paper argues it must be: missing a hazard costs
   lives, and flagging clear ground costs the socio-economic benefit of releasing it. It also
   carries the mine-action gate metrics (:func:`gate_metrics`): PoD, its Wilson interval, and
   the false-alarm *rate*. The per-area false-alarm figure a CWA 14747 reader expects is not
   here - it needs the prediction grid, and lives in :mod:`landrelease.areal`.
2. Spatially-blocked cross-validation. Samples close together are strongly correlated, so a
   naive random split leaks information and inflates scores. Points are grouped into square
   blocks and whole blocks stay inside one fold.
3. The paper's experiment structure: the train-dataset x test-dataset matrix over negative
   sampling strategies (Fig. 7 and 8), and held-out study areas (Fig. 9 and 10).
4. Diagnostics the paper reports on: multicollinearity (VIF, Table 2), feature importance
   (Tables 3 and 4) and the five-level risk banding used for the maps (section 6.5).
5. The shape the artefacts want: :func:`as_ranking` turns an importance or VIF mapping into an
   ordered list, and :func:`flagged_band_min` names the risk band the operating threshold opens.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from landrelease.folds import split_indices
from landrelease.sampling import HARD, KIND_COL, LABEL_COL, POSITIVE, RANDOM, SOURCE_COL, ZERO_LAND

log = logging.getLogger(__name__)

#: Names of the five risk bands, from the lowest probability band upward (section 6.5).
RISK_LEVELS = ("very low", "low", "medium", "high", "very high")


# --------------------------------------------------------------------------- metrics


def confusion_counts(y, pred) -> dict[str, int]:
    """The four cells of the binary confusion matrix, as plain ints."""
    y = np.asarray(y) == 1
    pred = np.asarray(pred) == 1
    return {
        "tp": int((y & pred).sum()),
        "fp": int((~y & pred).sum()),
        "tn": int((~y & ~pred).sum()),
        "fn": int((y & ~pred).sum()),
    }


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> list[float] | None:
    """Wilson score interval for a binomial proportion; ``None`` when there is nothing to bound.

    CWA 14747 asks for a binomial interval on PoD, and Wilson is the one to use: the textbook
    normal approximation runs off the end of [0, 1] and collapses to zero width at p = 0 or 1,
    which is exactly where a detection-reliability number tends to sit.
    """
    if trials <= 0:
        return None
    z = float(norm.ppf(1 - (1 - confidence) / 2))
    p = successes / trials
    denom = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denom
    half = z / denom * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    # At the extremes the endpoints are exactly 0 and 1 - the score equation's root at
    # p_hat = 0 is p = 0 - but centre and half are then two nearly equal floats whose
    # difference lands around 1e-17. Reported as a confidence bound that is noise, so the
    # exact value is used where it is known exactly.
    return [0.0 if successes == 0 else float(lo), 1.0 if successes == trials else float(hi)]


def metrics_from_counts(counts: dict[str, int]) -> dict[str, object]:
    """PoD, its Wilson interval and the false-alarm rate, from confusion counts alone.

    Separated out so the pooled figures of a cross-validation can be computed from summed
    counts rather than by averaging per-fold ratios - see :func:`spatial_cross_validate`.

    ``pod`` is recall under the name a mine-action reader knows (CWA 14747 §8.5: detected
    targets over total targets). ``far_rate`` is ``FP / (FP + TN)``, the ML false-positive
    rate. It is **not** the per-area FAR of CWA 14747, which divides by the size of the area
    searched and needs a grid; that one is :func:`landrelease.areal.far_per_km2`.

    An undefined metric is ``None``, never ``0.0``: with no positives there is no PoD, and
    reporting zero would read as "found nothing" rather than "nothing to find". ``None``
    rather than NaN because these values are written to JSON, where NaN is not valid.
    """
    positives = counts["tp"] + counts["fn"]
    negatives = counts["fp"] + counts["tn"]
    return {
        "pod": float(counts["tp"] / positives) if positives else None,
        "pod_ci95": wilson_interval(counts["tp"], positives),
        "far_rate": float(counts["fp"] / negatives) if negatives else None,
    }


def gate_metrics(y, pred) -> dict[str, object]:
    """The gate metrics at a fixed threshold: confusion matrix, PoD, FAR rate."""
    counts = confusion_counts(y, pred)
    return {**metrics_from_counts(counts), "confusion_matrix": counts}


def clf_metrics(y, pred, prob: Sequence[float] | None = None) -> dict[str, float]:
    """Binary classification metrics; probability-based metrics added when ``prob`` given.

    Carries the gate metrics of :func:`gate_metrics` as well. ``pod`` duplicates ``recall`` by
    design - one computation, two names - so that a report can be read by whichever vocabulary
    its audience uses without anyone recomputing anything.
    """
    y = np.asarray(y)
    res: dict[str, float] = {
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }
    res.update(gate_metrics(y, pred))
    if prob is not None and len(np.unique(y)) > 1:
        res["roc_auc"] = float(roc_auc_score(y, prob))
        res["average_precision"] = float(average_precision_score(y, prob))
    return res


def as_ranking(values: dict[str, float] | None) -> list[dict[str, object]] | None:
    """A ``{name: value}`` mapping as an ordered list of ``{"feature", "value"}``, best first.

    A ranking is an ordered thing and a JSON object is not: readers, diffs and every language
    that parses the artefact are entitled to reorder a mapping's keys. Writing the order out
    as a list makes "third most important feature" a fact of the file rather than a property
    of whoever serialised it. NaN becomes ``None`` on the way out - it is not valid JSON, and
    a VIF that could not be computed is not a VIF of zero.
    """
    if values is None:
        return None
    ordered = sorted(values.items(), key=lambda kv: -np.inf if np.isnan(kv[1]) else kv[1], reverse=True)
    out: list[dict[str, object]] = []
    for name, value in ordered:
        entry: dict[str, object] = {"feature": name, "value": float(value)}
        if not np.isfinite(value):
            # JSON has no NaN and no infinity, and this project writes strict JSON. The value
            # becomes null and the finding survives as a word: a VIF of infinity means a column
            # is perfectly collinear with the others, which is not the same as a missing number.
            entry["value"] = None
            entry["non_finite"] = "nan" if np.isnan(value) else ("inf" if value > 0 else "-inf")
        out.append(entry)
    return out


def spatial_block_labels(x: Sequence[float], y: Sequence[float], block_size_m: float) -> np.ndarray:
    """Assign each point to a square spatial block, returning integer group ids."""
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if len(x) == 0:
        return np.zeros(0, dtype=np.int64)
    bx = np.floor((x - x.min()) / block_size_m).astype(np.int64)
    by = np.floor((y - y.min()) / block_size_m).astype(np.int64)
    keys = bx * (by.max() + 1) + by
    _, groups = np.unique(keys, return_inverse=True)  # densify to 0..n_groups-1
    return groups


@dataclass(frozen=True)
class BlockGrid:
    """Where each row sits inside its spatial block - what a dead zone between folds needs.

    ``spatial_block_labels`` returns dense ids, which say *that* two rows share a block and
    nothing about which blocks touch. Separating a fold from the one being scored needs both:
    how far a row is from each edge of its block, and which block is on the far side.

    The grid is rebuilt from the coordinates under the same anchoring rule that cut the ids -
    the minimum x and y of the rows given. :meth:`build` refuses an assignment it cannot
    reproduce, because silently regridding would put the dead zone in the wrong place.
    """

    bx: np.ndarray
    by: np.ndarray
    offset_x: np.ndarray
    offset_y: np.ndarray
    size_m: float
    group_of: dict[tuple[int, int], int]

    @classmethod
    def build(cls, x, y, groups, block_size_m: float) -> BlockGrid:
        x = np.asarray(x, dtype="float64")
        y = np.asarray(y, dtype="float64")
        groups = np.asarray(groups)
        size = float(block_size_m)
        bx = np.floor((x - x.min()) / size).astype(np.int64)
        by = np.floor((y - y.min()) / size).astype(np.int64)
        group_of: dict[tuple[int, int], int] = {}
        for cell, group in zip(zip(bx.tolist(), by.tolist()), groups.tolist()):
            seen = group_of.setdefault(cell, group)
            if seen != group:
                raise ValueError(
                    f"grid cell {cell} holds block ids {seen} and {group}: the recorded blocks were "
                    f"cut on a different origin than {block_size_m} m from ({x.min()}, {y.min()}), so "
                    "a dead zone computed here would fall in the wrong place. Re-run the sampling "
                    "stage to record blocks and rows together."
                )
        return cls(
            bx=bx,
            by=by,
            offset_x=x - (x.min() + bx * size),
            offset_y=y - (y.min() + by * size),
            size_m=size,
            group_of=group_of,
        )

    def training_rows(self, train_idx: np.ndarray, test_groups: set[int], buffer_m: float) -> np.ndarray:
        """``train_idx`` minus the rows inside the dead zone around the test blocks.

        A row goes when it lies closer than ``buffer_m`` to an edge **shared with a block in the
        test half**. An edge between two training blocks is not a dead zone: nothing crosses it
        that is not already on the same side of the split, and counting it would drop rows the
        phase never measured the cost of.
        """
        train_idx = np.asarray(train_idx)
        if buffer_m <= 0 or not test_groups:
            return train_idx
        bx, by = self.bx[train_idx], self.by[train_idx]
        dx, dy = self.offset_x[train_idx], self.offset_y[train_idx]
        sides = (
            (dx, bx - 1, by),
            (self.size_m - dx, bx + 1, by),
            (dy, bx, by - 1),
            (self.size_m - dy, bx, by + 1),
        )
        drop = np.zeros(len(train_idx), dtype=bool)
        for distance, nbx, nby in sides:
            neighbour = np.array([self.group_of.get((int(a), int(b)), -1) for a, b in zip(nbx, nby)])
            drop |= (distance < buffer_m) & np.isin(neighbour, list(test_groups))
        return train_idx[~drop]


def fold_labels(groups: np.ndarray, y: Sequence[int], n_splits: int = 5, fold_seed: int | None = None) -> np.ndarray:
    """Test-fold id per row, from the same split :func:`spatial_cross_validate` uses (:func:`folds.split_indices`).

    Written once by the sampling stage and read back by everything else, so the split a run
    reports is the split it trained on rather than a second computation that happens to agree.

    A fold the cross-validation would skip - one whose training or test half holds a single
    class - has its rows marked ``-1`` instead of numbered. An artefact that numbers such a
    fold claims a fold that is never scored, and the caller cannot tell the difference
    afterwards.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(int(n_splits), n_groups))
    folds = np.full(len(y), -1, dtype=np.int64)
    for number, (train_idx, test_idx) in enumerate(split_indices(groups, y, n_splits, fold_seed)):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            log.warning("fold %d holds a single class and is never scored; its rows are marked -1", number)
            continue
        folds[test_idx] = number
    return folds


# --------------------------------------------------------------------------- helpers


def _take(X, idx):
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else np.asarray(X)[idx]


def _needs_coords(model) -> bool:
    return bool(getattr(model, "requires_coords", False))


def _fit(model, X, y, coords=None):
    if _needs_coords(model):
        model.fit(X, y, coords=coords)
    else:
        model.fit(X, y)
    return model


def positive_proba(model, X, coords=None) -> np.ndarray | None:
    """Probability of class 1, whichever interface the estimator offers."""
    if hasattr(model, "positive_proba"):
        return np.asarray(model.positive_proba(X, coords) if _needs_coords(model) else model.positive_proba(X))
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X, coords) if _needs_coords(model) else model.predict_proba(X)
        proba = np.asarray(proba)
        classes = list(getattr(model, "classes_", [0, 1]))
        index = classes.index(1) if 1 in classes else proba.shape[1] - 1
        return proba[:, index]
    return None


def _score(model, X, y, coords=None, threshold: float = 0.5) -> dict[str, float]:
    return _score_with_probability(model, X, y, coords, threshold)[0]


def _score_with_probability(
    model, X, y, coords=None, threshold: float = 0.5
) -> tuple[dict[str, float], np.ndarray | None]:
    """The metrics, and the probability vector they were thresholded from - the same vector."""
    prob = positive_proba(model, X, coords)
    if prob is None:  # pragma: no cover - every estimator in the registry has predict_proba
        pred = model.predict(X)
        return clf_metrics(y, pred), None
    return clf_metrics(y, (prob >= threshold).astype(int), prob), prob


# --------------------------------------------------------------------------- cross-validation


@dataclass(frozen=True)
class FoldFit:
    """One scored fold: what it held out, the model fitted without it, and how that model scored it."""

    #: The fold's position in :func:`folds.split_indices` - the number :func:`fold_labels` records.
    fold: int
    test_idx: np.ndarray
    model: object
    #: The probability of class 1 per test row: the vector the fold's metrics were thresholded from.
    probability: np.ndarray | None
    metrics: dict[str, object]
    #: Training rows the dead zone removed, or ``None`` when no zone was configured.
    train_rows_dropped: int | None
    importance: dict[str, float] | None


@dataclass(frozen=True)
class PermutationSettings:
    metric: str
    n_repeats: int
    seed: int


@dataclass(frozen=True)
class CrossValidation:
    """Every fold of one cross-validation: the scored ones with their models, and the skipped ones.

    Kept apart from the summary :func:`summarise_folds` makes of it, because the summary is what
    ``metrics.json`` holds and the fitted models and probabilities are what out-of-fold evaluation
    needs - written elsewhere, never into that artefact.
    """

    n_splits: int
    n_groups: int
    largest_group_rows: int
    threshold: float
    block_buffer_m: float
    importance: PermutationSettings | None
    fits: list[FoldFit]
    #: ``(fold, test_idx)`` of each fold that was never scored: single-class, before or after the zone.
    skipped: list[tuple[int, np.ndarray]]


def spatial_cross_validate(
    model_factory: Callable[[], object],
    X,
    y,
    groups: np.ndarray,
    n_splits: int = 5,
    threshold: float = 0.5,
    coords: np.ndarray | None = None,
    importance: bool = False,
    importance_repeats: int = 5,
    importance_metric: str = "roc_auc",
    seed: int = 0,
    grid: BlockGrid | None = None,
    block_buffer_m: float = 0.0,
    fold_seed: int | None = None,
) -> dict[str, object]:
    """Run group-aware CV and return aggregate + per-fold metrics.

    ``grid`` and ``block_buffer_m`` put a dead zone between the halves: a training row closer
    than ``block_buffer_m`` to an edge it shares with a test block is dropped **from training
    only**. The test half never changes, so PoD and FAR stay measured over the same points as a
    run without one, and what moves is attributable to the zone rather than to a new
    denominator. Blocks are adjacent squares otherwise, and two rows a metre apart across an
    edge land on opposite sides of the split.

    ``model_factory`` must return a fresh, unfitted estimator on every call. The number of
    folds is capped at the number of distinct spatial blocks. Folds whose training half is
    single-class are skipped rather than crashing, which happens when one block holds all the
    positives.

    With ``importance=True`` each fold's model is also permutation-scored **on that fold's
    held-out half**, and the drops are averaged across folds. That is the only honest place to
    measure it: the models are already fitted, so it costs no extra fits, and permuting a
    column on the rows a model was trained on measures memorisation rather than reliance. The
    result carries how it was produced - scorer, repeats, seed, and which rows - because an
    importance number means nothing without them.

    The composition of :func:`fit_folds` and :func:`summarise_folds`; a caller that also needs
    the fitted fold models calls the two itself.
    """
    return summarise_folds(
        fit_folds(
            model_factory,
            X,
            y,
            groups,
            n_splits=n_splits,
            threshold=threshold,
            coords=coords,
            importance=importance,
            importance_repeats=importance_repeats,
            importance_metric=importance_metric,
            seed=seed,
            grid=grid,
            block_buffer_m=block_buffer_m,
            fold_seed=fold_seed,
        )
    )


def fit_folds(
    model_factory: Callable[[], object],
    X,
    y,
    groups: np.ndarray,
    n_splits: int = 5,
    threshold: float = 0.5,
    coords: np.ndarray | None = None,
    importance: bool = False,
    importance_repeats: int = 5,
    importance_metric: str = "roc_auc",
    seed: int = 0,
    grid: BlockGrid | None = None,
    block_buffer_m: float = 0.0,
    fold_seed: int | None = None,
) -> CrossValidation:
    """Fit and score every fold of the split :func:`spatial_cross_validate` describes, keeping the models.

    The arguments are :func:`spatial_cross_validate`'s. Folds are numbered by their position in
    :func:`folds.split_indices`, as :func:`fold_labels` numbers them, skipped folds included. ``fold_seed`` ``None``
    is the unshuffled ``GroupKFold`` of every run before the setting existed.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    coords = None if coords is None else np.asarray(coords, dtype="float64")
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(int(n_splits), n_groups))
    settings = PermutationSettings(importance_metric, importance_repeats, seed) if importance else None

    fits: list[FoldFit] = []
    skipped: list[tuple[int, np.ndarray]] = []
    for number, (train_idx, test_idx) in enumerate(split_indices(groups, y, n_splits, fold_seed)):
        kept = _training_rows(train_idx, test_idx, y, groups, grid, block_buffer_m)
        if kept is None:
            skipped.append((number, test_idx))
            continue
        dropped = len(train_idx) - len(kept) if grid is not None and block_buffer_m > 0 else None
        fits.append(_fit_fold(model_factory, X, y, coords, (number, kept, test_idx, dropped), threshold, settings))

    return CrossValidation(
        n_splits=n_splits,
        n_groups=int(n_groups),
        largest_group_rows=int(np.unique(groups, return_counts=True)[1].max()),
        threshold=float(threshold),
        block_buffer_m=float(block_buffer_m),
        importance=settings,
        fits=fits,
        skipped=skipped,
    )


def _training_rows(train_idx, test_idx, y, groups, grid: BlockGrid | None, block_buffer_m: float) -> np.ndarray | None:
    """The fold's training rows after the dead zone, or ``None`` when the fold cannot be scored."""
    if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
        return None
    if grid is None or block_buffer_m <= 0:
        return train_idx
    kept = grid.training_rows(train_idx, set(np.unique(groups[test_idx]).tolist()), block_buffer_m)
    if len(np.unique(y[kept])) < 2:
        log.warning("the %g m block buffer left fold's training half single-class; fold skipped", block_buffer_m)
        return None
    return kept


def _fit_fold(model_factory, X, y, coords, split, threshold, settings) -> FoldFit:
    """Fit one fold on ``split`` = ``(fold number, training rows, test rows, rows the zone dropped)``."""
    number, train_idx, test_idx, dropped = split
    model = model_factory()  # a fresh, unfitted estimator per fold
    test_coords = None if coords is None else coords[test_idx]
    _fit(model, _take(X, train_idx), y[train_idx], None if coords is None else coords[train_idx])
    metrics, probability = _score_with_probability(model, _take(X, test_idx), y[test_idx], test_coords, threshold)
    drops = None
    if settings is not None and isinstance(X, pd.DataFrame):
        drops = permutation_importance(
            model,
            _take(X, test_idx),
            y[test_idx],
            test_coords,
            n_repeats=settings.n_repeats,
            seed=settings.seed,
            metric=settings.metric,
        )
    return FoldFit(number, test_idx, model, probability, metrics, dropped, drops or None)


def summarise_folds(run: CrossValidation) -> dict[str, object]:
    """What ``metrics.json`` records of a cross-validation - the dict :func:`spatial_cross_validate` returns."""
    fold_metrics = [fit.metrics for fit in run.fits]
    totals = _pool_counts(fold_metrics)
    result: dict[str, object] = {
        "n_splits": run.n_splits,
        "n_groups": run.n_groups,
        # The group the split could least divide: it sits whole in one fold's test half.
        "largest_group_rows": run.largest_group_rows,
        "folds": fold_metrics,
        "mean": _aggregate(fold_metrics, np.mean),
        "std": _aggregate(fold_metrics, np.std),
        # How many folds each mean is a mean *of*. A metric is undefined in a fold that holds
        # no positives, and that fold contributes nothing rather than a zero - so without this
        # a mean over three folds is indistinguishable from a mean over five.
        "n_folds": _fold_counts(fold_metrics),
        "confusion_matrix_total": totals,
        # What separated the halves, beside the blocks themselves. Recorded on every run, zero
        # width included, so a reader of one artefact never has to find the config to know.
        "block_buffer": {
            "width_m": run.block_buffer_m,
            "disposition": "dropped from training only",
            "train_rows_dropped": [fit.train_rows_dropped for fit in run.fits if fit.train_rows_dropped is not None],
        },
        # Recomputed from the pooled counts, never averaged from the folds. A mean of ratios
        # is not the ratio of the sums: a fold holding three positives and a fold holding
        # three hundred would count equally toward a mean PoD, which is not what "PoD over
        # this dataset" means to anyone reading it.
        "pooled": metrics_from_counts(totals),
    }
    if run.importance is not None:
        result["importance"] = _permutation_block(
            [fit.importance for fit in run.fits if fit.importance],
            metric=run.importance.metric,
            n_repeats=run.importance.n_repeats,
            seed=run.importance.seed,
            threshold=run.threshold,
        )
    return result


#: Scorers whose value does not depend on where the operating threshold is put.
THRESHOLD_FREE_SCORERS = frozenset({"roc_auc", "average_precision"})


def _permutation_block(
    fold_importances: list[dict[str, float]],
    *,
    metric: str,
    n_repeats: int,
    seed: int,
    threshold: float,
) -> dict[str, object]:
    """Averaged permutation importances, with everything needed to reproduce them.

    ``threshold`` is recorded as ``None`` for a threshold-free scorer such as ROC-AUC, which
    is scored over the whole probability range and cannot be affected by where the operating
    point sits. Saying so is the point: an importance ranking that does not state its scorer
    invites the reader to assume it was measured at the threshold they have in mind.
    """
    threshold_free = metric in THRESHOLD_FREE_SCORERS
    keys = sorted(set().union(*(f.keys() for f in fold_importances))) if fold_importances else []

    def _values(key: str) -> list[float]:
        return [f[key] for f in fold_importances if key in f and not np.isnan(f[key])]

    averaged = {key: float(np.mean(_values(key))) for key in keys if _values(key)}
    return {
        "ranking": as_ranking(averaged),
        "scorer": metric,
        "threshold_free": threshold_free,
        "threshold": None if threshold_free else float(threshold),
        "n_repeats": n_repeats,
        "seed": seed,
        "computed_on": "the held-out half of each spatial cross-validation fold, averaged over folds",
        "n_folds": len(fold_importances),
        "units": f"mean drop in {metric} when the column is shuffled",
    }


def _pool_counts(folds: list[dict[str, object]]) -> dict[str, int]:
    """Sum the per-fold confusion matrices. Folds are disjoint, so the sum is the whole."""
    totals = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for fold in folds:
        counts = fold.get("confusion_matrix")
        if isinstance(counts, dict):
            for key in totals:
                totals[key] += int(counts.get(key, 0))
    return totals


def _averageable(value) -> bool:
    """A real scalar, and not a bool wearing an int's clothes."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _aggregate(folds: list[dict[str, float]], fn) -> dict[str, float]:
    """Mean or standard deviation per metric, over the folds that defined it.

    Only real scalars are averaged. The confusion matrix is a mapping and is pooled instead
    (:func:`_pool_counts`); the Wilson interval is a pair and does not average meaningfully;
    a metric that was undefined in a fold contributes nothing rather than a zero. How many
    folds stood behind each mean is reported separately by :func:`_fold_counts`, because a
    mean over a subset that does not say so is a number nobody can check.
    """
    if not folds:
        return {}
    keys = set().union(*(f.keys() for f in folds))
    out: dict[str, float] = {}
    for key in sorted(keys):
        values = [f[key] for f in folds if _averageable(f.get(key))]
        if values:
            out[key] = float(fn(values))
    return out


def _fold_counts(folds: list[dict[str, float]]) -> dict[str, int]:
    """Number of folds contributing to each averaged metric; keys match :func:`_aggregate`."""
    if not folds:
        return {}
    keys = set().union(*(f.keys() for f in folds))
    counts = {key: sum(1 for f in folds if _averageable(f.get(key))) for key in sorted(keys)}
    return {key: n for key, n in counts.items() if n}


# --------------------------------------------------------------------------- sampling-strategy matrix


def dataset_masks(features: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row masks for each negative-sampling dataset the paper compares.

    Every dataset carries *all* the positives - they are the same confirmed hazardous areas
    in each case - and differs only in which negatives it admits. Returned names are
    ``random``, one per hard buffer (``hard_50``, ...), ``hard_mixed`` (every buffer),
    ``zero_land`` (negatives on released land) and ``hybrid`` (every negative drawn).
    """
    if SOURCE_COL not in features.columns:
        raise KeyError(f"features frame has no {SOURCE_COL!r} column; re-run the sampling stage")
    source = features[SOURCE_COL].to_numpy()
    kind = features[KIND_COL].to_numpy() if KIND_COL in features.columns else None
    is_pos = features[LABEL_COL].to_numpy() == 1
    if kind is None:  # older feature tables only recorded the source
        kind = np.where(is_pos, POSITIVE, np.where(source == RANDOM, RANDOM, HARD))

    masks: dict[str, np.ndarray] = {}
    hard_sources = sorted({s for s, k in zip(source, kind) if k == HARD})
    if (source == RANDOM).any():
        masks[RANDOM] = is_pos | (source == RANDOM)
    for name in hard_sources:
        masks[name] = is_pos | (source == name)
    if len(hard_sources) > 1:
        masks["hard_mixed"] = is_pos | (kind == HARD)
    if (source == ZERO_LAND).any():
        masks[ZERO_LAND] = is_pos | (source == ZERO_LAND)
    if hard_sources and (source == RANDOM).any():
        masks["hybrid"] = np.ones(len(features), dtype=bool)
    return masks


def strategy_matrix(
    model_factory: Callable[[], object],
    features: pd.DataFrame,
    feature_columns: Sequence[str],
    groups: np.ndarray,
    test_fraction: float = 0.25,
    seed: int = 0,
    threshold: float = 0.5,
) -> dict[str, dict[str, dict[str, float]]]:
    """Train on each sampling dataset and test on every one (paper Fig. 7 and 8).

    A single spatially-blocked train/test partition is drawn first and *then* intersected with
    each dataset. Doing it the other way round would put the same positive point in the
    training half of one dataset and the test half of another, and every number in the matrix
    would be optimistic.
    """
    y_all = features[LABEL_COL].to_numpy()
    coords_all = features[["x", "y"]].to_numpy(dtype="float64")
    X_all = features[list(feature_columns)]
    train_mask, test_mask = blocked_holdout(groups, test_fraction=test_fraction, seed=seed)
    masks = dataset_masks(features)

    results: dict[str, dict[str, dict[str, float]]] = {}
    for train_name, train_dataset in masks.items():
        rows = np.flatnonzero(train_dataset & train_mask)
        if len(np.unique(y_all[rows])) < 2:
            log.warning("training dataset %r has a single class after the split; skipped", train_name)
            continue
        model = _fit(model_factory(), _take(X_all, rows), y_all[rows], coords_all[rows])
        per_test: dict[str, dict[str, float]] = {}
        for test_name, test_dataset in masks.items():
            test_rows = np.flatnonzero(test_dataset & test_mask)
            if len(np.unique(y_all[test_rows])) < 2:
                continue
            per_test[test_name] = _score(
                model, _take(X_all, test_rows), y_all[test_rows], coords_all[test_rows], threshold
            )
            per_test[test_name]["n_test"] = len(test_rows)
        results[train_name] = {"n_train": len(rows), "tested_on": per_test}
    return results


def blocked_holdout(groups: np.ndarray, test_fraction: float = 0.25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split whole spatial blocks into a train and a test mask."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    if len(unique) == 0:
        empty = np.zeros(len(groups), dtype=bool)
        return ~empty, empty
    shuffled = rng.permutation(unique)
    n_test = max(1, round(len(unique) * test_fraction))
    # np.isin rather than a comprehension: it stays boolean (and vectorised) for empty input.
    test_mask = np.isin(groups, shuffled[:n_test])
    return ~test_mask, test_mask


# --------------------------------------------------------------------------- study areas


def points_in_bounds(x: Sequence[float], y: Sequence[float], bounds: Sequence[float]) -> np.ndarray:
    """Boolean mask of points inside ``[minx, miny, maxx, maxy]``."""
    minx, miny, maxx, maxy = (float(b) for b in bounds)
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    return (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)


def study_area_evaluation(
    model_factory: Callable[[], object],
    features: pd.DataFrame,
    feature_columns: Sequence[str],
    bounds: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, object]:
    """Train on everything outside a study area, test on everything inside it.

    This is the paper's uncharted-area experiment: the model never sees a single point from
    the region it is scored on, which is the only setup that answers "would this help in a
    province we have no records for?".
    """
    inside = points_in_bounds(features["x"], features["y"], bounds)
    y = features[LABEL_COL].to_numpy()
    coords = features[["x", "y"]].to_numpy(dtype="float64")
    X = features[list(feature_columns)]

    train_rows = np.flatnonzero(~inside)
    test_rows = np.flatnonzero(inside)
    summary: dict[str, object] = {
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_test_positive": int((y[test_rows] == 1).sum()) if len(test_rows) else 0,
    }
    if len(test_rows) == 0 or len(np.unique(y[test_rows])) < 2 or len(np.unique(y[train_rows])) < 2:
        summary["skipped"] = "study area has too few points or only one class"
        return summary

    model = _fit(model_factory(), _take(X, train_rows), y[train_rows], coords[train_rows])
    summary["metrics"] = _score(model, _take(X, test_rows), y[test_rows], coords[test_rows], threshold)
    return summary


# --------------------------------------------------------------------------- diagnostics


def variance_inflation_factors(frame: pd.DataFrame, columns: Sequence[str] | None = None) -> dict[str, float]:
    """VIF per numeric column (paper Table 2): ``1 / (1 - R^2)`` of that column on the rest.

    A VIF above 5-10 flags multicollinearity, which is what makes Logistic Regression
    coefficients unstable on the expanded feature set while the tree models are unaffected.
    Columns are standardised first so the least-squares fit stays well conditioned, and a
    constant column returns ``inf`` rather than dividing by zero.
    """
    columns = (
        list(columns) if columns is not None else [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    )
    data = frame[columns].apply(pd.to_numeric, errors="coerce")
    data = data.dropna()
    out: dict[str, float] = {}
    if len(data) <= len(columns) + 1:
        log.warning("not enough complete rows (%d) to compute VIF for %d columns", len(data), len(columns))
        return {c: float("nan") for c in columns}

    values = data.to_numpy(dtype="float64")
    std = values.std(axis=0)
    for j, name in enumerate(columns):
        if std[j] == 0:
            out[name] = float("inf")
            continue
        others = [i for i in range(len(columns)) if i != j and std[i] > 0]
        if not others:
            out[name] = 1.0
            continue
        A = np.column_stack([np.ones(len(values)), values[:, others]])
        target = values[:, j]
        coef, *_ = np.linalg.lstsq(A, target, rcond=None)
        residual = target - A @ coef
        ss_res = float(residual @ residual)
        ss_tot = float(((target - target.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        out[name] = float("inf") if r2 >= 1.0 else float(1.0 / (1.0 - r2))
    return out


def permutation_importance(
    model,
    X: pd.DataFrame,
    y,
    coords: np.ndarray | None = None,
    columns: Sequence[str] | None = None,
    n_repeats: int = 5,
    seed: int = 0,
    metric: str = "roc_auc",
) -> dict[str, float]:
    """Drop in ``metric`` when a column is shuffled - a model-agnostic importance.

    Shuffling the *raw* column rather than an encoded one keeps a one-hot-expanded categorical
    such as the controlling authority as a single, interpretable feature.

    Pass **held-out** rows. Scoring the data a model was fitted on measures memorisation rather
    than reliance, and for the graph models it does not even do that: a training point stays in
    the model's spatial context, so its unpermuted copy sits at distance zero from its own
    permuted row and feeds the original value straight back in.
    """
    y = np.asarray(y)
    columns = list(columns) if columns is not None else list(X.columns)
    rng = np.random.default_rng(seed)
    baseline = _score(model, X, y, coords).get(metric)
    if baseline is None:
        return {}
    out: dict[str, float] = {}
    for column in columns:
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            score = _score(model, shuffled, y, coords).get(metric)
            if score is not None:
                drops.append(baseline - score)
        out[column] = float(np.mean(drops)) if drops else float("nan")
    return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True))


def impurity_importance(model) -> dict[str, float] | None:
    """Built-in importances of a tree model, keyed by encoded feature name (Tables 3 and 4)."""
    estimator = getattr(model, "estimator", model)
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        return None
    names = model.encoded_feature_names() if hasattr(model, "encoded_feature_names") else None
    if names is None or len(names) != len(importances):
        names = [f"f{i}" for i in range(len(importances))]
    pairs = sorted(zip(names, (float(v) for v in importances)), key=lambda kv: kv[1], reverse=True)
    return dict(pairs)


def risk_levels(prob: Sequence[float], thresholds: Sequence[float] = (0.1, 0.2, 0.4, 0.6)) -> np.ndarray:
    """Bin probabilities into the five risk bands used on the maps (section 6.5).

    Returns integer codes ``0..4`` indexing :data:`RISK_LEVELS`. NaN probabilities - grid cells
    where a feature could not be computed - map to ``-1`` so they can be masked out rather than
    silently shown as the lowest risk.
    """
    prob = np.asarray(prob, dtype="float64")
    codes = np.digitize(prob, np.asarray(thresholds, dtype="float64"), right=False).astype(int)
    return np.where(np.isnan(prob), -1, codes)


def flagged_band_min(threshold: float, thresholds: Sequence[float]) -> str | None:
    """The name of the lowest risk band a flagged cell can be in.

    Recorded in every metrics artefact rather than left to be reconstructed. The operating
    threshold is required to sit on a band cutoff (``EvaluationCfg``), so "p >= threshold" and
    "band >= this one" describe the same cells - but that is a fact about the run, and a
    reader should not have to rediscover it by comparing two numbers.
    """
    code = int(np.digitize([float(threshold)], np.asarray(thresholds, dtype="float64"), right=False)[0])
    return RISK_LEVELS[code] if 0 <= code < len(RISK_LEVELS) else None


def risk_level_names(codes: Sequence[int]) -> np.ndarray:
    """Map the codes from :func:`risk_levels` to their display names."""
    codes = np.asarray(codes, dtype=int)
    names = np.array(RISK_LEVELS, dtype=object)
    return np.where((codes >= 0) & (codes < len(names)), names[np.clip(codes, 0, len(names) - 1)], None)


def risk_distribution(codes: Sequence[int]) -> dict[str, float]:
    """Share of points in each risk band (paper Fig. 18)."""
    codes = np.asarray(codes, dtype=int)
    valid = codes[codes >= 0]
    if len(valid) == 0:
        return {name: 0.0 for name in RISK_LEVELS}
    counts = np.bincount(valid, minlength=len(RISK_LEVELS))
    return {name: float(counts[i] / len(valid)) for i, name in enumerate(RISK_LEVELS)}

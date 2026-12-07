# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Three evaluation protocols side by side on the sample rows, at the current defaults (owner, 2026-12-04).

How much does the protocol alone move the figures? Per model, on the training rows only (no cell is scored):

- **P1** a random 75/25 split of the rows, groups ignored, one per ``--p1-seeds`` seed (the split and the model seed);
- **P2** the pipeline's spatial block cross-validation, groups whole, one per ``--seeds`` seed: read from the repeat
  set's ``seed_<s>/oof_predictions.parquet`` when it holds the model's rows with ``label``, ``kind`` and
  ``probability``, else refitted exactly as a seeded repeat fits (``repeats._fit_folds``); the figures pooled over
  the held-out rows of each seed;
- **P3** the held-out region folds of a tuning set (its ``shared/outer_split.parquet``): per fold, the defaults
  fitted on the other folds' rows with the block buffer around the held-out groups, as the nested search's outer
  score, one fit per ``--seeds`` seed; per fold the mean over seeds, and the mean and sd over folds.

Figures: ROC AUC, PR AUC (average precision), accuracy and macro-F1 at 0.5 and at 0.4 (a probability at or above the
threshold is flagged), and the ROC AUC of all positives against each kind of negative (``kind``: ``hard``,
``random``, ``zero_land``). P1 and P2 print the mean and sd over seeds. The counts of each negative kind come first;
without random negatives the report says what a set like the paper's would need, and builds nothing.

Counts, shares and figures only: no path, place, coordinate or sample value is printed.

    python scripts/protocols.py --config RUN.yaml --tuning-set TUNING_SET [--repeat-set REPEAT_SET]
                                [--models random_forest,lightgbm] [--p1-seeds 42,1,...,9] [--seeds 42,1,2]
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

from landrelease import oof, repeats
from landrelease import outer_regions as OR
from landrelease import tuning_prepare as TP
from landrelease.config import Config, load_config
from landrelease.models import build_model
from landrelease.pipeline import Pipeline
from landrelease.safe_text import configure_logging, warnings_once
from landrelease.sampling import KIND_COL, LABEL_COL, RANDOM

THRESHOLDS = (0.5, 0.4)
#: (key, printed name) of each figure, in the printed order.
FIGURES = (
    ("roc_auc", "ROC AUC"),
    ("pr_auc", "PR AUC"),
    ("accuracy_0.5", "accuracy at 0.5"),
    ("f1_macro_0.5", "macro-F1 at 0.5"),
    ("accuracy_0.4", "accuracy at 0.4"),
    ("f1_macro_0.4", "macro-F1 at 0.4"),
)
#: The columns P2 reads from a stored ``oof_predictions.parquet``.
OOF_NEEDED = ("model", LABEL_COL, KIND_COL, "probability")
OOF_FILE = "oof_predictions.parquet"
TEST_SHARE = 0.25
P1_SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9)
SEEDS = (42, 1, 2)
MODELS = ("random_forest", "lightgbm")


@dataclasses.dataclass(frozen=True)
class RowInputs:
    """The run's config and its training rows, as ``Pipeline.run_training`` builds them."""

    cfg: Config
    rows: repeats.Rows


def read_rows(config: Path) -> RowInputs:
    cfg = load_config(config)
    return RowInputs(cfg, repeats.training_rows(Pipeline(cfg)))


# --------------------------------------------------------------------------- figures


def _auc(y: np.ndarray, prob: np.ndarray) -> tuple[float | None, float | None]:
    if len(np.unique(y)) < 2:
        return None, None
    return float(roc_auc_score(y, prob)), float(average_precision_score(y, prob))


def metrics(y: np.ndarray, prob: np.ndarray, kind: np.ndarray) -> dict[str, float | None]:
    """The figures of :data:`FIGURES`; ``roc_auc_vs_<kind>`` and the count ``n_<kind>`` per kind of negative, and
    ``n_positive``; an AUC is ``None`` for one class."""
    y, prob, kind = np.asarray(y, dtype=np.int64), np.asarray(prob, dtype="float64"), np.asarray(kind).astype(str)
    out: dict[str, float | None] = dict(zip(("roc_auc", "pr_auc"), _auc(y, prob), strict=True))
    for t in THRESHOLDS:
        pred = (prob >= t).astype(np.int64)
        out[f"accuracy_{t}"] = float(accuracy_score(y, pred))
        out[f"f1_macro_{t}"] = float(f1_score(y, pred, average="macro", zero_division=0))
    out["n_positive"] = int((y == 1).sum())
    for k in sorted(set(kind[y == 0].tolist())):
        keep = (y == 1) | ((y == 0) & (kind == k))
        out[f"roc_auc_vs_{k}"] = _auc(y[keep], prob[keep])[0]
        out[f"n_{k}"] = int(((y == 0) & (kind == k)).sum())
    return out


def mean_sd(values: Sequence[float | None]) -> tuple[float | None, float | None, int]:
    """Mean and sd of the values that are not ``None``, and their count; the sd needs two."""
    kept = [float(v) for v in values if v is not None]
    if not kept:
        return None, None, 0
    return statistics.mean(kept), (statistics.stdev(kept) if len(kept) > 1 else None), len(kept)


def _f(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


# --------------------------------------------------------------------------- the protocols


def random_split(n: int, seed: int, test_share: float = TEST_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """Rows ``0 .. n-1`` dealt at random under ``SeedSequence([seed])``: ``round(test_share * n)`` to the test."""
    order = np.random.default_rng(np.random.SeedSequence([int(seed)])).permutation(n)
    n_test = round(test_share * n)
    return np.sort(order[n_test:]), np.sort(order[:n_test])


def _fit_score(inputs: RowInputs, model: str, seed: int, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """The defaults of ``model`` (model seed ``seed``, one thread) fitted on ``train``; the test rows' probability."""
    cfg = repeats.repeat_config(inputs.cfg, repeats.SEEDED, seed, [model])
    fitted = repeats._one_thread(build_model(cfg, model, cfg.features.feature_set))
    X, y = inputs.rows.clean[inputs.rows.spec.columns], inputs.rows.clean[LABEL_COL].to_numpy()
    fitted.fit(X.iloc[train], y[train])
    return np.asarray(fitted.positive_proba(X.iloc[test]), dtype="float64")


def _rows_metrics(inputs: RowInputs, test: np.ndarray, prob: np.ndarray) -> dict[str, float | None]:
    clean = inputs.rows.clean
    return metrics(clean[LABEL_COL].to_numpy()[test], prob, clean[KIND_COL].astype(str).to_numpy()[test])


def p1(inputs: RowInputs, model: str, seeds: Sequence[int]) -> list[dict[str, float | None]]:
    out = []
    for seed in seeds:
        train, test = random_split(len(inputs.rows.clean), seed)
        out.append(_rows_metrics(inputs, test, _fit_score(inputs, model, seed, train, test)))
    return out


def stored_oof(repeat_set: Path | None, seed: int, model: str) -> tuple[pd.DataFrame | None, str]:
    """``model``'s rows of a repeat's ``oof_predictions.parquet`` if its columns fit, and why it is used or not."""
    if repeat_set is None:
        return None, "no repeat set given"
    path = repeat_set / repeats.repeat_dir_name(seed) / OOF_FILE
    if not path.is_file():
        return None, "no stored file"
    frame = pd.read_parquet(path)
    lacking = [c for c in OOF_NEEDED if c not in frame.columns]
    if lacking:
        return None, f"stored file lacks {', '.join(lacking)}"
    frame = frame[frame["model"].astype(str) == model]
    if frame.empty:
        return None, f"stored file has no rows of {model}"
    return frame.reset_index(drop=True), "stored"


def block_cv_frame(inputs: RowInputs, model: str, seed: int) -> pd.DataFrame:
    """The held-out rows of a seeded repeat's block cross-validation, refitted (``repeats._fit_folds``)."""
    cfg = repeats.repeat_config(inputs.cfg, repeats.SEEDED, seed, [model])
    run = repeats._fit_folds(cfg, inputs.rows, model)
    return oof.oof_frame(run, inputs.rows.clean, model, repeats.repeat_dir_name(seed))


def p2(inputs: RowInputs, model: str, seeds: Sequence[int], repeat_set: Path | None) -> tuple[list, list[str]]:
    out, sources = [], []
    for seed in seeds:
        frame, why = stored_oof(repeat_set, seed, model)
        if frame is None:
            frame = block_cv_frame(inputs, model, seed)
            why = f"refitted: {why}"
        sources.append(why)
        out.append(metrics(frame[LABEL_COL].to_numpy(), frame["probability"].to_numpy(), frame[KIND_COL].to_numpy()))
    return out, sources


def region_folds(inputs: RowInputs, tuning_set: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per outer fold of the tuning set's split: the training rows (buffered around the held-out groups) and the
    held-out rows, as the nested search's outer score splits them (``tuning._buffered``)."""
    split = OR.OuterSplit.read(tuning_set / TP.SHARED / TP.SPLIT)
    groups, grid = inputs.rows.groups, inputs.rows.grid
    row_fold = split.fold_of(groups)
    buffer_m = float(inputs.cfg.evaluation.block_buffer_m)
    out = {}
    for fold in range(split.n_folds):
        train = np.flatnonzero((row_fold != fold) & (row_fold != OR.NO_FOLD))
        test = np.flatnonzero(row_fold == fold)
        if grid is not None and buffer_m > 0:
            train = grid.training_rows(train, set(np.unique(groups[test]).tolist()), buffer_m)
        out[fold] = (train, test)
    return out


def p3(inputs: RowInputs, model: str, seeds: Sequence[int], folds: dict) -> dict[int, list]:
    out = {}
    for fold, (train, test) in folds.items():
        out[fold] = [_rows_metrics(inputs, test, _fit_score(inputs, model, s, train, test)) for s in seeds]
    return out


# --------------------------------------------------------------------------- the report


def kind_lines(kinds: np.ndarray, labels: np.ndarray) -> list[str]:
    """The rows, the positives and each kind of negative; without random negatives, what a paper-like set needs."""
    kinds, labels = np.asarray(kinds).astype(str), np.asarray(labels)
    negatives = pd.Series(kinds[labels == 0]).value_counts().sort_index()
    text = ", ".join(f"{k} {int(n)}" for k, n in negatives.items()) or "none"
    lines = [f"rows {len(kinds)}, positives {int((labels == 1).sum())}; negatives by kind: {text}"]
    if RANDOM not in negatives.index:
        lines.append(
            "no random negatives: a set like the paper's needs negatives drawn uniformly over the study area outside "
            "the exclusion buffer (sampling strategy 'random' or 'hybrid', sampling.sample_random_negatives), their "
            "features extracted, and the protocols run on it; not built"
        )
    return lines


def figure_lines(head: str, runs: list[dict[str, float | None]]) -> list[str]:
    """One line per figure and per kind of negative: mean, sd and count over ``runs``."""
    lines = []
    for key, name in FIGURES:
        mean, sd, n = mean_sd([r.get(key) for r in runs])
        lines.append(f"{head} | {name}: mean {_f(mean)}, sd {_f(sd)} (n {n})")
    for key in _kinds(runs):
        kind = key[len("roc_auc_vs_") :]
        mean, sd, n = mean_sd([r.get(key) for r in runs])
        count = mean_sd([r.get(f"n_{kind}") for r in runs])[0]
        lines.append(
            f"{head} | ROC AUC of all positives against {kind}: mean {_f(mean)}, sd {_f(sd)} (n {n}); "
            f"held-out negatives of that kind per run: mean {'none' if count is None else f'{count:.1f}'}"
        )
    return lines


def _kinds(runs: list[dict[str, float | None]]) -> list[str]:
    return sorted({k for r in runs for k in r if k.startswith("roc_auc_vs_")})


def p3_lines(model: str, per_fold: dict[int, list], folds: dict, inputs: RowInputs) -> list[str]:
    y = inputs.rows.clean[LABEL_COL].to_numpy()
    lines, fold_means = [], []
    for fold, runs in per_fold.items():
        test = folds[fold][1]
        kinds = _kinds(runs)
        keys = [k for k, _ in FIGURES] + kinds + [f"n_{k[len('roc_auc_vs_') :]}" for k in kinds]
        means = {key: mean_sd([r.get(key) for r in runs])[0] for key in keys}
        fold_means.append(means)
        text = ", ".join(f"{name} {_f(means[key])}" for key, name in FIGURES)
        lines.append(
            f"P3 region fold {fold} | {model} | test rows {len(test)}, positives {int(y[test].sum())}, "
            f"mean over {len(runs)} seed(s): {text}"
        )
    head = f"P3 held-out region folds, {len(per_fold)} folds, fold means over seeds | {model}"
    return lines + figure_lines(head, fold_means)


def _seeds(text: str) -> tuple[int, ...]:
    return tuple(int(s) for s in text.split(",") if s.strip())


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--tuning-set", type=Path, required=True, help="a tuning set whose shared/ holds the outer split")
    p.add_argument("--repeat-set", type=Path, default=None, help="a seeded repeat set, for P2's stored rows")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--p1-seeds", type=_seeds, default=P1_SEEDS)
    p.add_argument("--seeds", type=_seeds, default=SEEDS)
    return p.parse_args(argv)


def _model_lines(args: argparse.Namespace, inputs: RowInputs, model: str, folds: dict) -> list[str]:
    start = time.perf_counter()
    lines = figure_lines(f"P1 | {model}", p1(inputs, model, args.p1_seeds))
    lines.append(f"P1 | {model} | seconds {time.perf_counter() - start:.1f}")
    start = time.perf_counter()
    runs, sources = p2(inputs, model, args.seeds, args.repeat_set)
    seeds = ", ".join(str(s) for s in args.seeds)
    lines.append(f"P2 spatial block CV, groups whole, seeds {seeds} ({'; '.join(sorted(set(sources)))}) | {model}")
    lines += figure_lines(f"P2 | {model}", runs)
    lines.append(f"P2 | {model} | seconds {time.perf_counter() - start:.1f}")
    start = time.perf_counter()
    lines += p3_lines(model, p3(inputs, model, args.seeds, folds), folds, inputs)
    lines.append(f"P3 | {model} | seconds {time.perf_counter() - start:.1f}")
    return lines


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    warnings_once()
    inputs = read_rows(args.config)
    clean = inputs.rows.clean
    folds = region_folds(inputs, args.tuning_set)
    lines = kind_lines(clean[KIND_COL].astype(str).to_numpy(), clean[LABEL_COL].to_numpy())
    lines.append(f"P1 random 75/25 split of the rows, groups ignored, {len(args.p1_seeds)} repeats")
    lines.append(f"P3 held-out region folds of the tuning set, {len(folds)} folds, model seeds {list(args.seeds)}")
    for model in [m for m in args.models.split(",") if m]:
        lines += _model_lines(args, inputs, model, folds)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The transfer gap per region: block CV against held-out regions on the same cells (owner, 2026-12-04).

For each stored outer cell sample of a tuning set (seed, outer fold) and each model, at the current defaults
(:mod:`landrelease.heldout_refit`):

- **a.** the capture at the four budgets and their mean, the cells scored by the seed's block-CV fold models (as the
  seeded repeat ``a7_seeds`` scored them); the cells left unscored (a skipped block fold) are counted;
- **b.** the same, the cells scored by the defaults fitted on the other outer folds: the nested search's held-out
  score of the defaults, checked against the study record when it is there;
- **c.** per fold: its usable cells, its share of all hazard ground, its ground as a share of its area, its groups
  (and those with ground) and sites, the random expectation (the budget itself) and the highest capture attainable at
  each budget (the fold's own cells ranked by their ground, every cell at weight 1);
- **d.** per budget, the share of the fold's sites with at least one flagged cell, for a and b, and the share a random
  ranking is expected to find (``heldout_refit.site_chance``).

a and b score the same cells, with the same weights, ground and budgets, so they differ only in the model. Seeds are
averaged per fold. The capture pooled over the folds' samples is printed too, the nearest figure to the report's
pooled capture over the whole area. A site is a scored hazard record with hazard ground; it counts in every fold
holding one of its cells.

``nearest_positive`` (owner, 2026-12-09) is taken as a model name: ``--models random_forest,nearest_positive`` scores
the baseline on the same cells, a by the block-CV folds' training records and b by the outer training records
(``heldout_refit.nearest_pair``); it has no study record, so b's check reads ``no record``.

Counts, shares and figures only: no path, place, coordinate, name or sample value is printed.

    python scripts/transfer_gap.py --config RUN.yaml --tuning-set TUNING_SET [--models random_forest,lightgbm]
                                   [--seeds 42,1,2] [--folds 0,1,2,3,4]
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from landrelease import cell_sample as CS
from landrelease import heldout_refit as HR
from landrelease import oof_metrics
from landrelease import outer_regions as OR
from landrelease import tuning_prepare as TP
from landrelease.config import load_config
from landrelease.safe_text import configure_logging, warnings_once

SEEDS = (42, 1, 2)
MODELS = ("random_forest", "lightgbm")
BUDGETS = oof_metrics.BUDGETS
#: The check of (b) against the study record: equal up to float rounding.
TOLERANCE = 1e-9


@dataclasses.dataclass(frozen=True)
class Facts:
    n_cells: int
    ground_share: float | None
    ground_density: float | None
    n_groups: int
    n_groups_with_ground: int
    n_sites: int
    highest: list[float | None]


def _f(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def _row(values: Sequence[float | None]) -> str:
    return ", ".join(_f(v) for v in values)


def fold_facts(
    cells: pd.DataFrame, fold_of_group: pd.Series, fold: int, cell_area_m2: float, sites: tuple[np.ndarray, np.ndarray]
) -> Facts:
    """Fold ``fold``'s facts from the set's ``cells.parquet`` (cell, group, fold, usable, ground)."""
    usable = cells["usable"].to_numpy() & (cells["fold"].to_numpy() != OR.NO_FOLD)
    mine = usable & (cells["fold"].to_numpy() == fold)
    ground = cells["ground"].to_numpy(dtype="float64")
    total, own, n = float(ground[usable].sum()), float(ground[mine].sum()), int(mine.sum())
    groups = set(fold_of_group.index[fold_of_group.to_numpy() == fold].tolist())
    with_ground = set(cells["group"].to_numpy()[mine & (ground > 0)].tolist()) & groups
    site_cell, site = sites
    in_fold = np.isin(site_cell, cells["cell"].to_numpy()[mine])
    whole = CS.CellSample(np.arange(n), np.zeros(n, dtype=np.int64), np.ones(n), ground[mine], float(n))
    return Facts(
        n,
        own / total if total > 0 else None,
        own / (n * cell_area_m2) if n else None,
        len(groups),
        len(with_ground),
        len(np.unique(site[in_fold])),
        HR.highest_capture(whole) if own > 0 else [None] * len(BUDGETS),
    )


def pooled(samples: Sequence[CS.CellSample], scores: Sequence[np.ndarray]) -> list[float | None]:
    """The capture of the samples taken as one area: their cells, weights and ground together."""
    joined = CS.CellSample(
        np.concatenate([s.cell for s in samples]),
        np.concatenate([s.group for s in samples]),
        np.concatenate([s.weight for s in samples]),
        np.concatenate([s.ground for s in samples]),
        float(sum(s.n_area for s in samples)),
    )
    return CS.capture(np.concatenate(scores), joined)


def _mean_over(rows: Sequence[Sequence[float | None]]) -> list[float | None]:
    out = []
    for column in zip(*rows, strict=True):
        kept = [v for v in column if v is not None]
        out.append(statistics.mean(kept) if kept else None)
    return out


def _site_shares(scored: HR.Scored, scores: np.ndarray, sites: HR.Sites) -> list[float | None]:
    shares = []
    for budget in BUDGETS:
        n, hit = HR.site_hits(scored.sample, CS.flagged(scores, scored.sample, budget), sites.cell, sites.site)
        shares.append(hit / n if n else None)
    return shares


def _check(runs: Sequence[HR.Scored]) -> str:
    stored = [(r, r.stored) for r in runs if r.stored is not None]
    if not stored:
        return "no record"
    same = sum(abs(CS.objective(CS.capture(r.outer, r.sample)) - s) <= TOLERANCE for r, s in stored)
    return f"{'yes' if same == len(stored) else 'no'} ({same} of {len(stored)} seeds)"


def model_lines(fold: int, model: str, runs: Sequence[HR.Scored], sites: HR.Sites) -> list[str]:
    """Lines a, b and d of one fold and model, seeds averaged."""
    head = f"fold {fold} | {model}"
    a = _mean_over([CS.capture(r.block, r.sample) for r in runs])
    b = _mean_over([CS.capture(r.outer, r.sample) for r in runs])
    unscored = ", ".join(str(HR.n_unscored(r.block)) for r in runs)
    seconds = ", ".join(f"{r.seconds:.0f}" for r in runs)
    site_a = _mean_over([_site_shares(r, r.block, sites) for r in runs])
    site_b = _mean_over([_site_shares(r, r.outer, sites) for r in runs])
    chance = _mean_over([HR.found_at_random(r.sample, sites.cell, sites.site) for r in runs])
    return [
        f"{head} | a block CV: capture {_row(a)}, mean {_f(CS.objective(a))}; unscored cells per seed {unscored}",
        (
            f"{head} | b held-out region: capture {_row(b)}, mean {_f(CS.objective(b))}; equals the study record: "
            f"{_check(runs)}"
        ),
        f"{head} | sites found (a site with a flagged cell), share per budget: a {_row(site_a)}; b {_row(site_b)}",
        f"{head} | sites found at random (expected share per budget): {_row(chance)}",
        f"{head} | seeds {len(runs)}, seconds per seed {seconds}",
    ]


def facts_line(fold: int, facts: Facts) -> str:
    return (
        f"fold {fold} | facts | cells {facts.n_cells}, share of all hazard ground {_f(facts.ground_share)}, "
        f"hazard ground as a share of the fold's area {_f(facts.ground_density)}, groups {facts.n_groups} "
        f"({facts.n_groups_with_ground} with ground), sites {facts.n_sites}; random expectation "
        f"{_row(BUDGETS)}; highest attainable {_row(facts.highest)}"
    )


def pooled_lines(model: str, by_fold: dict[int, list[HR.Scored]]) -> list[str]:
    lines = []
    for side in ("block", "outer"):
        per_seed = []
        for k in range(min(len(v) for v in by_fold.values())):
            runs = [v[k] for v in by_fold.values()]
            per_seed.append(pooled([r.sample for r in runs], [getattr(r, side) for r in runs]))
        mean = _mean_over(per_seed)
        label = "a block CV" if side == "block" else "b held-out regions"
        objective = _f(CS.objective(mean))
        lines.append(f"pooled over {len(by_fold)} folds | {model} | {label}: capture {_row(mean)}, mean {objective}")
    return lines


def _list(text: str) -> tuple[int, ...]:
    return tuple(int(s) for s in text.split(",") if s.strip())


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--tuning-set", type=Path, required=True)
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--seeds", type=_list, default=SEEDS)
    p.add_argument("--folds", type=_list, default=None, help="default: every fold of the set's outer split")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    warnings_once()
    cfg = load_config(args.config)
    split = OR.OuterSplit.read(args.tuning_set / TP.SHARED / TP.SPLIT)
    folds = args.folds if args.folds is not None else tuple(range(split.n_folds))
    models = [m for m in args.models.split(",") if m]
    pairs = [(s, o) for o in folds for s in args.seeds]
    lines = HR.available(args.tuning_set, pairs, models)
    lines.append("a and b score the same cells with the same weights, ground and budgets; they differ in the model")
    lines.append(f"budgets {_row(BUDGETS)} of each fold's area; seeds {list(args.seeds)} averaged per fold")
    stored = [(s, o) for s, o in pairs if TP.sample_path(args.tuning_set, TP.OUTER, s, o).is_file()]
    sites = HR.load_sites(cfg)
    cells = pd.read_parquet(args.tuning_set / TP.SHARED / TP.CELLS)
    area = float(cfg.predict.grid_resolution_m) ** 2
    for fold in folds:
        lines.append(facts_line(fold, fold_facts(cells, split.fold_of_group, fold, area, (sites.cell, sites.site))))
    fits: dict = {}
    for model in models:
        by_fold: dict[int, list[HR.Scored]] = {}
        for fold in folds:
            runs = [HR.score_pair(args.config, args.tuning_set, s, fold, model, fits) for s, o in stored if o == fold]
            if runs:
                by_fold[fold] = runs
                lines += model_lines(fold, model, runs, sites)
        if by_fold:
            lines += pooled_lines(model, by_fold)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

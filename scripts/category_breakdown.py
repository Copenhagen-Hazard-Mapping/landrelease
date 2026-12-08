# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Capture and sites found by record category, pooled over the outer folds (owner, 2026-12-04, item C).

For each categorical attribute of the scored hazard records that are sites (a text column with 2 to
``--max-categories`` values, fewer than the records; ``heldout_refit.categorical_attributes``), per category index
(the sorted labels, missing last):

- first, all sites together (``all sites``, share 1): the run's one per-site figure (owner, 2026-12-07);
- its sites, and its share of all hazard ground (the union of the category's records over the whole grid, against
  the ground of ``cells.parquet``; ground under records of two categories counts in both). Each record's ground per
  cell is computed once (``heldout_refit.record_cells``) and gathered per category (``ground_by_category``): a few
  seconds for thousands of records, where one union per category over the grid took minutes per category;
- per model, at the current defaults (:mod:`landrelease.heldout_refit`): the capture of the category's ground at the
  four budgets and their mean, the cells scored (a) by the seed's block-CV fold models and (b) by the defaults fitted
  on the other outer folds; the share of the category's sites with a flagged cell, for a and b; and the share a
  random ranking is expected to find (``heldout_refit.site_chance``).

The stored outer cell samples of one seed are pooled over the folds as one area (their cells are disjoint), so a
budget is a share of the pooled area, as in ``transfer_gap.py``'s pooled line; seeds are averaged. Category labels and
attribute names only with ``--show-labels``, for the owner's local use.

With ``--family-map`` (:mod:`landrelease.hazard_family`, a file the owner fills in), the hazard family of each record's
raw type value (``--family-column``) is one more attribute, its categories named by the family (names from the code).
A raw value the map leaves unmapped, anywhere in the hazard layer, stops the run before any work, with exit 1 and the
count of such values. Progress lines with the elapsed time go to stderr: each stage, attribute, model and seed.
Counts, shares and figures only: no path, place, coordinate, name or sample value is printed.

    python scripts/category_breakdown.py --config RUN.yaml --tuning-set TUNING_SET [--models random_forest,lightgbm]
                                         [--seeds 42,1,2] [--folds 0,1,2,3,4] [--max-categories 8] [--show-labels]
                                         [--family-map FAMILIES.csv] [--family-column source_type]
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

from landrelease import cell_sample as CS
from landrelease import hazard_family as HF
from landrelease import heldout_refit as HR
from landrelease import io, oof_metrics
from landrelease import outer_regions as OR
from landrelease import tuning_prepare as TP
from landrelease.config import load_config
from landrelease.safe_text import configure_logging, warnings_once

SEEDS = (42, 1, 2)
MODELS = ("random_forest", "lightgbm")
MAX_CATEGORIES = 8
BUDGETS = oof_metrics.BUDGETS


@dataclasses.dataclass(frozen=True)
class Row:
    """One category and model, seeds averaged, per budget: capture a and b, sites found a and b, and at random."""

    a: list[float | None]
    b: list[float | None]
    found_a: list[float | None]
    found_b: list[float | None]
    chance: list[float | None]


@dataclasses.dataclass(frozen=True)
class Category:
    """One category of one attribute: its head, sites, ground per cell and its sites' (cell, site) pairs; or all
    sites together (``ground`` ``None``: all hazard ground)."""

    head: str
    n_sites: int
    ground: pd.Series | None
    touch_cell: np.ndarray
    touch_site: np.ndarray


def _f(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def _row(values: Sequence[float | None]) -> str:
    return ", ".join(_f(v) for v in values)


def _mean_over(rows: Sequence[Sequence[float | None]]) -> list[float | None]:
    out = []
    for column in zip(*rows, strict=True):
        kept = [v for v in column if v is not None]
        out.append(statistics.mean(kept) if kept else None)
    return out


# --------------------------------------------------------------------------- one category


def with_ground(sample: CS.CellSample, ground: pd.Series | None) -> CS.CellSample:
    """``sample`` with the category's ground (m² per cell) in place of all hazard ground; ``None``: all of it."""
    if ground is None:
        return sample
    on = ground.reindex(sample.cell).fillna(0.0).to_numpy(dtype="float64")
    return CS.CellSample(sample.cell, sample.group, sample.weight, on, sample.n_area)


def _found(sample: CS.CellSample, scores: np.ndarray, cell: np.ndarray, site: np.ndarray) -> list[float | None]:
    out = []
    for budget in BUDGETS:
        n, hit = HR.site_hits(sample, CS.flagged(scores, sample, budget), cell, site)
        out.append(hit / n if n else None)
    return out


def category_row(
    by_seed: Sequence[Sequence[HR.Scored]], ground: pd.Series | None, touch_cell: np.ndarray, touch_site: np.ndarray
) -> Row:
    """The category's figures: per seed its folds pooled as one area, with the category's ground and sites
    (``ground`` ``None``: all hazard ground, for all sites together)."""
    a, b, found_a, found_b, chance = [], [], [], [], []
    for runs in by_seed:
        pooled, order = HR.pool([r.sample for r in runs])
        sample = with_ground(pooled, ground)
        block = np.concatenate([r.block for r in runs])[order]
        outer = np.concatenate([r.outer for r in runs])[order]
        a.append(CS.capture(block, sample))
        b.append(CS.capture(outer, sample))
        found_a.append(_found(sample, block, touch_cell, touch_site))
        found_b.append(_found(sample, outer, touch_cell, touch_site))
        chance.append(HR.found_at_random(sample, touch_cell, touch_site))
    return Row(*(_mean_over(x) for x in (a, b, found_a, found_b, chance)))


def row_lines(head: str, model: str, row: Row) -> list[str]:
    head = f"{head} | {model}"
    return [
        f"{head} | a block CV: capture {_row(row.a)}, mean {_f(CS.objective(row.a))}",
        f"{head} | b held-out regions: capture {_row(row.b)}, mean {_f(CS.objective(row.b))}",
        f"{head} | sites found, share per budget: a {_row(row.found_a)}; b {_row(row.found_b)}",
        f"{head} | sites found at random (expected share per budget): {_row(row.chance)}",
    ]


# --------------------------------------------------------------------------- the categories


class Progress:
    """Lines with the elapsed time on stderr, so a long run can be read while it runs."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def __call__(self, text: str) -> None:
        sys.stderr.write(f"[{time.perf_counter() - self._start:8.1f} s] {text}\n")
        sys.stderr.flush()


@dataclasses.dataclass(frozen=True)
class Attribute:
    """One attribute of the site records: its head, each record's category index, each index's text."""

    head: str
    codes: np.ndarray
    names: tuple[str, ...]


def site_records(sites: HR.Sites) -> tuple[pd.DataFrame, np.ndarray]:
    """The records that are sites, and each one's position in ``sites.record_ids``."""
    records = sites.records.assign(_id=sites.records["_record_id"].astype(str))
    records = records[records["_id"].isin(set(sites.record_ids[np.unique(sites.site)].tolist()))]
    records = records.reset_index(drop=True)
    return records, np.searchsorted(sites.record_ids, records["_id"].to_numpy(dtype=object))


def attributes(
    records: pd.DataFrame, max_categories: int, show_labels: bool, family: tuple[str, dict] | None
) -> list[Attribute]:
    """The categorical attributes with at most ``max_categories`` categories; then the family, when mapped."""
    out = []
    for i, name in enumerate(HR.categorical_attributes(records, max_categories), start=1):
        codes, labels = HR.category_codes(records[name])
        names = [f"{label} [{k}]" if show_labels else f"[{k}]" for k, label in enumerate(labels)]
        head = f"attribute {i} ({name})" if show_labels else f"attribute {i}"
        out.append(Attribute(head, codes, (*names, "[missing]")))
    if family is not None:
        codes = HF.family_codes(records[family[0]], family[1])[0]
        out.append(Attribute("family", codes, tuple(f"{f} [{k}]" for k, f in enumerate(HF.FAMILIES))))
    return out


def all_sites(sites: HR.Sites) -> Category:
    """All sites together, with all hazard ground: the run's one per-site figure (owner, 2026-12-07, item 4a)."""
    return Category("all sites", len(np.unique(sites.site)), None, sites.cell, sites.site)


def categories(
    sites: HR.Sites,
    records: pd.DataFrame,
    position: np.ndarray,
    squares: np.ndarray,
    attrs: Sequence[Attribute],
    progress: Progress,
) -> list[Category]:
    """Every category of every attribute, its ground from each record's cells, computed once."""
    progress("record cells: start")
    cells = HR.record_cells(squares, records)
    progress(f"record cells: end, {len(cells.cell)} (cell, record) pairs")
    out = []
    for attribute in attrs:
        progress(f"{attribute.head}: start")
        code_of_site = np.full(len(sites.record_ids), -1, dtype=np.int64)
        code_of_site[position] = attribute.codes
        ground = HR.ground_by_category(cells, attribute.codes)
        kept = [c for c in np.unique(attribute.codes).tolist() if c >= 0]
        for code in kept:
            on = code_of_site[sites.site] == code
            mine = ground[ground["category"] == code].set_index("cell")["area_m2"]
            head = f"{attribute.head} | category {attribute.names[code]}"
            out.append(Category(head, int((code_of_site == code).sum()), mine, sites.cell[on], sites.site[on]))
        progress(f"{attribute.head}: end, {len(kept)} categories")
    return out


def score_runs(
    args: argparse.Namespace, models: Sequence[str], folds: Sequence[int], progress: Progress
) -> dict[str, list]:
    """Per model, per seed with a stored sample, the scored samples of its folds; one block CV per seed."""
    out = {}
    for model in models:
        fits: dict = {}
        by_seed = []
        for seed in args.seeds:
            stored = [f for f in folds if TP.sample_path(args.tuning_set, TP.OUTER, seed, f).is_file()]
            progress(f"{model} seed {seed}: start, {len(stored)} folds")
            runs = [HR.score_pair(args.config, args.tuning_set, seed, f, model, fits) for f in stored]
            progress(f"{model} seed {seed}: end")
            if runs:
                by_seed.append(runs)
        out[model] = by_seed
    return out


# --------------------------------------------------------------------------- the family map


def read_family(args: argparse.Namespace) -> tuple[tuple[str, dict] | None, str | None]:
    """The family column and map, checked against every record of the hazard layer; or the reason to stop."""
    try:
        mapping = HF.read_map(args.family_map)
    except HF.FamilyMapError as error:
        return None, str(error)
    cfg = load_config(args.config)
    layer = io.read_vec(cfg.path("hazards"), assume_crs=cfg.declared_crs("hazards"))
    if args.family_column not in layer.columns:
        return None, "the hazard layer has no column of that name (--family-column)"
    _, values, n = HF.family_codes(layer[args.family_column], mapping)
    if values:
        return None, f"{values} type value(s) not in the family map ({n} records); fill them in and run again"
    return (args.family_column, mapping), None


# --------------------------------------------------------------------------- main


def _list(text: str) -> tuple[int, ...]:
    return tuple(int(s) for s in text.split(",") if s.strip())


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--tuning-set", type=Path, required=True)
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--seeds", type=_list, default=SEEDS)
    p.add_argument("--folds", type=_list, default=None, help="default: every fold of the set's outer split")
    p.add_argument("--max-categories", type=int, default=MAX_CATEGORIES)
    p.add_argument("--show-labels", action="store_true", help="category labels and attribute names; local use only")
    p.add_argument("--family-map", type=Path, default=None, help="raw type value -> family (hazard_family)")
    p.add_argument("--family-column", default="source_type")
    return p.parse_args(argv)


def _share(category: Category, total: float) -> float | None:
    if category.ground is None:
        return 1.0 if total > 0 else None
    return float(category.ground.sum()) / total if total > 0 else None


def category_lines(found: Sequence[Category], scored: dict[str, list], total: float) -> list[str]:
    lines = []
    for category in found:
        share = _share(category, total)
        lines.append(f"{category.head} | sites {category.n_sites}, share of hazard ground {_f(share)}")
        for model, by_seed in scored.items():
            if by_seed:
                row = category_row(by_seed, category.ground, category.touch_cell, category.touch_site)
                lines += row_lines(category.head, model, row)
    return lines


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    warnings_once()
    progress = Progress()
    family, error = read_family(args) if args.family_map is not None else (None, None)
    if error:
        sys.stderr.write(error + "\n")
        return 1
    cfg = load_config(args.config)
    split = OR.OuterSplit.read(args.tuning_set / TP.SHARED / TP.SPLIT)
    folds = args.folds if args.folds is not None else tuple(range(split.n_folds))
    models = [m for m in args.models.split(",") if m]
    lines = HR.available(args.tuning_set, [(s, o) for o in folds for s in args.seeds], models)
    lines.append(f"budgets {_row(BUDGETS)} of the pooled area: each seed's stored folds {list(folds)} as one area")
    progress("sites and squares: start")
    sites, squares = HR.site_layers(cfg)
    progress(f"sites and squares: end, {len(np.unique(sites.site))} sites")
    records, position = site_records(sites)
    attrs = attributes(records, args.max_categories, args.show_labels, family)
    found = categories(sites, records, position, squares, attrs, progress)
    del squares
    total = float(pd.read_parquet(args.tuning_set / TP.SHARED / TP.CELLS)["ground"].sum())
    lines += category_lines([all_sites(sites), *found], score_runs(args, models, folds, progress), total)
    if not found:
        lines.append(f"no categorical attribute with at most {args.max_categories} categories")
    print("\n".join(lines))
    progress("report: end")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Error analysis of one outer fold and the largest group (owner, 2026-12-04).

From the held-out scores of the defaults (score b of :mod:`landrelease.heldout_refit`: the defaults fitted on the other
outer folds, scored on the fold's stored cell sample), per model and seed, seeds averaged:

- the share of the largest group's hazard ground in each tenth of the fold's score ranking (tenths of the fold's
  area, 0 the highest scores; ``cell_sample.tenths``), and the same for the fold's other hazard ground;
- the fold's capture without the largest group (its cells and its ground left out, the area shrunk to match), beside
  the capture with it;
- the per-site view of ``transfer_gap.py`` for the fold: per budget, the share of its sites with a flagged cell;

and, once:

- per feature, where the largest group's hazard cells sit among all other hazard cells of the area (a hazard cell
  holds hazard ground; the cells of every stored outer sample of the first seed): the group's median as a percentile
  of the others (the midpoint of below and equal), the ``--top`` numeric features farthest from 50, and per feature
  the share of missing values in the group and in the others; feature names only;
- the records in the largest group (the sampled records the cross-validation groups list) and its sites (those with
  hazard ground); per categorical attribute of the scored records (a text column with 2 to 30 values, fewer than the
  records), its shares in the group's sites and in the other sites, as category indices. Category labels and attribute
  names only with ``--show-labels``, for the owner's local use.

The fold defaults to the one holding the largest group by hazard ground (``prepared.json``). Counts, shares and
feature names only: no path, place, coordinate or value of a sample or record is printed.

    python scripts/fold_errors.py --config RUN.yaml --tuning-set TUNING_SET [--fold F] [--models ...]
                                  [--seeds 42,1,2] [--top 10] [--show-labels]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from landrelease import cell_sample as CS
from landrelease import heldout_refit as HR
from landrelease import oof, oof_metrics, repeats
from landrelease import outer_regions as OR
from landrelease import tuning_prepare as TP
from landrelease.config import load_config
from landrelease.pipeline import Pipeline
from landrelease.safe_text import configure_logging

SEEDS = (42, 1, 2)
MODELS = ("random_forest", "lightgbm")
TOP = 10
MAX_CATEGORIES = 30
MISSING = "missing"


@dataclasses.dataclass(frozen=True)
class FeatureRow:
    name: str
    percentile: float | None
    missing_group: float
    missing_others: float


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


# --------------------------------------------------------------------------- the ranking


def tenth_shares(tenth: np.ndarray, ground: np.ndarray) -> list[float | None]:
    """Per tenth 0 .. 9, its share of the scored cells' ``ground``; ``None`` without ground."""
    tenth, ground = np.asarray(tenth), np.asarray(ground, dtype="float64")
    scored = tenth >= 0
    total = float(ground[scored].sum())
    if total <= 0:
        return [None] * 10
    return [float(ground[tenth == d].sum()) / total for d in range(10)]


def ranking_lines(fold: int, model: str, runs: Sequence[HR.Scored], group: int, set_dir: Path, sites) -> list[str]:
    head = f"outer fold {fold} | {model}"
    mine, rest, with_, without, found = [], [], [], [], []
    for r in runs:
        own = HR.group_ground(set_dir, r.sample, group)
        tenth = CS.tenths(r.outer, r.sample)
        mine.append(tenth_shares(tenth, own))
        rest.append(tenth_shares(tenth, r.sample.ground - own))
        keep = r.sample.group != group
        with_.append(CS.capture(r.outer, r.sample))
        without.append(CS.capture(r.outer[keep], HR.without_group(r.sample, group, own)))
        found.append(_found(r, sites))
    return [
        f"{head} | largest group's hazard ground by tenth of the ranking (0 = highest scores): "
        + _row(_mean_over(mine)),
        f"{head} | other hazard ground of the fold by tenth: {_row(_mean_over(rest))}",
        (
            f"{head} | capture with the largest group {_row(_mean_over(with_))}; capture without the largest group "
            f"{_row(_mean_over(without))}"
        ),
        f"{head} | sites found (a site with a flagged cell), share per budget: {_row(_mean_over(found))}",
        f"{head} | seeds {len(runs)}",
    ]


def _found(run: HR.Scored, sites: HR.Sites) -> list[float | None]:
    out = []
    for budget in oof_metrics.BUDGETS:
        n, hit = HR.site_hits(run.sample, CS.flagged(run.outer, run.sample, budget), sites.cell, sites.site)
        out.append(hit / n if n else None)
    return out


# --------------------------------------------------------------------------- the features


def percentile_of(group: np.ndarray, others: np.ndarray) -> float | None:
    """The group's median as a percentile of ``others``: 100 x (below + half of equal) / n; NaN left out."""
    group = np.asarray(group, dtype="float64")
    others = np.asarray(others, dtype="float64")
    group, others = group[~np.isnan(group)], others[~np.isnan(others)]
    if not len(group) or not len(others):
        return None
    median = float(np.median(group))
    return 100.0 * (float((others < median).sum()) + 0.5 * float((others == median).sum())) / len(others)


def feature_rows(group: pd.DataFrame, others: pd.DataFrame) -> list[FeatureRow]:
    """Per feature its row; numeric features farthest from the 50th percentile first, the others after."""
    rows = []
    for name in group.columns:
        numeric = pd.api.types.is_numeric_dtype(group[name]) and pd.api.types.is_numeric_dtype(others[name])
        percentile = percentile_of(group[name].to_numpy(), others[name].to_numpy()) if numeric else None
        missing = float(group[name].isna().mean()), float(others[name].isna().mean())
        rows.append(FeatureRow(name, percentile, *missing))
    return sorted(rows, key=lambda r: (r.percentile is None, -abs((r.percentile or 50.0) - 50.0)))


def hazard_cells(set_dir: Path, seed: int, folds: Sequence[int], group: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The features of the hazard cells holding ``group``'s ground, and of all other hazard cells."""
    mine, rest = [], []
    for fold in folds:
        path = TP.sample_path(set_dir, TP.OUTER, seed, fold)
        if not path.is_file():
            continue
        sample, features = TP.read_sample(set_dir, TP.OUTER, seed, fold)
        own = HR.group_ground(set_dir, sample, group)
        ground = sample.ground > 0
        mine.append(features[ground & (own > 0)])
        rest.append(features[ground & (own <= 0)])
    return pd.concat(mine, ignore_index=True), pd.concat(rest, ignore_index=True)


def feature_lines(group: pd.DataFrame, others: pd.DataFrame, top: int) -> list[str]:
    rows = feature_rows(group, others)
    numeric = [r for r in rows if r.percentile is not None][:top]
    text = "; ".join(f"{r.name} {r.percentile:.1f}" for r in numeric) or "none"
    missing = "; ".join(f"{r.name} {r.missing_group:.4f} against {r.missing_others:.4f}" for r in rows)
    return [
        f"hazard cells: largest group {len(group)}, others {len(others)}",
        f"features differing most (the group's median as a percentile of the other hazard cells): {text}",
        f"missing share per feature, group against others: {missing}",
    ]


# --------------------------------------------------------------------------- the records


def categorical_attributes(records: gpd.GeoDataFrame) -> list[str]:
    """Text columns with 2 to :data:`MAX_CATEGORIES` values and fewer values than records; no ``_`` column."""
    out = []
    for name in records.columns:
        if name == records.geometry.name or str(name).startswith("_"):
            continue
        column = records[name]
        if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            continue
        n = column.nunique(dropna=True)
        if 1 < n <= MAX_CATEGORIES and n < len(records):
            out.append(name)
    return out


def category_text(values: pd.Series, in_group: np.ndarray, show_labels: bool) -> str:
    """The shares of each category (sorted index; missing last) in the group and in the others."""
    text = values.astype("object").where(values.notna(), None)
    labels = sorted({str(v) for v in text if v is not None})
    keys = [*labels, MISSING]
    as_key = np.array([MISSING if v is None else str(v) for v in text], dtype=object)

    def shares(mask: np.ndarray) -> str:
        n = int(mask.sum())
        parts = []
        for i, key in enumerate(keys):
            index = MISSING if key == MISSING and i == len(keys) - 1 else str(i)
            share = float((as_key[mask] == key).sum()) / n if n else 0.0
            name = f"{key} [{index}]" if show_labels and index != MISSING else f"[{index}]"
            parts.append(f"{name} {share:.4f}")
        return ", ".join(parts)

    in_group = np.asarray(in_group, dtype=bool)
    return f"group {shares(in_group)}; others {shares(~in_group)}"


def record_lines(cfg, rows: repeats.Rows, sites: HR.Sites, group: int, show_labels: bool) -> list[str]:
    assignment = oof.group_assignment(rows.clean, rows.anchor, cfg.evaluation.block_size_m, rows.groups)
    groups_of = {str(k): int(v) for k, v in (assignment["records"] or {}).items()}
    in_group = {r for r, g in groups_of.items() if g == group}
    ids = sites.record_ids
    with_ground = set(ids[np.unique(sites.site)].tolist())
    lines = [
        (
            f"records in the largest group {len(in_group)}, of them sites (with hazard ground) "
            f"{len(in_group & with_ground)}; sites in all {len(with_ground)}"
        )
    ]
    records = sites.records.assign(_id=sites.records["_record_id"].astype(str))
    records = records[records["_id"].isin(with_ground)].reset_index(drop=True)
    mask = records["_id"].isin(in_group).to_numpy()
    names = categorical_attributes(records)
    if not names:
        return [*lines, "no categorical attribute among the records"]
    for i, name in enumerate(names, start=1):
        label = f"attribute {i} ({name})" if show_labels else f"attribute {i}"
        lines.append(f"{label}: {category_text(records[name], mask, show_labels)}")
    return lines


# --------------------------------------------------------------------------- main


def _list(text: str) -> tuple[int, ...]:
    return tuple(int(s) for s in text.split(",") if s.strip())


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--tuning-set", type=Path, required=True)
    p.add_argument("--fold", type=int, default=None, help="default: the fold holding the largest group by ground")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--seeds", type=_list, default=SEEDS)
    p.add_argument("--top", type=int, default=TOP)
    p.add_argument("--show-labels", action="store_true", help="category labels and attribute names; local use only")
    return p.parse_args(argv)


def _group_line(set_dir: Path, group: int, split: OR.OuterSplit) -> str:
    ground = pd.read_parquet(set_dir / TP.SHARED / TP.GROUND)
    share = float(ground.loc[ground["group"] == group, "area_m2"].sum()) / float(ground["area_m2"].sum())
    fold = int(split.fold_of(np.array([group]))[0])
    return f"largest group (by hazard ground): share of all hazard ground {share:.4f}, in outer fold {fold}"


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    cfg = load_config(args.config)
    split = OR.OuterSplit.read(args.tuning_set / TP.SHARED / TP.SPLIT)
    prepared = json.loads((args.tuning_set / TP.SHARED / TP.PREPARED).read_text())
    fold = args.fold if args.fold is not None else int(prepared["largest_group_fold"]["by_ground"])
    group = HR.largest_group(args.tuning_set)
    models = [m for m in args.models.split(",") if m]
    lines = HR.available(args.tuning_set, [(s, fold) for s in args.seeds], models)
    lines.append(_group_line(args.tuning_set, group, split))
    sites = HR.load_sites(cfg)
    stored = [s for s in args.seeds if TP.sample_path(args.tuning_set, TP.OUTER, s, fold).is_file()]
    for model in models:
        runs = [HR.score_held_out(args.config, args.tuning_set, s, fold, model) for s in stored]
        if runs:
            lines += ranking_lines(fold, model, runs, group, args.tuning_set, sites)
    mine, rest = hazard_cells(args.tuning_set, args.seeds[0], range(split.n_folds), group)
    lines += feature_lines(mine, rest, args.top)
    rows = repeats.training_rows(Pipeline(cfg))
    lines += record_lines(cfg, rows, sites, group, args.show_labels)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

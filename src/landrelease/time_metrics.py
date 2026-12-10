# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The measures of the test by time (owner, 2026-12-09), on a scene the command (:mod:`landrelease.time_split`)
builds from a run. Pure: no config, no file.

**Ranked ground.** Every usable cell of the region but those covered (an intersection of positive area,
``areal.is_hit``) by a training record, known at the cut, or by an excluded record (undated, or of unknown state).
The **test ground** is the union of the test records over the ranked cells, overlaps counted once; each cell's test
ground is shared among the test records touching it in proportion to their own overlap there, as the site bootstrap
shares it (``site_bootstrap._ground_share``), so the records' ground adds up to the cells'.

**Scores**, per seed: the forest at the run's settings fitted on the training samples (and ``forest_static``, the
forest without the columns measured after the cut, when the scene names them); ``nearest_positive``, minus the
distance from the cell's centre to the nearest training record; ``combined``, the mean of the forest's rank and the
distance's rank over the ranked cells (in the table, not in the pairs); ``zoned`` (owner, 2026-12-10), the cells
within the first zone edge of a training record first, by the distance, then the rest by the forest
(:func:`zoned`); ``population_rank``; and ``chance``, a random ranking's expected figures. Ties
of every score are broken per seed by the population baseline's seeded permutation (``baselines.population_score``).

**Measures**: the capture of the test ground at 1, 2, 5 and 10 % of the ranked cells (``oof_metrics.budget_count``)
and their mean; the share of the test **sites** with ground left that have a flagged cell. A site is a set of test
records joined by overlap: the source records one site as cleared ground and as activity, so it can appear twice.
Per seed, then the mean and sd over the seeds (``repeat_summary.stats``) and the paired differences with the rule
columns of ``repeat_summary.paired``. The sd over the seeds is model noise only: there is one split. For the
uncertainty of the comparison, a bootstrap over the sites with ground at one seed (``site_bootstrap._counts``): the
sites are drawn with replacement, every score scored on the same draws, so the differences stay paired.

**Breakdowns**, each with its records, their ground and the capture of the forest, ``nearest_positive``,
``combined`` and ``zoned`` (mean over the seeds): by the distance of the record to the nearest training record, by
its year, by its devices.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

from landrelease import areal, oof_metrics, site_bootstrap
from landrelease import nearest_positive as NP
from landrelease.baselines import population_score
from landrelease.repeat_summary import paired, stats
from landrelease.sampling import LABEL_COL

FOREST, STATIC, NEAREST, COMBINED, ZONED = "random_forest", "forest_static", NP.NAME, "combined", "zoned"
POPULATION, CHANCE = "population_rank", "chance"
SCORES = (FOREST, STATIC, NEAREST, COMBINED, ZONED, POPULATION, CHANCE)
#: The paired differences: the forest minus each baseline, zoned minus both of its parts, the static forest beside.
#: ``combined`` stays in the table, not in the pairs (owner, 2026-12-10: it falls to nothing beyond 5 km).
PAIRS = (
    (FOREST, NEAREST),
    (FOREST, POPULATION),
    (FOREST, CHANCE),
    (ZONED, NEAREST),
    (ZONED, FOREST),
    (STATIC, NEAREST),
)
PERCENTS = (1, 2, 5, 10)
KEYS = (*(f"capture_{p}" for p in PERCENTS), "capture_mean", *(f"sites_{p}" for p in PERCENTS))
BROKEN_DOWN = (FOREST, NEAREST, COMBINED, ZONED)
#: The zones' edges (m) by default: a cell's distance to the nearest training record under 1 km, 1 to 5 km, beyond.
EDGES_M = (1000.0, 5000.0)
DISTANCE_BINS = ((0.0, 1000.0, "under 1 km"), (1000.0, 5000.0, "1 to 5 km"), (5000.0, math.inf, "over 5 km"))
LAST_EARLY_YEAR = 2019
#: The bootstrap's stream beside ``site_bootstrap.SEED``, apart from the repeat bootstrap's streams.
STREAM = 3
CHUNK = 200_000
M2_PER_KM2 = 1e6


@dataclasses.dataclass(frozen=True)
class Scene:
    """What the test by time reads: every cell (centre, features, usable), the records by part, the samples."""

    x: np.ndarray
    y: np.ndarray
    step_m: float
    features: pd.DataFrame
    usable: np.ndarray
    population: np.ndarray | None
    train: np.ndarray
    test: np.ndarray
    excluded: np.ndarray
    test_years: np.ndarray
    test_devices: np.ndarray
    samples: pd.DataFrame
    columns: list[str]
    static_columns: list[str] | None


@dataclasses.dataclass(frozen=True)
class Ground:
    """The ranked cells (positions in the scene), their test ground, and each (cell, test record) share of it."""

    ranked: np.ndarray
    cell_ground: np.ndarray
    touch_cell: np.ndarray
    touch_record: np.ndarray
    touch_ground: np.ndarray
    site: np.ndarray

    @property
    def n(self) -> int:
        return len(self.ranked)

    @property
    def records_with_ground(self) -> int:
        return len(np.unique(self.touch_record[self.touch_ground > 0]))


def squares(scene: Scene) -> np.ndarray:
    half = scene.step_m / 2.0
    return shapely.box(scene.x - half, scene.y - half, scene.x + half, scene.y + half)


def _frame(geoms: np.ndarray) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=list(shapely.make_valid(np.asarray(geoms, dtype=object))))


def _covered(cells: np.ndarray, geoms: np.ndarray) -> np.ndarray:
    out = np.zeros(len(cells), dtype=bool)
    out[areal.hazard_incidence(cells, _frame(geoms))[0]] = True
    return out


def sites_of(geoms: np.ndarray) -> np.ndarray:
    """Each record's site: the records joined by overlaps of positive area, numbered from 0."""
    geoms = shapely.make_valid(np.asarray(geoms, dtype=object))
    if len(geoms) == 0:
        return np.zeros(0, dtype=np.int64)
    a, b = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    keep = (a != b) & (shapely.area(shapely.intersection(geoms[a], geoms[b])) > 0)
    graph = coo_matrix((np.ones(int(keep.sum())), (a[keep], b[keep])), shape=(len(geoms), len(geoms)))
    return connected_components(graph, directed=False)[1].astype(np.int64)


def ground_of(scene: Scene) -> Ground:
    """The ranked cells and the test ground on them."""
    cells = squares(scene)
    known = _covered(cells, scene.train) | _covered(cells, scene.excluded)
    ranked = np.flatnonzero(np.asarray(scene.usable, dtype=bool) & ~known)
    test = _frame(scene.test)
    cell_ground = areal.hazard_overlap(cells[ranked], test)
    touch_cell, touch_record, area = areal.hazard_incidence(cells[ranked], test)
    share = site_bootstrap._ground_share(area, touch_cell, cell_ground, len(ranked))
    return Ground(ranked, cell_ground, touch_cell, touch_record, share, sites_of(scene.test))


# --------------------------------------------------------------------------- the scores


def _proba(model: Any, cells: pd.DataFrame) -> np.ndarray:
    parts = [model.positive_proba(cells.iloc[i : i + CHUNK]) for i in range(0, max(len(cells), 1), CHUNK)]
    return np.concatenate(parts)


def zoned(forest: np.ndarray, distance: np.ndarray, near_m: float) -> np.ndarray:
    """The cells nearer than ``near_m`` to a training record first, nearest first; the others after, by the forest.

    Near cells score in (1, 2], falling with the distance; the others the forest's rank scaled into (0, 1), so its
    ties stay ties and the seeded permutation breaks them as it breaks every score's.
    """
    distance = np.asarray(distance, dtype="float64")
    near = distance < near_m
    rest = rankdata(np.asarray(forest, dtype="float64")) / (len(distance) + 1.0)
    return np.where(near, 2.0 - np.where(near, distance, 0.0) / near_m, rest)


def scores(
    scene: Scene,
    ground: Ground,
    seeds: Sequence[int],
    factory: Callable[[int, list[str]], Any],
    near_m: float = EDGES_M[0],
) -> dict:
    """Per seed, each score's value over the ranked cells (higher ranks first); ``chance`` has none."""
    cells = scene.features.iloc[ground.ranked]
    X, y = scene.samples, scene.samples[LABEL_COL].to_numpy(dtype=np.int64)
    nearest = -NP.distances(scene.x[ground.ranked], scene.y[ground.ranked], scene.train)
    out: dict[int, dict[str, np.ndarray]] = {}
    for seed in seeds:
        values = {NEAREST: nearest, FOREST: _proba(factory(seed, scene.columns).fit(X[scene.columns], y), cells)}
        if scene.static_columns:
            values[STATIC] = _proba(factory(seed, scene.static_columns).fit(X[scene.static_columns], y), cells)
        if scene.population is not None:
            values[POPULATION] = np.asarray(scene.population, dtype="float64")[ground.ranked]
        values[COMBINED] = (rankdata(values[FOREST]) + rankdata(nearest)) / 2.0
        values[ZONED] = zoned(values[FOREST], -nearest, near_m)
        out[int(seed)] = values
    return out


def flags(value: np.ndarray, seed: int) -> np.ndarray:
    """Per budget (rows) and ranked cell, whether the budget flags it; ties broken per seed."""
    ordered = population_score(value, np.ones(len(value), dtype=bool), seed)
    order = oof_metrics.rank_order(ordered)
    out = np.zeros((len(PERCENTS), len(value)), dtype=bool)
    for row, budget in enumerate(oof_metrics.BUDGETS):
        out[row, order[: oof_metrics.budget_count(budget, len(value))]] = True
    return out


# --------------------------------------------------------------------------- the measures


def _share(top: float, bottom: float) -> float | None:
    return top / bottom if bottom > 0 else None


def measures(flagged: np.ndarray, ground: Ground) -> dict[str, float | None]:
    """Capture and sites touched per budget, and the mean capture, for one score's flags."""
    out: dict[str, float | None] = {}
    total = float(ground.cell_ground.sum())
    with_ground = ground.touch_ground > 0
    sites = ground.site[ground.touch_record[with_ground]]
    n_sites = len(np.unique(sites))
    for row, p in enumerate(PERCENTS):
        out[f"capture_{p}"] = _share(float(ground.cell_ground[flagged[row]].sum()), total)
        hit = flagged[row][ground.touch_cell[with_ground]]
        out[f"sites_{p}"] = _share(len(np.unique(sites[hit])), n_sites)
    captures = [out[f"capture_{p}"] for p in PERCENTS]
    out["capture_mean"] = None if None in captures else float(np.mean(captures))
    return out


def chance(ground: Ground) -> dict[str, float | None]:
    """A random ranking's expected figures: capture the budget's share, a site found by any of its cells."""
    n = ground.n
    with_ground = ground.touch_ground > 0
    site_cells = np.column_stack([ground.site[ground.touch_record[with_ground]], ground.touch_cell[with_ground]])
    pairs = np.unique(site_cells, axis=0)
    cells_per_site = np.bincount(pairs[:, 0]) if len(pairs) else np.zeros(0)
    cells_per_site = cells_per_site[cells_per_site > 0]
    out: dict[str, float | None] = {}
    for p, budget in zip(PERCENTS, oof_metrics.BUDGETS, strict=True):
        share = oof_metrics.budget_count(budget, n) / n if n else 0.0
        out[f"capture_{p}"] = share if ground.cell_ground.sum() > 0 else None
        out[f"sites_{p}"] = float(np.mean(1 - (1 - share) ** cells_per_site)) if len(cells_per_site) else None
    captures = [out[f"capture_{p}"] for p in PERCENTS]
    out["capture_mean"] = None if None in captures else float(np.mean(captures))
    return out


def per_seed(values: dict[int, dict[str, np.ndarray]], ground: Ground) -> dict[int, dict[str, dict[str, Any]]]:
    random = chance(ground)
    return {
        seed: {k: measures(flags(v, seed), ground) for k, v in scored.items()} | {CHANCE: random}
        for seed, scored in values.items()
    }


def summary(by_seed: dict[int, dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    names = [s for s in SCORES if s in next(iter(by_seed.values()))]
    return {name: {key: stats([m[name][key] for m in by_seed.values()]) for key in KEYS} for name in names}


def pairs(by_seed: dict[int, dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Per pair both seeds hold, per measure, the paired differences over the seeds and the rule columns."""
    present = next(iter(by_seed.values()))
    out = {}
    for a, b in PAIRS:
        if a not in present or b not in present:
            continue
        rows = {}
        for key in KEYS:
            d = [m[a][key] - m[b][key] for m in by_seed.values() if m[a][key] is not None and m[b][key] is not None]
            rows[key] = paired(d)
        out[f"{a} - {b}"] = rows
    return out


# --------------------------------------------------------------------------- the bootstrap over sites


def _site_sums(flagged: np.ndarray, ground: Ground, n_sites: int) -> np.ndarray:
    """Per budget (rows) and site, the test ground under flagged cells."""
    site = ground.site[ground.touch_record]
    return np.vstack(
        [np.bincount(site, weights=ground.touch_ground * row[ground.touch_cell], minlength=n_sites) for row in flagged]
    )


def bootstrap(values: dict[str, np.ndarray], ground: Ground, seed: int, draws: int) -> dict[str, Any]:
    """Capture per budget and its mean, and each pair's difference, over ``draws`` resamples of the sites with ground.

    Sites without ground left on the ranked cells hold nothing to capture and are not drawn. ``chance``'s capture
    is the budget's share whatever is drawn.
    """
    n_sites = int(ground.site.max()) + 1 if len(ground.site) else 0
    site_ground = np.bincount(ground.site[ground.touch_record], weights=ground.touch_ground, minlength=n_sites)
    units = np.flatnonzero(site_ground > 0)
    counts = site_bootstrap._counts(len(units), draws, STREAM)
    total = counts @ site_ground[units]
    curves: dict[str, np.ndarray] = {}
    for name, value in values.items():
        covered = _site_sums(flags(value, seed), ground, n_sites)[:, units]
        empty = np.full((len(PERCENTS), len(total)), np.nan)
        curves[name] = np.divide(covered @ counts.T, total, out=empty, where=total > 0)
    shares = [oof_metrics.budget_count(b, ground.n) / ground.n if ground.n else np.nan for b in oof_metrics.BUDGETS]
    curves[CHANCE] = np.repeat(np.asarray(shares)[:, None], len(total), axis=1)
    out = {"seed": seed, "draws": draws, "n_sites": len(units), "unit": "site", "scores": {}, "pairs": {}}
    for name, curve in curves.items():
        out["scores"][name] = _curve_summary(curve)
    for a, b in PAIRS:
        if a in curves and b in curves:
            out["pairs"][f"{a} - {b}"] = _curve_summary(curves[a] - curves[b])
    return out


def _curve_summary(curve: np.ndarray) -> dict[str, Any]:
    rows = {f"capture_{p}": site_bootstrap._summary(curve[i]) for i, p in enumerate(PERCENTS)}
    return rows | {"capture_mean": site_bootstrap._summary(curve.mean(axis=0))}


# --------------------------------------------------------------------------- the breakdowns


def record_distances(scene: Scene) -> np.ndarray:
    """Per test record, the distance (m) between its polygon and the nearest training record's; inf without one."""
    out = np.full(len(scene.test), np.inf)
    if len(scene.train) == 0 or len(scene.test) == 0:
        return out
    test = shapely.make_valid(np.asarray(scene.test, dtype=object))
    (idx, _), d = shapely.STRtree(shapely.make_valid(np.asarray(scene.train, dtype=object))).query_nearest(
        test, return_distance=True, all_matches=False
    )
    out[idx] = d
    return out


def _groups(scene: Scene) -> dict[str, list[tuple[str, np.ndarray]]]:
    distance = record_distances(scene)
    years = np.asarray(scene.test_years, dtype="float64")
    devices = np.asarray(scene.test_devices, dtype="float64")
    return {
        "distance": [(label, (distance >= lo) & (distance < hi)) for lo, hi, label in DISTANCE_BINS],
        "year": [
            (f"up to {LAST_EARLY_YEAR}", years <= LAST_EARLY_YEAR),
            (f"from {LAST_EARLY_YEAR + 1}", years > LAST_EARLY_YEAR),
        ],
        "devices": [("zero", devices == 0), ("one or more", devices >= 1), ("not given", np.isnan(devices))],
    }


def breakdowns(
    scene: Scene, ground: Ground, values: dict[int, dict[str, np.ndarray]]
) -> dict[str, list[dict[str, Any]]]:
    """Per breakdown and group: its test records, their ground and the capture of :data:`BROKEN_DOWN`, seeds
    averaged."""
    flagged = {seed: {k: flags(v[k], seed) for k in BROKEN_DOWN} for seed, v in values.items()}
    out = {}
    for name, groups in _groups(scene).items():
        rows = []
        for label, members in groups:
            weight = ground.touch_ground * members[ground.touch_record]
            total = float(weight.sum())
            row: dict[str, Any] = {"label": label, "n_records": int(members.sum()), "ground_km2": total / M2_PER_KM2}
            for score in BROKEN_DOWN:
                captures = [_group_captures(f[score], ground, weight, total) for f in flagged.values()]
                row[score] = _mean_captures(captures)
            rows.append(row)
        out[name] = rows
    return out


def _group_captures(flagged: np.ndarray, ground: Ground, weight: np.ndarray, total: float) -> list[float | None]:
    """Per budget, the share of a group's ground (``weight`` per touch) under flagged cells."""
    return [_share(float((weight * row[ground.touch_cell]).sum()), total) for row in flagged]


def _mean_captures(per_seed: list[list[float | None]]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for i, p in enumerate(PERCENTS):
        defined = [c[i] for c in per_seed if c[i] is not None]
        out[f"capture_{p}"] = float(np.mean(defined)) if defined else None
    captures = [out[f"capture_{p}"] for p in PERCENTS]
    out["capture_mean"] = None if None in captures else float(np.mean(captures))
    return out


# --------------------------------------------------------------------------- the whole


def run(
    scene: Scene, seeds: Sequence[int], factory: Callable[[int, list[str]], Any], bootstrap_seed: int, draws: int
) -> dict[str, Any]:
    """Every figure of the test by time on ``scene``: counts, per seed, summary, pairs, bootstrap, breakdowns."""
    return document(scene, *evaluate(scene, seeds, factory, bootstrap_seed), bootstrap_seed, draws)


def evaluate(
    scene: Scene,
    seeds: Sequence[int],
    factory: Callable[[int, list[str]], Any],
    bootstrap_seed: int,
    near_m: float = EDGES_M[0],
) -> tuple[Ground, dict[int, dict[str, np.ndarray]]]:
    """The ranked ground and every score per seed: what :func:`document` and the zones read."""
    if bootstrap_seed not in seeds:
        raise ValueError(f"the bootstrap's seed {bootstrap_seed} is not among the seeds")
    ground = ground_of(scene)
    return ground, scores(scene, ground, seeds, factory, near_m)


def document(
    scene: Scene, ground: Ground, values: dict[int, dict[str, np.ndarray]], bootstrap_seed: int, draws: int
) -> dict[str, Any]:
    """Counts, per seed, summary, pairs, bootstrap and breakdowns of scores already computed."""
    by_seed = per_seed(values, ground)
    with_ground = ground.touch_ground > 0
    counts = {
        "ranked_cells": ground.n,
        "test_records": len(scene.test),
        "test_records_with_ground": ground.records_with_ground,
        "test_sites": len(np.unique(ground.site)),
        "test_sites_with_ground": len(np.unique(ground.site[ground.touch_record[with_ground]])),
        "test_ground_km2": float(ground.cell_ground.sum()) / M2_PER_KM2,
    }
    return {
        "counts": counts,
        "per_seed": {str(seed): m for seed, m in by_seed.items()},
        "summary": summary(by_seed),
        "pairs": pairs(by_seed),
        "bootstrap": bootstrap(values[int(bootstrap_seed)], ground, int(bootstrap_seed), draws),
        "breakdowns": breakdowns(scene, ground, values),
    }

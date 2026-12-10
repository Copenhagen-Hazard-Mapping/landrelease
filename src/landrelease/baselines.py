# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Gate 2 item 2: the baselines the models are measured against, on the seeds and folds of item 1's repeats.

``landrelease repeat --baseline NAME`` runs one of :data:`NAMES` as a seeded repeat set (:mod:`landrelease.repeats`):
the same samples, the same rows, the same split per seed, the same report.

* **population_rank**, no model: a cell's score is its ``population`` feature. Ties - many cells share a value, 0
  above all - are broken per seed by a seeded permutation (``SeedSequence([seed, 1])``, :func:`population_score`),
  so the baseline has a seed band like the models; assessed cells without a value rank last. Beside it, the
  **tie-expected capture** (:func:`tie_expected_capture`) credits a tied value straddling a budget's cut with the
  selected fraction of its cells' ground; it needs no seed. With no probability there is no threshold: its threshold
  row is scored at **the random forest's flagged area** in the same seed of a ``--reference`` set - the top *k*
  cells, *k* the forest's flagged count at the threshold (:func:`at_forest_area`). PR and ROC AUC take the
  population at the samples as the score (scikit-learn counts a tie as half in ROC AUC).
* **rf_population**, **rf_population_roads**, **rf_without_population_roads**: the random forest at its configured
  parameters on a subset of the set's columns (:func:`subset_spec`; ``features.feature_spec(columns=...)``), scored
  at the threshold like the models. The rows, and the cells a baseline assesses, stay those of the full set: a
  subset's model imputes what its columns lack, so its figures are measured on the forest's area.
* **nearest_positive** (owner, 2026-12-09; :mod:`landrelease.nearest_positive`), no model: a held-out cell's score is
  its distance to the nearest positive record of the training folds, nearer first, on the same folds and seeds; ties
  broken per seed as the population's. Like a rank baseline it needs ``--reference``: its threshold row is at the
  forest's flagged area. PR and ROC AUC take ``1 / (1 + d / 1 km)`` at the held-out samples. No tie-expected capture.
* **Named forms** (owner, 2026-12-07): ``rank:<feature>:<asc|desc>`` ranks the cells by one feature as the
  population baseline ranks them by population (``asc``: the smallest value first, e.g. nearest the border for
  ``dist_border``), filed as ``rank_<feature>_<asc|desc>``; ``population_rank`` is ``rank:population:desc`` under its
  own name. ``rf_without:<column>[,<column>...]`` is the forest on every column but those named, filed as the forest.

The plan is section 5 of the Gate 2 plan (owner, 2026-11-23); the build, owner 2026-11-30.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from landrelease import cell_features as CF
from landrelease import nearest_positive as NP
from landrelease import oof_metrics, repeats, site_bootstrap
from landrelease.config import Config
from landrelease.features import FeatureSpec, feature_spec
from landrelease.pipeline import Pipeline
from landrelease.sampling import RECORDS_COL

POPULATION, ROADS = "population", "dist_roads"
POPULATION_RANK = "population_rank"
NEAREST_POSITIVE = NP.NAME
FOREST = repeats.SEED_DEPENDENT_MODEL
#: Each forest baseline: the columns it keeps, or (``None``) every column but :data:`WITHOUT`.
SUBSETS: dict[str, tuple[str, ...] | None] = {
    "rf_population": (POPULATION,),
    "rf_population_roads": (POPULATION, ROADS),
    "rf_without_population_roads": None,
}
WITHOUT = (POPULATION, ROADS)
NAMES = (POPULATION_RANK, *SUBSETS, NEAREST_POSITIVE)
#: The stream of the tie-break, beside the seed: ``SeedSequence([seed, TIE_STREAM])``.
TIE_STREAM = 1
#: The column a rank baseline's stand-in model reads at the samples.
RANK_COLUMN = "_rank"
AT_FOREST_AREA = "the random forest's flagged area at the threshold, same seed"
#: The named forms (owner, 2026-12-07): one feature's rank, and the forest without named columns.
RANK_FORM = re.compile(r"^rank:(?P<feature>[A-Za-z0-9_]+):(?P<direction>asc|desc)$")
WITHOUT_FORM = re.compile(r"^rf_without:(?P<columns>[A-Za-z0-9_]+(?:,[A-Za-z0-9_]+)*)$")
FORMS = "rank:<feature>:<asc|desc>, rf_without:<column>[,<column>...]"


def model_key(name: str) -> str:
    """The model name a baseline's figures are filed under in ``oof_metrics.json``."""
    _known(name)
    if name == NEAREST_POSITIVE:
        return NEAREST_POSITIVE
    rank = rank_of(name)
    if rank is None:
        return FOREST
    if name == POPULATION_RANK:
        return POPULATION_RANK
    feature, ascending = rank
    return f"rank_{feature}_{'asc' if ascending else 'desc'}"


def is_rank_model(model: str) -> bool:
    """Whether a model key is a rank baseline's (no model, no probability, a threshold row at the forest's area)."""
    return model in (POPULATION_RANK, NEAREST_POSITIVE) or model.startswith("rank_")


def needs_reference(name: str) -> bool:
    """Whether a baseline is scored at the forest's flagged area of a ``--reference`` set: the rank baselines and
    ``nearest_positive``."""
    return rank_of(name) is not None or name == NEAREST_POSITIVE


def rank_of(name: str) -> tuple[str, bool] | None:
    """A rank baseline's feature and whether it ranks ascending; ``None`` for a forest baseline."""
    if name == POPULATION_RANK:
        return POPULATION, False
    match = RANK_FORM.match(name)
    return None if match is None else (match["feature"], match["direction"] == "asc")


def checked(name: str) -> str:
    """``name`` when it is a baseline, one of :data:`NAMES` or a named form; refused otherwise."""
    _known(name)
    return name


def _known(name: str) -> None:
    if name not in NAMES and RANK_FORM.match(name) is None and WITHOUT_FORM.match(name) is None:
        raise ValueError(f"unknown baseline {name!r}; one of {', '.join(NAMES)}, or {FORMS}")


def _dropped(name: str) -> tuple[str, ...] | None:
    """The columns ``rf_without:...`` leaves out; ``None`` for any other name."""
    match = WITHOUT_FORM.match(name)
    return None if match is None else tuple(match["columns"].split(","))


# --------------------------------------------------------------------------- the forest on a subset


def subset_columns(cfg: Config, name: str, feature_set: str | None = None) -> list[str]:
    """The columns a forest baseline keeps; refused when the set lacks one it names or leaves out."""
    _known(name)
    full = feature_spec(cfg, feature_set).columns
    dropped = _dropped(name)
    if dropped is not None:
        lacking = sorted(set(dropped) - set(full))
        if lacking:
            raise ValueError(f"the feature set has no column(s) {lacking}; baseline {name!r} cannot leave them out")
        return [c for c in full if c not in dropped]
    if name not in SUBSETS:
        raise ValueError(f"baseline {name!r} fits no model and has no column subset")
    lacking = sorted(set(WITHOUT) - set(full))
    if lacking:
        raise ValueError(f"the feature set has no column(s) {lacking}; the baselines need both")
    kept = SUBSETS[name]
    return [c for c in full if (c not in WITHOUT if kept is None else c in kept)]  # the set's order


def require_columns(cfg: Config, name: str) -> None:
    """Refuse, before a set starts, a baseline whose feature or columns the run's feature set lacks."""
    if name == NEAREST_POSITIVE:
        return  # it reads no feature
    rank = rank_of(name)
    if rank is None:
        subset_columns(cfg, name, cfg.features.feature_set)
    else:
        feature_spec(cfg, cfg.features.feature_set, [rank[0]])


def subset_spec(cfg: Config, name: str, feature_set: str | None = None) -> FeatureSpec:
    """A forest baseline's columns as a spec, in the set's order and each in its own kind."""
    return feature_spec(cfg, feature_set, subset_columns(cfg, name, feature_set))


# --------------------------------------------------------------------------- population alone


def signed(values: np.ndarray, *, ascending: bool) -> np.ndarray:
    """A feature turned so that the cells to rank first carry the largest values: negated when ascending."""
    values = np.asarray(values, dtype="float64")
    return -values if ascending else values


def _ranked_value(population: np.ndarray) -> np.ndarray:
    """The population with no value below every value, so that such cells rank last."""
    population = np.asarray(population, dtype="float64")
    return np.where(np.isnan(population), -np.inf, population)


def population_score(population: np.ndarray, assessed: np.ndarray, seed: int) -> np.ndarray:
    """A score whose order is the population's, ties broken by a seeded permutation; NaN where not assessed.

    Strictly decreasing along that order, from 1 down to ``1 / n``, so that ``oof_metrics.rank_order`` and every
    cut-off of the report give exactly the seeded order.
    """
    position = np.flatnonzero(np.asarray(assessed, dtype=bool))
    tie = np.random.default_rng(np.random.SeedSequence([int(seed), TIE_STREAM])).permutation(len(position))
    order = position[np.lexsort((tie, -_ranked_value(population)[position]))]
    score = np.full(len(population), np.nan)
    n = len(order)
    score[order] = (n - np.arange(n)) / n if n else score[order]
    return score


def tie_expected_capture(
    population: np.ndarray, overlap: np.ndarray | None, assessed: np.ndarray, shares: Sequence[float]
) -> list[float | None]:
    """Per area budget, the capture expected over every tie order: a straddling tie credited pro rata."""
    assessed = np.asarray(assessed, dtype=bool)
    if overlap is None:
        return [None] * len(shares)
    value, ground = _ranked_value(population)[assessed], np.asarray(overlap, dtype="float64")[assessed]
    total = float(ground.sum())
    if total <= 0:
        return [None] * len(shares)
    descending = np.sort(value)[::-1]
    out: list[float | None] = []
    for share in shares:
        k = oof_metrics.budget_count(share, len(value))
        if k == 0:
            out.append(0.0)
            continue
        cut = descending[k - 1]
        above, tied = value > cut, value == cut
        fraction = (k - int(above.sum())) / int(tied.sum())
        out.append(float((ground[above].sum() + fraction * ground[tied].sum()) / total))
    return out


def cut_for(score: np.ndarray, k: int) -> float:
    """The cut-off at which exactly the ``k`` top cells of a strictly ordered ``score`` are flagged."""
    order = oof_metrics.rank_order(score)
    if not 0 <= k <= len(order):
        raise ValueError(f"cannot flag {k} of {len(order)} assessed cell(s)")
    if k == 0:
        return float(score[order[0]]) + 1.0 if len(order) else 1.0
    return float(score[order[k - 1]])


def at_forest_area(score: np.ndarray, forest: np.ndarray, threshold: float) -> np.ndarray:
    """The cells a baseline flags at the forest's flagged area: its top *k*, *k* the forest's count at ``threshold``."""
    score, forest = np.asarray(score, dtype="float64"), np.asarray(forest, dtype="float64")
    if not np.array_equal(np.isfinite(score), np.isfinite(forest)):
        raise ValueError("the baseline and the forest must assess the same cells")
    k = int((forest[np.isfinite(forest)] >= threshold).sum())
    return np.isfinite(score) & (score >= cut_for(score, k))


@dataclasses.dataclass
class _PopulationRank:
    """The stand-in model of the population baseline: it learns nothing and reads its score off the samples."""

    requires_coords: bool = False
    estimator: None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> _PopulationRank:
        return self

    def positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        return X[RANK_COLUMN].to_numpy(dtype="float64")


def _sample_rank(population: pd.Series) -> np.ndarray:
    """The population at the samples as a share in (0, 1]: its order and its ties, nothing else (for the AUCs)."""
    value = population.to_numpy(dtype="float64")
    if np.isnan(value).all():
        return np.ones(len(value))
    filled = np.where(np.isnan(value), np.nanmin(value) - 1.0, value)
    return rankdata(filled, method="average") / len(filled)


def _rank_feature(name: str) -> tuple[str, bool]:
    rank = rank_of(name)
    if rank is None:
        raise ValueError(f"baseline {name!r} is no rank baseline")
    return rank


def fit_population(
    cfg: Config, set_dir: Path, repeat_dir: Path, run_id: str, seed: int, name: str = POPULATION_RANK
) -> None:
    """A rank baseline's parts for one seed: the split, the samples' feature rank and each cell's score."""
    feature, ascending = _rank_feature(name)
    repeats.require_samples(cfg, set_dir)
    feature_spec(cfg, cfg.features.feature_set, [feature])  # refused when the set has no such column
    rows = repeats.training_rows(Pipeline(cfg))
    turned = pd.Series(signed(rows.clean[feature], ascending=ascending), index=rows.clean.index)
    rows = dataclasses.replace(rows, clean=rows.clean.assign(**{RANK_COLUMN: _sample_rank(turned)}))
    run = repeats.fold_split(cfg, rows, _PopulationRank, [RANK_COLUMN])
    scored = [fit.fold for fit in run.fits]
    feats = CF.load(cfg)[1]
    usable = feats[rows.spec.columns].notna().any(axis=1).to_numpy()
    value = signed(feats[feature], ascending=ascending)

    def cell_scores(cell_fold: np.ndarray) -> np.ndarray:
        return population_score(value, np.isin(cell_fold, scored) & usable, seed)

    fitted = repeats.Fitted(set_dir, repeat_dir, rows, run, model_key(name), run_id)
    repeats.write_parts(cfg, fitted, cell_scores, {"params": {}})


def nearest_rows(cfg: Config) -> tuple[repeats.Rows, NP.Table]:
    """The training rows with each row's position in :data:`nearest_positive.ROW_COLUMN`, and the stand-in's table."""
    rows = repeats.training_rows(Pipeline(cfg))
    clean = rows.clean
    if RECORDS_COL not in clean.columns:
        raise ValueError("the samples carry no record keys; nearest_positive needs them (re-run `sample`)")
    grid = repeats._cached_grid(cfg)
    x, y = clean["x"].to_numpy(dtype="float64"), clean["y"].to_numpy(dtype="float64")
    table = NP.Table(x, y, list(clean[RECORDS_COL]), np.asarray(rows.groups), NP.record_geometries(cfg, grid.crs))
    return dataclasses.replace(rows, clean=clean.assign(**{NP.ROW_COLUMN: np.arange(len(clean))})), table


def fit_nearest(cfg: Config, set_dir: Path, repeat_dir: Path, run_id: str, seed: int) -> None:
    """``nearest_positive``'s parts for one seed: the split, the held-out samples' distances and each cell's score."""
    repeats.require_samples(cfg, set_dir)
    rows, table = nearest_rows(cfg)
    run = repeats.fold_split(cfg, rows, lambda: NP.NearestPositive(table), [NP.ROW_COLUMN])
    grid = repeats._cached_grid(cfg)
    cx, cy = grid["x"].to_numpy(dtype="float64"), grid["y"].to_numpy(dtype="float64")
    usable = CF.load(cfg)[1][rows.spec.columns].notna().any(axis=1).to_numpy()

    def cell_scores(cell_fold: np.ndarray) -> np.ndarray:
        distance = np.full(len(cell_fold), np.nan)
        for fit in run.fits:
            idx = np.flatnonzero((cell_fold == fit.fold) & usable)
            distance[idx] = fit.model.distance(cx[idx], cy[idx])
        return population_score(-distance, ~np.isnan(distance), seed)

    fitted = repeats.Fitted(set_dir, repeat_dir, rows, run, NEAREST_POSITIVE, run_id)
    repeats.write_parts(cfg, fitted, cell_scores, {"params": {}})


# --------------------------------------------------------------------------- the reference set


def check_reference(reference: Path, seeds: Sequence[int], samples_sha256: str) -> str:
    """Refuse a reference set that cannot give the forest's flagged area for every seed; returns its name."""
    path = Path(reference) / "repeat_set.json"
    if not path.is_file():
        raise ValueError("the reference is no repeat set")
    record = json.loads(path.read_text())
    if record.get("mode") != repeats.SEEDED or record.get("baseline") or not record.get("complete"):
        raise ValueError(f"reference {Path(reference).name} must be a complete seeded set of the models")
    if FOREST not in record["models"]:
        raise ValueError(f"reference {Path(reference).name} holds no {FOREST}")
    missing = sorted(set(seeds) - set(record["seeds"]))
    if missing:
        raise ValueError(f"reference {Path(reference).name} has no repeat for seed(s) {missing}")
    if record.get("samples_sha256") != samples_sha256:
        raise ValueError(f"reference {Path(reference).name} was run on other samples")
    return Path(reference).name


def _forest_row(reference: Path, seed: int, folds: pd.DataFrame) -> dict[str, Any]:
    """The forest's threshold and budget rows in ``seed``'s reference repeat, its split checked to be ours."""
    repeat_dir = Path(reference) / repeats.repeat_dir_name(seed)
    theirs = pd.read_parquet(repeat_dir / "folds.parquet", columns=["sample_id", "fold"]).sort_values("sample_id")
    ours = folds[["sample_id", "fold"]].sort_values("sample_id")
    if theirs["sample_id"].tolist() != ours["sample_id"].tolist() or theirs["fold"].tolist() != ours["fold"].tolist():
        raise ValueError(f"seed {seed}: the reference repeat was split differently")
    table = json.loads((repeat_dir / "oof_metrics.json").read_text())["models"][FOREST]["table"]
    return {row["row"] if row["row"] == "threshold" else row["area_budget"]: row for row in table}


def assemble_population(
    cfg: Config, set_dir: Path, repeat_dir: Path, run_id: str, seed: int, reference: Path, name: str = POPULATION_RANK
) -> None:
    """A rank baseline's or ``nearest_positive``'s ``oof_metrics.json`` for one seed, at the forest's flagged area of
    that seed."""
    key = model_key(name)
    gathered = repeats.gather(cfg, set_dir, repeat_dir, [key])
    surface = gathered.surface
    folds = pd.read_parquet(repeat_dir / repeats.PARTS / f"{key}.folds.parquet")
    forest = _forest_row(reference, seed, folds)
    score = surface.scores[key]
    cut = cut_for(score, int(forest["threshold"]["n_flagged"]))
    shown = dataclasses.replace(surface, samples=_samples_at_cells(surface, score, cfg.predict.grid_resolution_m))
    body = oof_metrics.report(shown, step_m=cfg.predict.grid_resolution_m, threshold=cut)
    entry = body["models"][key]
    _require_forest_area(entry["table"], forest, seed)
    entry["threshold_free"] = oof_metrics.threshold_free(surface.samples)
    entry["tie_expected_capture"] = _tie_expected(cfg, name, surface, score)
    entry["threshold_row_at"] = {"area": AT_FOREST_AREA, "reference_set": Path(reference).name, "seed": seed}
    sites = site_bootstrap.site_table(shown, cut, cfg.field_map.limits)
    repeats.write_repeat(cfg, repeat_dir, run_id, gathered, body, sites)


def _tie_expected(cfg: Config, name: str, surface: oof_metrics.OofSurface, score: np.ndarray) -> list[float | None]:
    """A rank baseline's tie-expected capture; none for ``nearest_positive``, whose distances rarely tie."""
    rank = rank_of(name)
    if rank is None:
        return [None] * len(oof_metrics.BUDGETS)
    value = signed(CF.load(cfg)[1][rank[0]], ascending=rank[1])
    overlap = surface.hazard_cells.overlaps.get("positive")
    return tie_expected_capture(value, overlap, np.isfinite(score), oof_metrics.BUDGETS)


def _samples_at_cells(surface: oof_metrics.OofSurface, score: np.ndarray, step_m: float) -> pd.DataFrame:
    """The samples with their cell's score as probability, so a sample is flagged where its cell is (-1: no cell)."""
    samples, grid = surface.samples, surface.grid
    located = oof_metrics.cell_of_points(
        grid["x"].to_numpy(), grid["y"].to_numpy(), samples["x"].to_numpy(), samples["y"].to_numpy(), step_m
    )
    at_cell = np.where(located >= 0, score[np.clip(located, 0, None)], np.nan)
    return samples.assign(probability=np.where(np.isfinite(at_cell), at_cell, -1.0))


def _require_forest_area(table: list[dict[str, Any]], forest: dict[str, Any], seed: int) -> None:
    """Same assessed cells (every budget flags as many as the forest's) and the forest's flagged count at the cut."""
    for row in table:
        key = "threshold" if row["row"] == "threshold" else row["area_budget"]
        if row["n_flagged"] != forest[key]["n_flagged"]:
            raise ValueError(f"seed {seed}: the baseline and the forest assess or flag different cells ({key})")


# --------------------------------------------------------------------------- the tasks


def fit_task(cfg: Config, set_dir: Path, repeat_dir: Path, name: str, run_id: str, seed: int) -> None:
    """One baseline's ``fit`` task for one seed."""
    if name == NEAREST_POSITIVE:
        fit_nearest(cfg, set_dir, repeat_dir, run_id, seed)
        return
    if rank_of(name) is not None:
        fit_population(cfg, set_dir, repeat_dir, run_id, seed, name)
        return
    repeats.fit(cfg, set_dir, repeat_dir, FOREST, run_id, subset_columns(cfg, name, cfg.features.feature_set))


def assemble_task(cfg: Config, set_dir: Path, repeat_dir: Path, run_id: str, seed: int, choice: Choice) -> None:
    """One baseline's ``assemble`` task for one seed."""
    if not needs_reference(choice.name):
        repeats.assemble(cfg, set_dir, repeat_dir, run_id)
        return
    if choice.reference is None:
        raise ValueError(f"{choice.name} needs --reference")
    assemble_population(cfg, set_dir, repeat_dir, run_id, seed, choice.reference, choice.name)


@dataclasses.dataclass(frozen=True)
class Choice:
    """A baseline asked for: its name and, for a rank baseline, the seeded set of the models it matches."""

    name: str
    reference: Path | None = None

    def check(self, seeds: Sequence[int], samples_sha256: str) -> str | None:
        """Refuse what cannot run; returns the reference set's name, if any."""
        _known(self.name)
        if needs_reference(self.name) != (self.reference is not None):
            raise ValueError(
                "--reference is needed by a rank baseline (population_rank, rank:...) and nearest_positive, by no other"
            )
        if self.reference is None:
            return None
        return check_reference(self.reference, seeds, samples_sha256)


def tie_expected_mean(entries: Sequence[dict[str, Any]]) -> list[float | None]:
    """Per budget, the tie-expected capture averaged over repeats (it changes only with the assessed cells)."""
    columns = list(zip(*(e.get("tie_expected_capture") or [None] * len(oof_metrics.BUDGETS) for e in entries)))
    out: list[float | None] = []
    for values in columns:
        defined = [v for v in values if v is not None]
        out.append(sum(defined) / len(defined) if defined else None)
    return out

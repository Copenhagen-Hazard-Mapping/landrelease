# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The bootstrap over sites: how much one repeat's figures lean on which hazard sites happened to be known.

It keeps the model, the ranking and the flagged cells of one repeat and resamples, with replacement, what the figures
are averaged over (plan item 1):

* **sites** - the scored hazard records (every record but released land) - for the capture at each area budget
  (the resampled sites' positive hazard ground under flagged cells over their positive hazard ground, both inside the
  assessed cells) and for polygon PoD (the resampled sites a flagged cell reaches over those touching the assessed
  area). One draw of the sites serves every model, so the models stay paired;
* **cross-validation groups** for pooled PR AUC and ROC AUC: negatives belong to groups, not to sites. A sample
  counts as often as its group was drawn (``sample_weight``, which equals repeating the rows).

It never refits, so it understates the uncertainty of a retrained model.

**Per-site ground.** ``positive_area_covered_share`` divides the *union* of the positive records' ground, overlaps
counted once. Each cell's union ground is shared among the positive records touching it in proportion to their own
overlap with it, so the sites' ground adds up to the union cell by cell, and with every site drawn once the bootstrap
gives the report's figure. Polygon PoD counts a record as one site; the report counts polygon rows, which agree when
each record has one row. The printed point estimate is checked against the repeat's ``oof_metrics.json``.

**What each field-map class held** (owner, 2026-11-26; area-share rule): per site also its *target* ground - every
scored record's, whatever its state, shared out the same way over the targets' union - and its target ground under
the top share of each of the field map's limits (:func:`class_column`). Each draw's class held is then the drawn
sites' ground between two edges over their ground (:func:`class_figures`): with every site drawn once, the field
map's own numbers. ``repeat-summary --noise-band --bootstrap`` takes each interval's half-width.

:func:`site_table` runs in the repeat's ``assemble`` step and writes ``sites.parquet`` (counts and areas per site,
no record id, no geometry); :func:`intervals` reads it, ``oof_predictions.parquet`` and ``folds.parquet``. Pure.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from landrelease import areal, oof_metrics
from landrelease.sampling import POSITIVE

SCHEMA = "landrelease/site_bootstrap/1"
DRAWS = 1000
#: The resampling seed: fixed, so that a bootstrap is reproducible; one stream for sites, one for groups.
SEED = 20261126
SITES_STREAM, GROUPS_STREAM = 0, 1
QUANTILES = (0.025, 0.975)
#: The table rows in :func:`oof_metrics.flagged_rows` order: the four area budgets, then the operating threshold.
ROWS = (*(f"budget_{round(b * 100)}" for b in oof_metrics.BUDGETS), "threshold")


def class_column(limit: float) -> str:
    """The column of the target ground under the top ``limit`` share of the assessed area."""
    return f"targets_covered_at_{limit:g}"


def site_table(surface: oof_metrics.OofSurface, threshold: float, limits: Sequence[float] = ()) -> pd.DataFrame:
    """Per model and scored hazard record: touches the assessed area, positive ground, and per row covered/detected.

    With the field map's ``limits``, also its target ground and that ground under the top share of each limit.
    """
    touches = surface.hazard_cells.touches
    targets, _ = areal.split_released_land(surface.hazards)
    sites = np.array(sorted({str(r) for r in targets["_record_id"]}), dtype=object) if len(targets) else np.array([])
    rows = touches[touches["record_id"].astype(str).isin(set(sites.tolist()))]
    site = np.searchsorted(sites, rows["record_id"].astype(str).to_numpy(dtype=object)).astype(np.int64)
    cell = rows["cell"].to_numpy(dtype=np.int64)
    overlaps, n_cells = surface.hazard_cells.overlaps, len(surface.grid)
    positive = np.where(rows["label_state"].astype(str).to_numpy() == POSITIVE, rows["area_m2"].to_numpy(), 0.0)
    share = _ground_share(positive, cell, overlaps.get(POSITIVE), n_cells)
    target_share = _ground_share(
        rows["area_m2"].to_numpy(dtype="float64"), cell, overlaps.get(oof_metrics.TARGETS), n_cells
    )
    frames = []
    for name, score in surface.scores.items():
        assessed = np.isfinite(np.asarray(score, dtype="float64"))[cell]
        columns: dict[str, Any] = {
            "model": name,
            "inside": _per_site(site, assessed, len(sites)) > 0,
            "ground_m2": _per_site(site, share * assessed, len(sites)),
        }
        for row, (_, _, _, flagged) in zip(ROWS, oof_metrics.flagged_rows(score, threshold), strict=True):
            columns[f"covered_{row}"] = _per_site(site, share * flagged[cell], len(sites))
            columns[f"detected_{row}"] = _per_site(site, flagged[cell], len(sites)) > 0
        if limits:
            columns |= _class_columns(score, limits, site, cell, target_share * assessed, len(sites))
        frames.append(pd.DataFrame(columns, index=pd.RangeIndex(len(sites))))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["model", "inside", "ground_m2"])


def _class_columns(
    score: np.ndarray, limits: Sequence[float], site: np.ndarray, cell: np.ndarray, ground: np.ndarray, n_sites: int
) -> dict[str, np.ndarray]:
    """Each site's assessed target ground, and that ground in the top ``budget_count`` cells of each limit."""
    order = oof_metrics.rank_order(score)
    columns = {"targets_ground_m2": _per_site(site, ground, n_sites)}
    for limit in limits:
        top = np.zeros(len(score), dtype=bool)
        top[order[: oof_metrics.budget_count(limit, len(order))]] = True
        columns[class_column(limit)] = _per_site(site, ground * top[cell], n_sites)
    return columns


def _per_site(site: np.ndarray, weights: np.ndarray, n_sites: int) -> np.ndarray:
    return np.bincount(site, weights=np.asarray(weights, dtype="float64"), minlength=n_sites)


def _ground_share(area: np.ndarray, cell: np.ndarray, union: np.ndarray | None, n_cells: int) -> np.ndarray:
    """Each touch's part of its cell's ``union`` ground, in proportion to its ``area`` there (0 leaves it out)."""
    if union is None or not len(area):
        return np.zeros(len(area))
    total = np.bincount(cell, weights=area, minlength=n_cells)[cell]
    return np.divide(union[cell] * area, total, out=np.zeros(len(area)), where=total > 0)


# --------------------------------------------------------------------------- the resampling


def _counts(n: int, draws: int, stream: int) -> np.ndarray:
    """``draws`` resamples of ``n`` units with replacement, as how often each unit is drawn; the first is the data."""
    rng = np.random.default_rng([SEED, stream])
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=draws) if n else np.zeros((draws, 0), dtype=np.int64)
    return np.vstack([np.ones((1, n), dtype=np.int64), counts])


def _summary(values: np.ndarray) -> dict[str, Any]:
    """The point estimate (first value) and the 2.5-97.5 % interval of the draws, undefined draws left out."""
    point, draws = values[0], values[1:]
    defined = draws[np.isfinite(draws)]
    low, high = np.quantile(defined, QUANTILES) if len(defined) else (None, None)
    return {
        "point": float(point) if np.isfinite(point) else None,
        "low": None if low is None else float(low),
        "high": None if high is None else float(high),
        "undefined_draws": int(len(draws) - len(defined)),
    }


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.divide(top, bottom, out=np.full(len(top), np.nan), where=bottom > 0)


def site_figures(sites: pd.DataFrame, counts: np.ndarray) -> dict[str, dict[str, Any]]:
    """Capture and polygon PoD per row, over the site draws ``counts`` (draws x sites, the first all ones)."""
    out = {}
    ground = counts @ sites["ground_m2"].to_numpy(dtype="float64")
    inside = counts @ sites["inside"].to_numpy(dtype="float64")
    for row in ROWS:
        out[f"capture_{row}"] = _summary(_ratio(counts @ sites[f"covered_{row}"].to_numpy(dtype="float64"), ground))
        detected = counts @ sites[f"detected_{row}"].to_numpy(dtype="float64")
        out[f"polygon_pod_{row}"] = _summary(_ratio(detected, inside))
    return out


def class_figures(sites: pd.DataFrame, counts: np.ndarray, limits: Sequence[float]) -> list[dict[str, Any]]:
    """What each field-map class held over the site draws ``counts``, one summary per class, highest first."""
    missing = [c for c in (*map(class_column, limits), "targets_ground_m2") if c not in sites.columns]
    if missing:
        raise ValueError(f"the site table holds no class columns {missing}: repeat the set with these field limits")
    ground = counts @ sites["targets_ground_m2"].to_numpy(dtype="float64")
    covered = [counts @ sites[class_column(limit)].to_numpy(dtype="float64") for limit in limits]
    edges = [np.zeros(len(counts)), *covered, ground]
    return [_summary(_ratio(high - low, ground)) for low, high in pairwise(edges)]


def group_figures(samples: pd.DataFrame, counts: np.ndarray, group_index: np.ndarray) -> dict[str, dict[str, Any]]:
    """Pooled PR AUC and ROC AUC over the group draws ``counts``; ``group_index`` is each sample's group position."""
    labels = samples["label"].to_numpy()
    probability = samples["probability"].to_numpy(dtype="float64")
    pr, roc = np.full(len(counts), np.nan), np.full(len(counts), np.nan)
    for i, drawn in enumerate(counts):
        weight = drawn[group_index].astype("float64")
        kept = weight > 0
        if len(np.unique(labels[kept])) == 2:
            pr[i] = average_precision_score(labels[kept], probability[kept], sample_weight=weight[kept])
            roc[i] = roc_auc_score(labels[kept], probability[kept], sample_weight=weight[kept])
    return {"pr_auc": _summary(pr), "roc_auc": _summary(roc)}


def intervals(sites: pd.DataFrame, samples: pd.DataFrame, folds: pd.DataFrame, draws: int = DRAWS) -> dict[str, Any]:
    """Every model's figures: the point estimate and the 2.5-97.5 % interval over ``draws`` resamples."""
    groups = folds[["sample_id", "group"]].drop_duplicates()
    models = {}
    for name in sorted(set(sites["model"])):
        own = sites[sites["model"] == name].reset_index(drop=True)
        held = samples[samples["model"] == name].merge(groups, on="sample_id", how="left", validate="one_to_one")
        if held["group"].isna().any():
            raise ValueError(f"{int(held['group'].isna().sum())} held-out sample(s) of {name} have no group")
        unique, group_index = np.unique(held["group"].to_numpy(dtype=np.int64), return_inverse=True)
        models[name] = {
            "n_sites": len(own),
            "n_sites_inside": int(own["inside"].sum()),
            "n_groups": len(unique),
            **site_figures(own, _counts(len(own), draws, SITES_STREAM)),
            **group_figures(held, _counts(len(unique), draws, GROUPS_STREAM), group_index),
        }
    return {"schema": SCHEMA, "draws": draws, "seed": SEED, "quantiles": list(QUANTILES), "models": models}

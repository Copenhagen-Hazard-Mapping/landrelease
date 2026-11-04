# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Recompute every number in ``oof_metrics.json`` from the persisted artefacts alone.

**An independent implementation.** It imports none of the code that wrote the numbers - not
:mod:`landrelease.areal`, :mod:`~landrelease.evaluation`, :mod:`~landrelease.oof`,
:mod:`~landrelease.oof_metrics`, :mod:`~landrelease.oof_io`, :mod:`~landrelease.pipeline`,
:mod:`~landrelease.models` or :mod:`~landrelease.heatmap` - and no statistics library: numpy,
pandas, pyogrio and rasterio only, the config for where the files are, and io's input guard for
what it opens through GDAL (``vector_source`` for the GeoPackage, ``open_raster`` for the heat-map
rasters). So it catches a wrong formula, not only a nondeterministic one.

It reads ``oof_metrics.json``, ``oof_predictions.parquet``, ``oof_surface.parquet``,
``hazard_cells.parquet``, ``final_surface.parquet``, the cell points of ``predictions.gpkg`` (where
each cell lies, to place each sample in its cell) and every heat-map raster. It opens no model and
no input layer, and refits nothing.

**One run, or no audit.** The files' names carry no run id, so a stale file from an earlier run
would sit under the same name. Each carries its run id inside - a header key, a ``run_id`` column,
the GeoPackage's layer metadata - and the audit refuses, naming the files, unless all agree. Each
raster's ``run_id`` tag must then be that run's, and each class raster must hold, per class 1-4,
the cells of its budget: the 1, 2, 5 and 10 % cut-offs of its own surface's ranking.

Counts must match exactly. A float is compared at the artefact's precision: the recomputed value,
rounded to six decimals, may differ from the file by at most one unit in the sixth decimal, since
two sums of the same numbers in a different order can round either side of a boundary.

What it deliberately does not do: check the header, which records parameters rather than results,
or any text field.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyogrio
from rasterio.errors import RasterioIOError

from landrelease.config import Config
from landrelease.io import open_raster, vector_source

#: The shared header of every metrics artefact: parameters and provenance, not results.
HEADER_KEYS = (
    "schema",
    "run_id",
    "created_utc",
    "landrelease_version",
    "threshold",
    "risk_thresholds",
    "flagged_band_min",
    "positive_label_states",
    "hazard_filter",
    "resolved_inputs",
    "input_digests",
    "caveats",
)

#: The method's constants, restated here rather than imported: the audit checks them too.
BUDGETS = (0.01, 0.02, 0.05, 0.10)
CURVE_STEP = 0.005
RULES = ("record", "mixed", "block", "nearest")
UNASSESSED_FOLD = -1
TARGETS = "targets"
ZERO = "zero"
#: z of a two-sided 95 % interval, written out: the audit imports no statistics library.
Z95 = 1.959963984540054
DECIMALS = 6
TOLERANCE = 1e-6 + 1e-12

_MISSING = object()


@dataclass
class AuditResult:
    checked: list[str] = field(default_factory=list)
    differences: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Ground:
    """What every model's figures are measured against: the grid, the rule and the hazard ground."""

    step_m: float
    rule: np.ndarray
    fold: np.ndarray
    unions: dict[str, np.ndarray]
    touches: pd.DataFrame
    records: pd.DataFrame
    lattice: pd.MultiIndex
    origin: tuple[float, float]


def run(cfg: Config) -> AuditResult:
    """Recompute and compare; ``differences`` is empty when every number agrees.

    Artefacts of different runs are refused: one difference naming them, and nothing recomputed.
    """
    payload = json.loads(cfg.path("oof_metrics").read_text())
    surface = pd.read_parquet(cfg.path("oof_surface"))
    samples = pd.read_parquet(cfg.path("oof_predictions"))
    hazard = pd.read_parquet(cfg.path("hazard_cells"))
    final = pd.read_parquet(cfg.path("final_surface"))
    tables = {"oof_surface": surface, "oof_predictions": samples, "hazard_cells": hazard, "final_surface": final}
    runs = {cfg.path("oof_metrics").name: {payload.get("run_id")}}
    runs |= {cfg.path(key).name: _run_ids(frame) for key, frame in tables.items()}
    runs[cfg.path("predictions").name] = {_layer_run_id(cfg.path("predictions"))}
    if len(set().union(*runs.values())) > 1:
        return AuditResult(differences=[_refusal(runs)])

    ground = _ground(cfg, surface, hazard)
    expected = {
        "budgets": list(BUDGETS),
        "n_cells": len(ground.rule),
        "rule_counts": _rule_counts(ground),
        "models": {
            str(name): _model(ground, rows, samples[samples["model"] == name], float(payload["threshold"]))
            for name, rows in surface.groupby("model", sort=False)
        },
    }
    result = AuditResult()
    _compare(expected, payload, "", result)
    _rasters(cfg, str(payload["run_id"]), {"final": final, "oof": surface}, result)
    return result


# --------------------------------------------------------------------------- one run


def _run_ids(frame: pd.DataFrame) -> set[str | None]:
    """The run ids a table holds - ``{None}`` when it has no ``run_id`` column."""
    if "run_id" not in frame.columns:
        return {None}
    return {str(value) for value in frame["run_id"].dropna().unique()} or {None}


def _layer_run_id(path: Path) -> str | None:
    """The run id in a GeoPackage's layer metadata - not a column, so the layer gains none.

    ``path`` comes from the config, so it passes io's input guard before GDAL sees it.
    """
    return (pyogrio.read_info(vector_source(path)).get("layer_metadata") or {}).get("run_id")


def _refusal(runs: dict[str, set[str | None]]) -> str:
    by_run: dict[str | None, list[str]] = {}
    for name, ids in runs.items():
        for run_id in ids:
            by_run.setdefault(run_id, []).append(name)
    listed = "; ".join(f"{run_id}: {', '.join(names)}" for run_id, names in by_run.items())
    return f"refused: the artefacts come from different runs - {listed}"


# --------------------------------------------------------------------------- the heat maps


def _rasters(cfg: Config, run_id: str, surfaces: dict[str, pd.DataFrame], result: AuditResult) -> None:
    """Every raster's ``run_id`` tag, and each class raster's pixels per class 1-4 against its budgets."""
    folder = cfg.path("heatmap")
    for surface, frame in surfaces.items():
        for name, rows in frame.groupby("model", sort=False):
            n = int(rows["score"].notna().sum())
            counts = np.diff([_count(share, n) for share in (0.0, *BUDGETS)])
            _raster(folder / f"{surface}_{name}_score.tif", run_id, None, result)
            _raster(folder / f"{surface}_{name}_class.tif", run_id, counts, result)


def _raster(path: Path, run_id: str, counts: np.ndarray | None, result: AuditResult) -> None:
    label = f"{path.parent.name}/{path.name}"
    if not path.exists():
        result.differences.append(f"{label}: missing")
        return
    try:
        with open_raster(path) as src:
            tag = src.tags().get("run_id")
            found = None if counts is None else np.bincount(src.read(1).ravel(), minlength=len(BUDGETS) + 1)[1:]
    except RasterioIOError as exc:
        result.differences.append(f"{label}: unreadable as a GeoTIFF ({exc})")
        return
    result.checked.append(f"{label}.run_id")
    if tag != run_id:
        result.differences.append(f"{label}: run_id tag {tag!r}, the run is {run_id!r}")
    for c, want in enumerate([] if counts is None else counts.tolist(), start=1):
        result.checked.append(f"{label}.class {c}")
        if int(found[c - 1]) != want:
            result.differences.append(
                f"{label}: class {c} holds {int(found[c - 1])} pixel(s), the {BUDGETS[c - 1]:.0%} budget {want} cell(s)"
            )


# --------------------------------------------------------------------------- the ground


def _ground(cfg: Config, surface: pd.DataFrame, hazard: pd.DataFrame) -> _Ground:
    points = pyogrio.read_dataframe(vector_source(cfg.path("predictions")), columns=["cell_id"])
    order = np.argsort(points["cell_id"].to_numpy())
    x, y = points.geometry.x.to_numpy()[order], points.geometry.y.to_numpy()[order]
    xs = np.unique(x)
    step = (
        round(float(np.min(np.diff(xs))), DECIMALS)
        if len(xs) > 1
        else round(float(np.min(np.diff(np.unique(y)))), DECIMALS)
    )
    origin = (float(x.min()), float(y.min()))
    lattice = pd.MultiIndex.from_arrays(
        [np.rint((x - origin[0]) / step).astype(np.int64), np.rint((y - origin[1]) / step).astype(np.int64)]
    )

    first = surface[surface["model"] == surface["model"].iloc[0]].sort_values("cell_id")
    unions = {
        str(label): np.bincount(rows["cell_id"].to_numpy(dtype=np.int64), weights=rows["overlap_m2"], minlength=len(x))
        for label, rows in hazard[hazard["layer"] == "union"].groupby("label_state")
    }
    records = hazard[hazard["layer"].isin(["record", "untouched"])][["record_id", "label_state"]]
    return _Ground(
        step_m=step,
        rule=first["rule"].to_numpy(dtype=object),
        fold=first["fold"].to_numpy(dtype=np.int64),
        unions=unions,
        touches=hazard[hazard["layer"] == "record"][["cell_id", "record_id"]],
        records=records.drop_duplicates("record_id").reset_index(drop=True),
        lattice=lattice,
        origin=origin,
    )


def _cells_of(ground: _Ground, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The cell each point lies in - the one whose centre is nearest along both axes - or -1."""
    ix = np.floor((np.asarray(x, dtype="float64") - ground.origin[0]) / ground.step_m + 0.5).astype(np.int64)
    iy = np.floor((np.asarray(y, dtype="float64") - ground.origin[1]) / ground.step_m + 0.5).astype(np.int64)
    return ground.lattice.get_indexer(pd.MultiIndex.from_arrays([ix, iy])).astype(np.int64)


def _rule_counts(ground: _Ground) -> dict[str, dict[str, Any]]:
    targets = ground.unions.get(TARGETS, np.zeros(len(ground.rule)))
    return {
        rule: {
            "cells": int((ground.rule == rule).sum()),
            "unassessed": int(((ground.rule == rule) & (ground.fold == UNASSESSED_FOLD)).sum()),
            "hazard_area_m2": float(targets[ground.rule == rule].sum()),
        }
        for rule in RULES
    }


# --------------------------------------------------------------------------- one model


def _model(ground: _Ground, rows: pd.DataFrame, samples: pd.DataFrame, threshold: float) -> dict[str, Any]:
    score = rows.sort_values("cell_id")["score"].to_numpy(dtype="float64")
    cells = _cells_of(ground, samples["x"].to_numpy(), samples["y"].to_numpy())
    labels = samples["label"].to_numpy()
    return {
        "threshold_free": _threshold_free(labels, samples["probability"].to_numpy(dtype="float64")),
        "table": _table(ground, score, samples, cells, threshold),
        "curve": _curve(ground, score, cells[labels == 1], threshold),
    }


def _ranked(score: np.ndarray) -> np.ndarray:
    """Assessed cells by score, highest first, ties by cell id."""
    assessed = np.flatnonzero(~np.isnan(score))
    return assessed[np.lexsort((assessed, -score[assessed]))]


def _count(share: float, n: int) -> int:
    return int(np.floor(share * n + 0.5))


def _table(ground: _Ground, score: np.ndarray, samples: pd.DataFrame, cells: np.ndarray, threshold: float) -> list:
    order = _ranked(score)
    specs = [(budget, _count(budget, len(order))) for budget in BUDGETS] + [(None, int((score >= threshold).sum()))]
    rows = []
    for budget, k in specs:
        flagged = np.zeros(len(score), dtype=bool)
        flagged[order[:k]] = True
        cut = threshold if budget is None else (float(score[order[k - 1]]) if k else None)
        rows.append(_table_row(ground, score, samples, cells, flagged, cut, budget))
    return rows


def _table_row(ground, score, samples, cells, flagged, cut, budget) -> dict[str, Any]:
    assessed = ~np.isnan(score)
    area_share = float(flagged.sum() / assessed.sum()) if assessed.any() else None
    covered = _covered(ground.unions.get("positive"), assessed, flagged)
    keep = ground.rule != "mixed"
    sample_kept = (cells < 0) | keep[np.clip(cells, 0, None)]
    excluded = _areal(ground, assessed & keep, flagged & keep)
    return {
        "area_budget": budget,
        "threshold": cut if budget is None else None,
        "cut_off": cut,
        "area_share": area_share,
        **_areal(ground, assessed, flagged),
        "positive_area_covered_share": covered,
        "lift": covered / area_share if covered is not None and area_share else None,
        **_rates(samples, np.ones(len(samples), dtype=bool), cut),
        "mixed_excluded": {
            "n_cells_excluded": int((~keep).sum()),
            **{key: value for key, value in _rates(samples, sample_kept, cut).items() if key != "far_rate"},
            "polygon_pod": excluded["polygon_pod"],
            "hazard_area_flagged_share": excluded["hazard_area_flagged_share"],
            "positive_area_covered_share": _covered(ground.unions.get("positive"), assessed & keep, flagged & keep),
        },
    }


# --------------------------------------------------------------------------- areal figures


def _areal(ground: _Ground, assessed: np.ndarray, flagged: np.ndarray) -> dict[str, Any]:
    """The areal figures of one flagged set, from the hit rule: any overlap of positive area."""
    flagged = flagged & assessed
    cell_area = ground.step_m**2
    targets = ground.unions.get(TARGETS, np.zeros(len(assessed)))
    n_assessed, n_flagged = int(assessed.sum()), int(flagged.sum())
    clipped, inter = float(targets[assessed].sum()), float(targets[flagged].sum())
    out = {
        "n_flagged": n_flagged,
        "flagged_area_km2": n_flagged * cell_area / 1e6,
        "far_per_km2": None,
        "polygon_overlap_iou": None,
        "hazard_area_flagged_share": None,
        "polygon_pod": _polygons(ground, assessed, flagged, zero=False),
        "zero_polygons_flagged": _polygons(ground, assessed, flagged, zero=True),
        "unflagged_area_share": None,
    }
    if n_assessed:
        hits = int((flagged & (targets > 0)).sum())
        out["far_per_km2"] = (n_flagged - hits) / (n_assessed * cell_area / 1e6)
        out["unflagged_area_share"] = 1.0 - n_flagged / n_assessed
    if n_assessed and clipped > 0:
        union = n_flagged * cell_area + clipped - inter
        out["polygon_overlap_iou"] = inter / union if union > 0 else None
        out["hazard_area_flagged_share"] = inter / clipped
    return out


def _polygons(ground: _Ground, assessed: np.ndarray, flagged: np.ndarray, *, zero: bool) -> dict[str, Any] | None:
    """Records reached by one flagged cell: the targets (``zero=False``) or released land."""
    records = ground.records
    has_states = bool(records["label_state"].notna().any())
    if zero and not has_states:
        return None
    is_zero = records["label_state"].eq(ZERO).to_numpy()
    chosen = records[is_zero if zero else ~is_zero]
    cells = ground.touches["cell_id"].to_numpy(dtype=np.int64)
    ids = chosen["record_id"]
    inside = ids.isin(set(ground.touches["record_id"][assessed[cells]])).to_numpy()
    reached = inside & ids.isin(set(ground.touches["record_id"][flagged[cells]])).to_numpy()
    out = {
        "value": _share(int(reached.sum()), int(inside.sum())),
        ("n_flagged" if zero else "n_detected"): int(reached.sum()),
        "n_polygons": int(inside.sum()),
        "n_polygons_outside_assessed": int((~inside).sum()),
    }
    if not zero:
        out["by_label_state"] = (
            _by_state(chosen["label_state"].to_numpy(dtype=object), inside, reached) if has_states else None
        )
    return out


def _by_state(states: np.ndarray, inside: np.ndarray, reached: np.ndarray) -> dict[str, dict[str, Any]]:
    out = {}
    for state in sorted(set(states[inside].astype(str))):
        selected = inside & (states.astype(str) == state)
        n, hit = int(selected.sum()), int((reached & selected).sum())
        out[state] = {"n_polygons": n, "n_detected": hit, "value": _share(hit, n)}
    return out


def _share(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _covered(overlap: np.ndarray | None, assessed: np.ndarray, flagged: np.ndarray) -> float | None:
    if overlap is None:
        return None
    total = float(overlap[assessed].sum())
    return float(overlap[flagged & assessed].sum()) / total if total > 0 else None


# --------------------------------------------------------------------------- sample figures


def _rates(samples: pd.DataFrame, keep: np.ndarray, cut: float | None) -> dict[str, Any]:
    labels = samples["label"].to_numpy()[keep]
    probability = samples["probability"].to_numpy(dtype="float64")[keep]
    flagged = np.zeros(len(labels), dtype=bool) if cut is None else probability >= cut
    positives, negatives = int((labels == 1).sum()), int((labels == 0).sum())
    detected = int((flagged & (labels == 1)).sum())
    return {
        "pod": detected / positives if positives else None,
        "pod_ci95": _wilson(detected, positives),
        "far_rate": int((flagged & (labels == 0)).sum()) / negatives if negatives else None,
    }


def _wilson(successes: int, trials: int) -> list[float] | None:
    if trials <= 0:
        return None
    p = successes / trials
    denom = 1 + Z95**2 / trials
    centre = (p + Z95**2 / (2 * trials)) / denom
    half = Z95 / denom * np.sqrt(p * (1 - p) / trials + Z95**2 / (4 * trials**2))
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    return [0.0 if successes == 0 else float(lo), 1.0 if successes == trials else float(hi)]


def _threshold_free(labels: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    """ROC AUC by the rank-sum identity, PR AUC as average precision over the distinct scores."""
    positives, negatives = int((labels == 1).sum()), int((labels == 0).sum())
    both = positives > 0 and negatives > 0
    roc = pr = None
    if both:
        ranks = pd.Series(probability).rank(method="average").to_numpy()
        roc = float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))
        steps = pd.DataFrame({"p": probability, "tp": labels == 1}).groupby("p")["tp"].agg(["sum", "count"])
        steps = steps.sort_index(ascending=False)
        tp, flagged = steps["sum"].cumsum().to_numpy(), steps["count"].cumsum().to_numpy()
        recall = tp / positives
        pr = float(np.sum(np.diff(np.concatenate([[0.0], recall])) * (tp / flagged)))
    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "positive_share": float(labels.mean()) if len(labels) else None,
        "n_samples": len(labels),
    }


# --------------------------------------------------------------------------- the curve


def _curve(ground: _Ground, score: np.ndarray, point_cells: np.ndarray, threshold: float) -> dict[str, Any]:
    order = _ranked(score)
    n = len(order)
    rank = np.full(len(score), np.iinfo(np.int64).max, dtype=np.int64)
    rank[order] = np.arange(n)
    shares = [CURVE_STEP * i for i in range(1, round(1 / CURVE_STEP) + 1)] + list(BUDGETS)
    ks = sorted({_count(s, n) for s in shares} | {int((score >= threshold).sum())} - {0})
    point_rank = np.where(point_cells >= 0, rank[np.clip(point_cells, 0, None)], np.iinfo(np.int64).max)
    covered = {}
    for label, overlap in ground.unions.items():
        cumulative = np.cumsum(overlap[order])
        if n and cumulative[-1] > 0:
            covered[label] = [float(cumulative[k - 1] / cumulative[-1]) for k in ks]
    return {
        "area_share": [k / n for k in ks],
        "n_flagged": ks,
        "cut_off": [float(score[order[k - 1]]) for k in ks],
        "points_captured": [float((point_rank < k).sum() / len(point_cells)) for k in ks] if len(point_cells) else None,
        "polygons_touched": _touched(ground, rank, ks),
        "hazard_area_covered": covered,
    }


def _touched(ground: _Ground, rank: np.ndarray, ks: list[int]) -> dict[str, list[float]]:
    touches = ground.touches.assign(rank=rank[ground.touches["cell_id"].to_numpy(dtype=np.int64)])
    touches = touches[touches["rank"] < np.iinfo(np.int64).max]
    first = touches.groupby("record_id")["rank"].min()
    states = ground.records.set_index("record_id")["label_state"].reindex(first.index).fillna(TARGETS)
    out = {}
    for state, ranks in first.groupby(states.astype(str)):
        ordered = np.sort(ranks.to_numpy())
        out[str(state)] = [float(np.searchsorted(ordered, k) / len(ordered)) for k in ks]
    return out


# --------------------------------------------------------------------------- comparison


def _compare(expected: Any, actual: Any, path: str, result: AuditResult) -> None:
    """Walk what was recomputed, and set every number beside the file's."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            found = actual.get(key, _MISSING) if isinstance(actual, dict) else _MISSING
            _compare(value, found, f"{path}.{key}" if path else key, result)
        return
    if isinstance(expected, list):
        found = actual if isinstance(actual, list) else []
        if len(found) != len(expected):
            result.differences.append(f"{path}: file holds {len(found)} value(s), recomputed {len(expected)}")
        for i, value in enumerate(expected):
            _compare(value, found[i] if i < len(found) else _MISSING, f"{path}[{i}]", result)
        return
    result.checked.append(path)
    if not _same(expected, actual):
        shown = round(expected, DECIMALS) if isinstance(expected, float) else expected
        result.differences.append(f"{path}: file {actual!r}, recomputed {shown!r}")


def _same(expected: Any, actual: Any) -> bool:
    if expected is None or actual is None or actual is _MISSING:
        return expected is None and actual is None
    if isinstance(expected, (int, np.integer)) and not isinstance(expected, bool):
        return isinstance(actual, int) and actual == int(expected)
    return abs(round(float(expected), DECIMALS) - float(actual)) <= TOLERANCE

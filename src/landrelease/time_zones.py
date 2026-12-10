# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The zones of the test by time (owner, 2026-12-10). Pure: no config, no file.

**A cell's zone** is its distance, from the centre, to the nearest training record's polygon (the distance
``nearest_positive`` ranks by), in bands cut at the edges: by default under 1 km, 1 to 5 km and over 5 km
(:data:`time_metrics.EDGES_M`). Edges are positive, finite and increasing; a cell at an edge belongs to the band
above it.

**Per zone**: its cells and their share of the ranked cells, the test ground in it and its share of the test
ground; then, with **only the zone's cells ranked** and the budgets 1, 2, 5 and 10 % of the zone's cells, the capture
of the zone's test ground by the forest, ``forest_static``, ``nearest_positive`` and chance, and their mean (mean and
sd over the seeds, as for the whole ground, and each seed's figures, so that two sets can be paired zone by zone
(:mod:`landrelease.time_pair`; owner, 2026-12-10); and the bootstrap over the sites with ground in the zone, at the
bootstrap's seed, for the forest minus chance. A test record reaching over two zones has its ground counted in each
zone by the cells it lies in.

What the zones do not show: a zone's figures rank its cells alone, so they say how well a score orders the ground at
that distance, not how much of the whole budget a ranking of the region would spend there.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from landrelease import time_metrics as TM
from landrelease.repeat_summary import _num, _row

#: The scores measured per zone; chance beside them.
ZONE_SCORES = (TM.FOREST, TM.STATIC, TM.NEAREST)
PAIR = f"{TM.FOREST} - {TM.CHANCE}"


def check_edges(edges: Sequence[float]) -> tuple[float, ...]:
    """The edges as floats; refused unless positive, finite and strictly increasing, at least one."""
    out = tuple(float(e) for e in edges)
    if not out or any(not math.isfinite(e) or e <= 0 for e in out) or any(b <= a for a, b in itertools.pairwise(out)):
        raise ValueError(f"zone edges must be one or more positive, finite, increasing distances (m), got {out}")
    return out


def _km(metres: float) -> str:
    return f"{metres / 1000.0:g}"


def labels(edges: Sequence[float]) -> list[str]:
    """``under 1 km``, ``1 to 5 km``, ``over 5 km`` for the edges 1000 and 5000."""
    edges = check_edges(edges)
    inner = [f"{_km(a)} to {_km(b)} km" for a, b in itertools.pairwise(edges)]
    return [f"under {_km(edges[0])} km", *inner, f"over {_km(edges[-1])} km"]


def zone_of(distance: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Each cell's zone, 0 nearest; an infinite distance (no training record) falls in the last."""
    return np.searchsorted(np.asarray(check_edges(edges)), np.asarray(distance, dtype="float64"), side="right")


def restrict(ground: TM.Ground, mask: np.ndarray) -> TM.Ground:
    """``ground`` with only the ranked cells under ``mask``: their test ground, touches and sites."""
    mask = np.asarray(mask, dtype=bool)
    keep = mask[ground.touch_cell]
    position = np.cumsum(mask) - 1
    return TM.Ground(
        ranked=ground.ranked[mask],
        cell_ground=ground.cell_ground[mask],
        touch_cell=position[ground.touch_cell[keep]],
        touch_record=ground.touch_record[keep],
        touch_ground=ground.touch_ground[keep],
        site=ground.site,
    )


def _zone(
    values: dict[int, dict[str, np.ndarray]], ground: TM.Ground, mask: np.ndarray, boot_seed: int, draws: int
) -> dict[str, Any]:
    part = restrict(ground, mask)
    names = [s for s in ZONE_SCORES if s in values[boot_seed]]
    by_seed = {
        seed: {s: TM.measures(TM.flags(v[s][mask], seed), part) for s in names} | {TM.CHANCE: TM.chance(part)}
        for seed, v in values.items()
    }
    boot = TM.bootstrap({TM.FOREST: values[boot_seed][TM.FOREST][mask]}, part, boot_seed, draws)
    return {
        "summary": TM.summary(by_seed),
        "per_seed": {str(seed): figures for seed, figures in by_seed.items()},
        "n_sites": boot["n_sites"],
        "bootstrap": boot["pairs"][PAIR],
    }


def zones(
    values: dict[int, dict[str, np.ndarray]], ground: TM.Ground, edges: Sequence[float], boot_seed: int, draws: int
) -> list[dict[str, Any]]:
    """Per zone, nearest first: its cells, its test ground and the figures of :data:`ZONE_SCORES` and chance."""
    distance = -values[boot_seed][TM.NEAREST]
    zone = zone_of(distance, edges)
    bounds = [0.0, *check_edges(edges), math.inf]
    total = float(ground.cell_ground.sum())
    out = []
    for i, label in enumerate(labels(edges)):
        mask = zone == i
        test = float(ground.cell_ground[mask].sum())
        row = {
            "label": label,
            "from_m": bounds[i],
            "to_m": None if math.isinf(bounds[i + 1]) else bounds[i + 1],
            "cells": int(mask.sum()),
            "cells_share": float(mask.mean()) if ground.n else None,
            "test_ground_km2": test / TM.M2_PER_KM2,
            "test_ground_share": test / total if total > 0 else None,
        }
        out.append(row | _zone(values, ground, mask, boot_seed, draws))
    return out


def run(
    scene: TM.Scene,
    seeds: Sequence[int],
    factory: Callable[[int, list[str]], Any],
    bootstrap_seed: int,
    draws: int,
    edges: Sequence[float] = TM.EDGES_M,
) -> dict[str, Any]:
    """The figures of :func:`time_metrics.run` and the zones, ``zoned`` cut at the first edge."""
    edges = check_edges(edges)
    ground, values = TM.evaluate(scene, seeds, factory, bootstrap_seed, edges[0])
    document = TM.document(scene, ground, values, bootstrap_seed, draws)
    return document | {"zone_edges_m": list(edges), "zones": zones(values, ground, edges, bootstrap_seed, draws)}


# --------------------------------------------------------------------------- what is printed


def _share(value: float | None) -> str:
    return "n.a." if value is None else f"{value:.3f}"


def lines(rows: list[dict[str, Any]], boot_seed: int) -> list[str]:
    """Per zone: its cells and ground, the capture within the zone (mean, sd over seeds), forest minus chance."""
    out = ["zones by the cell's distance to the nearest training record; each zone ranked alone, budgets of its cells"]
    for row in rows:
        out.append(
            f"zone {row['label']}: {row['cells']} cells ({_share(row['cells_share'])} of the ranked), test ground "
            f"{row['test_ground_km2']:.3f} km2 ({_share(row['test_ground_share'])} of it), {row['n_sites']} site(s)"
        )
        out.append(_row("  capture in the zone, mean over seeds", [f"{p} %" for p in TM.PERCENTS] + ["mean"]))
        for score, figures in row["summary"].items():
            out.append(_row(f"  {score}", [_num(figures[k]["mean"]) for k in TM.KEYS[:5]]))
            if score != TM.CHANCE:  # chance is the same at every seed
                out.append(_row("    sd over seeds", [_num(figures[k]["sd"]) for k in TM.KEYS[:5]]))
        boot = row["bootstrap"]
        budgets = ", ".join(f"{p} % {_interval(boot[f'capture_{p}'])}" for p in TM.PERCENTS)
        out.append(
            f"  {PAIR}, bootstrap over the zone's sites, seed {boot_seed}, point [2.5 %, 97.5 %]: "
            f"capture mean {_interval(boot['capture_mean'])}; {budgets}"
        )
    return out


def _interval(s: dict[str, Any]) -> str:
    return f"{_num(s['point'])} [{_num(s['low'])}, {_num(s['high'])}]"

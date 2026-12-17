# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The cells the nested search scores: every cell with hazard ground, and a weighted, seeded draw of the rest.

For the nested search (owner, 2026-12-01). Scoring every cell of a country-sized grid in each of a search's trials
would cost minutes per trial on one core; the capture objective needs the ranking of the hazard ground among the
area, not every background cell. So every cell holding hazard ground is kept at weight 1, and ``background`` of the
other cells are drawn with a seeded generator, each weighted by ``n_background / background`` so that an area budget
stays a share of the **whole** area: a budget's count is :func:`landrelease.oof_metrics.budget_count` of the area's
cell count, and a cell is flagged when the weights of the cells ranked before it, its own included, fit inside it.
With every cell kept (``background=None``) the capture is exactly the report's ``positive_area_covered_share``, ties
broken by position as :func:`landrelease.oof_metrics.rank_order` breaks them. The pilot compares the two once.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from landrelease import oof_metrics

#: Slack on the cumulative weight, so that a sum of float weights does not miss a budget by a rounding error.
EPSILON = 1e-9


@dataclasses.dataclass(frozen=True)
class CellSample:
    """Cells (positions in the grid, ascending), their group, weight and hazard ground; the area's cell count."""

    cell: np.ndarray
    group: np.ndarray
    weight: np.ndarray
    ground: np.ndarray
    n_area: float

    def subset(self, keep: np.ndarray) -> CellSample:
        """The cells of ``keep``; the area shrinks by the weight of those left out."""
        keep = np.asarray(keep, dtype=bool)
        return CellSample(
            self.cell[keep],
            self.group[keep],
            self.weight[keep],
            self.ground[keep],
            float(self.weight[keep].sum()),
        )


def draw(
    cells: np.ndarray, ground: np.ndarray, groups: np.ndarray, background: int | None, seed: Sequence[int]
) -> CellSample:
    """Every cell of ``cells`` with ground, and ``background`` of the others drawn under ``SeedSequence(seed)``."""
    cells, ground, groups = np.asarray(cells), np.asarray(ground, dtype="float64"), np.asarray(groups)
    has_ground = ground > 0
    rest = np.flatnonzero(~has_ground)
    weight = np.ones(len(cells))
    keep = np.ones(len(cells), dtype=bool)
    if background is not None and 0 < background < len(rest):
        rng = np.random.default_rng(np.random.SeedSequence(list(seed)))
        chosen = rng.choice(rest, size=int(background), replace=False)
        keep[rest] = False
        keep[chosen] = True
        weight[chosen] = len(rest) / int(background)
    order = np.argsort(cells[keep], kind="stable")
    return CellSample(
        cells[keep][order],
        groups[keep][order],
        weight[keep][order],
        ground[keep][order],
        float(len(cells)),
    )


def capture(score: np.ndarray, sample: CellSample, budgets: Sequence[float] = oof_metrics.BUDGETS) -> list:
    """Per area budget, the share of the sample's hazard ground under the flagged cells; ``None`` without ground."""
    score = np.asarray(score, dtype="float64")
    total = float(sample.ground.sum())
    if total <= 0:
        return [None] * len(budgets)
    order = oof_metrics.rank_order(score)
    cumulative = np.cumsum(sample.weight[order])
    ground = sample.ground[order]
    n = round(sample.n_area)
    out = []
    for budget in budgets:
        k = oof_metrics.budget_count(budget, n)
        out.append(float(ground[cumulative <= k + EPSILON].sum()) / total)
    return out


def flagged(score: np.ndarray, sample: CellSample, budget: float) -> np.ndarray:
    """Per cell of ``sample``, whether ``budget`` flags it, as :func:`capture` counts: in rank order, the weights up to
    and including the cell's fit inside the budget's count; an unscored cell is never flagged."""
    order = oof_metrics.rank_order(np.asarray(score, dtype="float64"))
    k = oof_metrics.budget_count(budget, round(sample.n_area))
    out = np.zeros(len(sample.cell), dtype=bool)
    out[order[np.cumsum(sample.weight[order]) <= k + EPSILON]] = True
    return out


def tenths(score: np.ndarray, sample: CellSample) -> np.ndarray:
    """Per cell, the tenth (0 = the highest scores) of the area's ranking its cumulative weight ends in; -1 unscored.

    A cell's weight counts whole in the tenth where it ends: a background cell stands for about ``n_area / n`` cells.
    """
    order = oof_metrics.rank_order(np.asarray(score, dtype="float64"))
    end = np.cumsum(sample.weight[order]) / float(sample.n_area)
    out = np.full(len(sample.cell), -1, dtype=np.int64)
    out[order] = np.clip(np.ceil(end * 10 - EPSILON).astype(np.int64) - 1, 0, 9)
    return out


def objective(captures: Sequence[float | None]) -> float | None:
    """The mean capture over the budgets: the search's objective; ``None`` when there is no ground."""
    if any(c is None for c in captures):
        return None
    return float(np.mean(captures))

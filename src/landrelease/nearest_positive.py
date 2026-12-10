# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The baseline ``nearest_positive`` (owner, 2026-12-09): a cell scored by its distance to the nearest positive
hazard record the model of its fold was allowed to see; nearer ranks higher.

**What it may see.** A stand-in model (:class:`NearestPositive`) is fitted, like any model, on a fold's training rows
only: its records are those the positive training rows were drawn from (each positive sample names its record,
``sampling.RECORDS_COL``). A record of the held-out fold, or one sharing a cross-validation group with a held-out row,
therefore never enters; scoring a held-out row whose record or group it was fitted on raises :class:`LeakError`.

**To the polygons, not the points.** The distance is from the cell's centre (or the sample point) to the record's
polygon, zero inside it. The sampled points stand for the polygons at two per record whatever their size, so a
distance to them would depend on where the sampler happened to draw, and the measures this baseline is read against
(capture, sites found) are measured on the polygons' ground.

**Ties and reach.** There is no cut-off: every cell has a nearest training record, however far. Equal distances are
broken per seed by the same seeded permutation as the population baseline's (``baselines.population_score``). A fold
whose training half holds no positive record gives every cell an infinite distance and a score of 0.

Pure, apart from :func:`record_geometries`, which reads the run's hazard layer.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import pandas as pd
import shapely

from landrelease import io, records
from landrelease.config import Config

NAME = "nearest_positive"
#: The column the stand-in reads: each row's position in the training table, so it can look up its records.
ROW_COLUMN = "_row"
#: The scale of the score at the samples, ``1 / (1 + d / SCALE_M)``: any decreasing function gives the same AUCs.
SCALE_M = 1000.0


class LeakError(ValueError):
    """A held-out record or group would have been used: the baseline would have seen what it is tested on."""


def record_geometries(cfg: Config, crs: object) -> dict[str, shapely.Geometry]:
    """Each record id of the run's hazard layer and its geometry in ``crs``; rows sharing an id are joined."""
    raw = io.read_vec(cfg.path("hazards"), crs=str(crs), assume_crs=cfg.declared_crs("hazards"))
    ids = records.record_ids(raw)
    frame = pd.DataFrame({"id": ids, "geometry": raw.geometry.to_numpy()})
    out = {}
    for record, part in frame.groupby("id", sort=True):
        geoms = [g for g in part["geometry"] if g is not None and not g.is_empty]
        if geoms:
            out[str(record)] = geoms[0] if len(geoms) == 1 else shapely.union_all(geoms)
    return out


def distances(x: np.ndarray, y: np.ndarray, geoms: np.ndarray) -> np.ndarray:
    """Per point, the distance (m) to the nearest of ``geoms``; infinite when there is none."""
    x, y = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    out = np.full(len(x), np.inf)
    geoms = np.asarray(geoms, dtype=object)
    if len(geoms) == 0 or len(x) == 0:
        return out
    points = shapely.points(x, y)
    (point_idx, _), found = shapely.STRtree(geoms).query_nearest(points, return_distance=True, all_matches=False)
    out[point_idx] = found
    return out


def _keys(value: object) -> Sequence[str]:
    """A row's record keys: a list or an array as read back from parquet; none for a missing value."""
    return () if value is None else list(value)


def score_of(distance: np.ndarray) -> np.ndarray:
    """A score in [0, 1], 1 inside a record, falling with the distance; 0 at an infinite distance."""
    distance = np.asarray(distance, dtype="float64")
    return np.where(np.isinf(distance), 0.0, 1.0 / (1.0 + distance / SCALE_M))


@dataclasses.dataclass(frozen=True)
class Table:
    """The training table as the stand-in sees it: each row's point, record keys and group; the records' polygons."""

    x: np.ndarray
    y: np.ndarray
    keys: Sequence[Sequence[str]]
    groups: np.ndarray
    geoms: dict[str, shapely.Geometry]


class NearestPositive:
    """The stand-in model: fitted on training rows, it keeps their positive records and scores by the distance."""

    requires_coords = False
    estimator = None

    def __init__(self, table: Table) -> None:
        self.table = table
        self.used: frozenset[str] = frozenset()
        self.groups: frozenset[int] = frozenset()
        self._geoms = np.zeros(0, dtype=object)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> NearestPositive:
        rows = X[ROW_COLUMN].to_numpy(dtype=np.int64)[np.asarray(y) == 1]
        used = sorted({str(k) for r in rows for k in _keys(self.table.keys[r])})
        missing = [k for k in used if k not in self.table.geoms]
        if missing:
            raise ValueError(f"{len(missing)} training record(s) have no geometry in the hazard layer")
        self.used = frozenset(used)
        self.groups = frozenset(int(g) for g in np.asarray(self.table.groups)[rows])
        self._geoms = np.array([self.table.geoms[k] for k in used], dtype=object)
        return self

    def distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Per point, the distance to the nearest record this model was fitted on."""
        return distances(x, y, self._geoms)

    def positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        rows = X[ROW_COLUMN].to_numpy(dtype=np.int64)
        self.require_unseen(rows)
        return score_of(self.distance(self.table.x[rows], self.table.y[rows]))

    def require_unseen(self, rows: np.ndarray) -> None:
        """Refuse held-out rows whose record or group this model was fitted on."""
        held = {str(k) for r in rows for k in _keys(self.table.keys[r])}
        leaked = held & self.used
        if leaked:
            raise LeakError(f"{len(leaked)} held-out record(s) are among the training records of nearest_positive")
        shared = {int(g) for g in np.asarray(self.table.groups)[rows]} & self.groups
        if shared:
            raise LeakError(f"held-out rows of {len(shared)} group(s) share a group with the training records")

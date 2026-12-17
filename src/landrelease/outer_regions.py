# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The outer split of the nested search: whole regions held out, never a cross-validation group cut.

The nested search (owner, 2026-12-01): the outer folds hold out regions, so the search measures how parameters carry
over to ground the models never saw, not how they fill gaps inside a known area. A region is a grid square of ``km``
kilometres, anchored at the lower-left corner of the training rows. Each cross-validation group goes whole to the
region holding most of its rows (a tie: the lower region), so a group, and the hazard records that join its blocks,
stays on one side of every split. The outer folds are the regions in a seeded order, each to the fold with the fewest
rows so far (:func:`landrelease.folds.seeded_group_folds`); ``scripts/region_counts.py`` gave the owner the counts of
the same assignment.

A cell, and the hazard ground of a group, follow their group's fold. Ground no sampled record covers, and any group
the split does not know, have no fold (:data:`NO_FOLD`).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from landrelease import folds

#: One region id per (column, row) of grid squares.
GRID_STRIDE = 1_000_000
#: The fold of a group the split does not hold, and of the unsampled ground.
NO_FOLD = -1


def grid_regions(x: np.ndarray, y: np.ndarray, km: float, anchor: tuple[float, float] | None = None) -> np.ndarray:
    """The grid square of each point, squares of ``km`` kilometres from ``anchor`` (default: the lower-left corner)."""
    x, y = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    x0, y0 = (float(x.min()), float(y.min())) if anchor is None else anchor
    step = float(km) * 1000.0
    return np.floor((x - x0) / step).astype(np.int64) * GRID_STRIDE + np.floor((y - y0) / step).astype(np.int64)


def group_regions(groups: np.ndarray, region: np.ndarray) -> tuple[pd.Series, int]:
    """Each group's region (most rows; a tie: the lower region) and the number of groups whose rows span regions."""
    pairs = pd.DataFrame({"group": np.asarray(groups), "region": np.asarray(region)})
    split = int((pairs.groupby("group")["region"].nunique() > 1).sum())
    counts = pairs.groupby(["group", "region"]).size().reset_index(name="n")
    counts = counts.sort_values(["group", "n", "region"], ascending=[True, False, True])
    return counts.drop_duplicates("group").set_index("group")["region"], split


@dataclasses.dataclass(frozen=True, eq=False)
class OuterSplit:
    """Regions of ``km`` kilometres in ``n_folds`` outer folds (seed ``seed``): each group's region and fold."""

    km: float
    n_folds: int
    seed: int
    region_of_group: pd.Series
    fold_of_group: pd.Series
    n_split_groups: int

    @classmethod
    def build(cls, x: np.ndarray, y: np.ndarray, groups: np.ndarray, km: float, n_folds: int, seed: int) -> OuterSplit:
        """The split of the training rows at ``(x, y)`` with their cross-validation ``groups``."""
        groups = np.asarray(groups)
        region_of_group, n_split = group_regions(groups, grid_regions(x, y, km))
        if region_of_group.nunique() < n_folds:
            raise ValueError(f"{region_of_group.nunique()} region(s) of {km:g} km cannot make {n_folds} outer folds")
        per_row = pd.Series(groups).map(region_of_group).to_numpy()
        fold = folds.seeded_group_folds(per_row, n_folds, seed)
        fold_of_group = pd.Series(fold, index=groups).groupby(level=0).first().astype(np.int64)
        return cls(float(km), int(n_folds), int(seed), region_of_group, fold_of_group, n_split)

    @property
    def n_regions(self) -> int:
        return int(self.region_of_group.nunique())

    def fold_of(self, groups: np.ndarray) -> np.ndarray:
        """The outer fold of each of ``groups``; :data:`NO_FOLD` for the unsampled ground and unknown groups."""
        mapped = pd.Series(np.asarray(groups)).map(self.fold_of_group)
        return mapped.fillna(NO_FOLD).to_numpy(dtype=np.int64)

    def largest_group_fold(self, groups: np.ndarray) -> int:
        """The fold holding the group with the most of ``groups``' rows (a tie: the lower group)."""
        sizes = pd.Series(np.asarray(groups)).value_counts()
        largest = int(sizes.index[sizes.to_numpy() == sizes.max()].min())
        return int(self.fold_of(np.array([largest]))[0])

    def frame(self) -> pd.DataFrame:
        """One row per group: ``group``, ``region``, ``fold``."""
        return pd.DataFrame(
            {
                "group": self.fold_of_group.index.to_numpy(dtype=np.int64),
                "region": self.region_of_group.reindex(self.fold_of_group.index).to_numpy(dtype=np.int64),
                "fold": self.fold_of_group.to_numpy(dtype=np.int64),
            }
        )

    def write(self, path: Path) -> None:
        """The split as parquet, its settings in the file's metadata."""
        meta = {"km": self.km, "n_folds": self.n_folds, "seed": self.seed, "n_split_groups": self.n_split_groups}
        frame = self.frame()
        frame.attrs["outer_split"] = json.dumps(meta)
        frame.to_parquet(path, index=False)

    @classmethod
    def read(cls, path: Path) -> OuterSplit:
        frame = pd.read_parquet(path)
        meta = json.loads(frame.attrs["outer_split"])
        index = frame["group"].to_numpy(dtype=np.int64)
        return cls(
            float(meta["km"]),
            int(meta["n_folds"]),
            int(meta["seed"]),
            pd.Series(frame["region"].to_numpy(dtype=np.int64), index=index),
            pd.Series(frame["fold"].to_numpy(dtype=np.int64), index=index),
            int(meta["n_split_groups"]),
        )

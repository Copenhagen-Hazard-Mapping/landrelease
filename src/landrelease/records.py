# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Which hazard records a sampled point belongs to - the key cross-validation groups on.

Blocks alone let two points drawn from one record, or from two records on shared ground, fall on
both sides of a split. Grouping on the record as well needs each point to name its records, and
this module answers that question for a point and a hazard layer: by the record's own id, by the
nearest record, or by the records a point falls inside. A point may belong to several records -
a tie in distance, or overlapping polygons - so every answer is a list, in layer order.

The keys then become cross-validation groups: the connected components over blocks and records,
a block linked to every record it holds a point of and two records linked where their polygons
overlap. A group too large to fold is refused, never capped - a cap would split shared ground
across a split, which is the leak the grouping closes.

Pure functions over geometries, arrays and a hazard frame: no config, no I/O. Deliberately **not**
here: which points are keyed at all - a sampling decision, in :mod:`landrelease.sampling` - and
where the groups are computed and checked, which is :mod:`landrelease.pipeline`'s job.
"""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

#: Column of the hazard layer holding each record's id, as the merged layer writes it.
RECORD_ID_COL = "source_id"

#: The largest share of the rows one cross-validation group may hold. Above it the split is
#: refused: with five folds a group of more than a tenth of the rows makes one fold's test half
#: largely one piece of ground.
MAX_GROUP_SHARE = 0.10


def record_ids(hazards: gpd.GeoDataFrame) -> np.ndarray:
    """The id of every hazard row, as strings: ``source_id`` where the layer has it.

    A layer without the column is keyed by row position as read (``"0"``, ``"1"``, ...), so a
    synthetic or foreign layer still groups by record. A column holding a null is refused: a
    null would key nothing, and the points of that record could then fall on both sides of a
    split without anything saying so.
    """
    if RECORD_ID_COL not in hazards.columns:
        return np.array([str(i) for i in range(len(hazards))], dtype=object)
    ids = hazards[RECORD_ID_COL]
    n_null = int(ids.isna().sum())
    if n_null:
        raise ValueError(
            f"{n_null} of {len(hazards)} hazard record(s) have no {RECORD_ID_COL!r}, so their sample "
            f"points could not be kept in one cross-validation fold. Fill {RECORD_ID_COL!r} on every "
            "record, or drop the column to key the layer by row position instead."
        )
    return ids.astype(str).to_numpy(dtype=object)


def nearest_records(points: np.ndarray, hazards: gpd.GeoDataFrame) -> list[list[str]]:
    """Per point, the id of the nearest hazard record - every record at that same distance kept.

    Dropping a tie would leave a record the point sits beside free to fall in another fold. An
    empty layer gives every point an empty list.
    """
    keys: list[list[str]] = [[] for _ in range(len(points))]
    if len(hazards) == 0 or len(points) == 0:
        return keys
    ids = record_ids(hazards)
    tree = shapely.STRtree(hazards.geometry.to_numpy())
    point_idx, record_idx = tree.query_nearest(points, all_matches=True)
    for p, r in sorted(zip(point_idx.tolist(), record_idx.tolist())):
        keys[p].append(ids[r])
    return keys


def containing_records(points: np.ndarray, hazards: gpd.GeoDataFrame) -> list[list[str]]:
    """Per point, the ids of every hazard record whose polygon covers it, in layer order."""
    keys: list[list[str]] = [[] for _ in range(len(points))]
    if len(hazards) == 0 or len(points) == 0:
        return keys
    ids = record_ids(hazards)
    tree = shapely.STRtree(hazards.geometry.to_numpy())
    point_idx, record_idx = tree.query(points, predicate="covered_by")
    for p, r in sorted(zip(point_idx.tolist(), record_idx.tolist())):
        keys[p].append(ids[r])
    return keys


def overlapping_record_pairs(hazards: gpd.GeoDataFrame) -> list[tuple[str, str]]:
    """Every pair of records whose polygons overlap with positive area, as ids in layer order.

    Positive area is the rule :func:`landrelease.areal.is_hit` applies to cells: two polygons
    sharing only an edge or a corner have no ground in common and are not linked. Geometries are
    repaired before the area is taken, so an invalid polygon cannot fake or hide an overlap.
    """
    if len(hazards) < 2:
        return []
    ids = record_ids(hazards)
    geoms = shapely.make_valid(hazards.geometry.to_numpy())
    left, right = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    ordered = left < right
    left, right = left[ordered], right[ordered]
    shared = shapely.area(shapely.intersection(geoms[left], geoms[right])) > 0.0
    return sorted((ids[a], ids[b]) for a, b in zip(left[shared].tolist(), right[shared].tolist()))


def record_groups(
    blocks: np.ndarray, point_records: Sequence[Sequence[str]], overlaps: Sequence[tuple[str, str]]
) -> np.ndarray:
    """Cross-validation group per row: connected components over blocks and records.

    A row's block is linked to every record in its ``point_records`` entry; each pair in
    ``overlaps`` links two records. Records reached only through ``overlaps`` - a record holding no
    point - still join the blocks on either side. Groups are numbered ``0..n-1`` in the order of
    each group's smallest block id, so rows without any record keep exactly their block's number.
    """
    blocks = np.asarray(blocks)
    block_ids, block_of_row = np.unique(blocks, return_inverse=True)
    record_node: dict[str, int] = {}
    heads: list[int] = []
    tails: list[int] = []
    for row, keys in enumerate(point_records):
        for record in keys:
            heads.append(int(block_of_row[row]))
            tails.append(len(block_ids) + record_node.setdefault(str(record), len(record_node)))
    for a, b in overlaps:
        heads.append(len(block_ids) + record_node.setdefault(str(a), len(record_node)))
        tails.append(len(block_ids) + record_node.setdefault(str(b), len(record_node)))
    n_nodes = len(block_ids) + len(record_node)
    graph = coo_matrix((np.ones(len(heads)), (heads, tails)), shape=(n_nodes, n_nodes))
    _, component = connected_components(graph, directed=False)
    smallest = pd.Series(block_ids).groupby(component[: len(block_ids)]).transform("min").to_numpy()
    _, group_of_block = np.unique(smallest, return_inverse=True)
    return group_of_block[block_of_row]


def refuse_oversized_groups(groups: np.ndarray, max_share: float = MAX_GROUP_SHARE) -> None:
    """Raise when the largest group holds more than ``max_share`` of the rows; exactly at it passes.

    Refused, not capped: capping would split the group, and so put records on shared ground on both
    sides of a split.
    """
    groups = np.asarray(groups)
    if len(groups) == 0:
        return
    values, counts = np.unique(groups, return_counts=True)
    largest = int(np.argmax(counts))
    limit = max_share * len(groups)
    if counts[largest] <= limit:
        return
    raise ValueError(
        f"cross-validation group {values[largest]} holds {counts[largest]} of {len(groups)} rows "
        f"({100 * counts[largest] / len(groups):.1f} %), above the limit of {int(limit)} rows "
        f"({max_share:.0%} of the rows). Its blocks are joined by hazard records that overlap one "
        "another, so it cannot be split without putting shared ground on both sides of a fold. "
        "Check the hazard layer for duplicated or chained overlapping records in that area and "
        "resolve them before sampling."
    )

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Hazard spacing and the evaluation block size it implies.

How far apart the hazard polygons are (:func:`centroid_spread`, over unique centroids) and the
``evaluation.block_size_m`` that spacing supports (:func:`recommend_block_size`, with the sentence
that justifies it). ``check`` reports both. What it deliberately does not do: read a layer, add a
finding or change a config - the caller decides what to say about the numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree

#: Two hazard centroids are the same place when they agree to this many metres.
#:
#: Exact float equality would miss a re-digitised copy sitting a few decimetres away, and a
#: larger tolerance would merge genuine neighbours in a dense urban corpus. One metre is far
#: below any spacing that matters for a block size and far above the noise in a re-import.
CENTROID_ROUNDING_M = 1.0


@dataclass(frozen=True)
class CentroidSpread:
    """How far apart the hazard polygons are, and how many of them are in the same place."""

    n_polygons: int
    n_unique: int
    #: Polygons that share a rounded centroid with at least one other polygon.
    n_duplicated: int
    median_m: float | None
    p90_m: float | None
    max_m: float | None


def centroid_spread(geometries: gpd.GeoSeries) -> CentroidSpread:
    """Nearest-neighbour distances between hazard polygons, over **unique** centroids.

    Distances are computed on the whole layer - there is no sampling. Measured before that was
    decided: centroids plus the tree cost about 3 ms for 5 000 polygons and under a second for
    500 000, less than reading the layer. If that ever stops being true, measure again before
    adding a cap.

    **Duplicates are collapsed first, and that is not a tidying step.** Some exports carry
    repeated records until deduplication on record id lands; two records of the same ground sit
    at distance zero, and enough of them drag the 90th percentile to the floor - which would
    recommend a block size far smaller than the data supports, with nothing on screen to say
    why. The count of duplicated polygons is returned so the caller can report it.
    """
    n = len(geometries)
    if n == 0:
        return CentroidSpread(0, 0, 0, None, None, None)

    centroids = geometries.centroid
    coords = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
    rounded = np.round(coords / CENTROID_ROUNDING_M) * CENTROID_ROUNDING_M
    unique, counts = np.unique(rounded, axis=0, return_counts=True)
    n_duplicated = int(counts[counts > 1].sum())

    if len(unique) < 2:
        return CentroidSpread(n, len(unique), n_duplicated, None, None, None)

    tree = cKDTree(unique)
    # k=2: the first neighbour of a point is itself, at distance zero.
    distances = tree.query(unique, k=2)[0][:, 1]
    return CentroidSpread(
        n_polygons=n,
        n_unique=len(unique),
        n_duplicated=n_duplicated,
        median_m=float(np.median(distances)),
        p90_m=float(np.percentile(distances, 90)),
        max_m=float(distances.max()),
    )


#: Recommendations are rounded to this, and never fall below it.
#:
#: The number goes into a config and gets defended to a partner: a reader can stand behind
#: "2000 m" and cannot stand behind "1 843.7 m", and the precision would imply a confidence the
#: proxy below does not support. The floor exists because under half a kilometre a block stops
#: being a spatial control and starts being noise.
BLOCK_SIZE_STEP_M = 500.0

#: Stated wherever the recommendation appears. The number is defensible; it is not a measurement
#: of what it is standing in for, and a reader who quotes it as one will be wrong.
BLOCK_SIZE_CAVEAT = (
    "nearest-neighbour distance is a proxy for label clustering, not a measurement of spatial "
    "autocorrelation - the appropriate basis is the autocorrelation range of the features "
    "themselves (Roberts et al. 2017)"
)


@dataclass(frozen=True)
class BlockSizeAdvice:
    """A recommended ``block_size_m`` and the sentence that justifies it.

    Returned together on purpose: a caller cannot print the number without the reasoning, and
    a number without its reasoning is the thing this phase exists to stop producing.
    """

    value_m: float
    rule: str


def recommend_block_size(p90_m: float) -> BlockSizeAdvice:
    """The block size the hazard spacing implies: p90 rounded up, floored at 500 m.

    Spatially blocked cross-validation exists so that correlated neighbours cannot straddle a
    fold. A block smaller than the scale at which hazards cluster puts a polygon in one fold and
    its near neighbour in another, the model is scored on ground it effectively saw, and the
    number that comes out is too good. At the 90th percentile a block holds a hazard together
    with its nearest neighbour for nine records in ten; the median would leave half the corpus
    split, and the maximum would be set by a single outlier in empty ground.

    No upper bound is imposed. A large recommendation may leave fewer blocks than
    ``evaluation.n_splits``, which is a real tension for the reader to resolve - shrinking the
    recommendation to hide it would be answering a different question than the one asked.
    """
    step = BLOCK_SIZE_STEP_M
    value = max(step, float(np.ceil(p90_m / step) * step))
    rule = f"the 90th percentile nearest-neighbour distance is {p90_m:,.0f} m, rounded up to the next {step:,.0f} m"
    if value == step and p90_m < step:
        rule += f" and floored at {step:,.0f} m"
    return BlockSizeAdvice(value, rule)

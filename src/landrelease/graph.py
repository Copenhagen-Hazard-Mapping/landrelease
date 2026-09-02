# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Location-based graph construction (reference paper, section 5).

The paper turns the sample points into a graph with the QGIS "Distance Matrix" tool: every
point is connected to its five nearest neighbours, and the edge carries the distance between
the two points. This module reproduces that with a KD-tree and exposes the normalised
adjacency matrix a graph convolution consumes.

Edge weighting deserves a note. The paper states that the edge weight "corresponds to the
distance between two location points", but feeding a raw distance to a convolution makes
*farther* neighbours contribute *more*, which inverts the spatial prior the graph is there to
express. We therefore default to an inverse-distance weight, ``1 / (1 + d / scale)``, which is
monotonically decreasing in distance and bounded in ``(0, 1]``; ``weight="raw"`` reproduces the
literal reading and ``weight="none"`` gives the unweighted graph the paper calls "GNN"
(as opposed to "GNN with weights").
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

WEIGHT_MODES = ("inverse", "none", "raw")


def knn_edges(coords: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Directed edges from each point to its ``k`` nearest neighbours.

    Returns ``(edge_index, distances)`` where ``edge_index`` has shape ``(2, E)`` with the
    source node in row 0 and the target in row 1, matching the paper's description of the
    tuple handed to the model. Self-loops are excluded here and added back during
    normalisation.
    """
    coords = np.asarray(coords, dtype="float64")
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (n, 2), got {coords.shape}")
    n = len(coords)
    if n < 2 or k < 1:
        return np.zeros((2, 0), dtype=np.int64), np.zeros(0, dtype="float64")

    k_eff = min(k, n - 1)
    tree = cKDTree(coords)
    # k+1 because the first hit of a point is always itself (distance 0).
    dist, idx = tree.query(coords, k=k_eff + 1)
    dist = np.atleast_2d(dist)
    idx = np.atleast_2d(idx)

    sources = np.repeat(np.arange(n, dtype=np.int64), k_eff + 1)
    targets = idx.reshape(-1).astype(np.int64)
    distances = dist.reshape(-1).astype("float64")

    # Drop self-hits. Coincident points can make the self-hit land elsewhere in the row, so
    # filter on identity rather than on column position.
    keep = sources != targets
    return np.vstack([sources[keep], targets[keep]]), distances[keep]


def edge_weights(distances: np.ndarray, mode: str = "inverse", scale_m: float = 500.0) -> np.ndarray:
    """Convert edge distances into non-negative convolution weights."""
    distances = np.asarray(distances, dtype="float64")
    if mode == "none":
        return np.ones_like(distances)
    if mode == "raw":
        return distances.copy()
    if mode == "inverse":
        if scale_m <= 0:
            raise ValueError("scale_m must be > 0")
        return 1.0 / (1.0 + distances / scale_m)
    raise ValueError(f"unknown weight mode {mode!r}; expected one of {WEIGHT_MODES}")


def normalized_adjacency(
    edge_index: np.ndarray,
    weights: np.ndarray,
    n_nodes: int,
    add_self_loops: bool = True,
) -> sp.csr_matrix:
    """Symmetric normalised adjacency ``D^-1/2 (A + I) D^-1/2`` (Kipf & Welling).

    The k-nearest-neighbour relation is not symmetric - B can be among A's five nearest
    neighbours without the converse holding - so the matrix is symmetrised with an elementwise
    maximum before normalisation, which keeps the strongest evidence for each pair.
    """
    if n_nodes <= 0:
        return sp.csr_matrix((0, 0))
    edge_index = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    weights = np.asarray(weights, dtype="float64").reshape(-1)
    if edge_index.shape[1] != len(weights):
        raise ValueError("edge_index and weights disagree on the number of edges")

    if edge_index.shape[1]:
        adj = sp.coo_matrix((weights, (edge_index[0], edge_index[1])), shape=(n_nodes, n_nodes)).tocsr()
        adj = adj.maximum(adj.T)
    else:
        adj = sp.csr_matrix((n_nodes, n_nodes))

    if add_self_loops:
        # Self-loops carry weight 1 so a node always keeps a share of its own representation,
        # even when its edge weights are tiny (isolated points in a sparse region).
        adj = adj + sp.identity(n_nodes, format="csr")

    degree = np.asarray(adj.sum(axis=1)).reshape(-1)
    with np.errstate(divide="ignore"):
        d_inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0)
    scale = sp.diags(d_inv_sqrt)
    return (scale @ adj @ scale).tocsr()


def build_adjacency(
    coords: np.ndarray,
    k: int = 5,
    weight: str = "inverse",
    weight_scale_m: float = 500.0,
) -> sp.csr_matrix:
    """Convenience wrapper: coordinates in, normalised adjacency out."""
    edge_index, distances = knn_edges(coords, k=k)
    return normalized_adjacency(edge_index, edge_weights(distances, weight, weight_scale_m), len(coords))

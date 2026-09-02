# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pytest

from landrelease.graph import build_adjacency, edge_weights, knn_edges, normalized_adjacency


def test_knn_edges_has_k_neighbours_and_no_self_loops():
    rng = np.random.default_rng(0)
    coords = rng.uniform(0, 1000, size=(40, 2))
    edge_index, dist = knn_edges(coords, k=5)
    assert edge_index.shape == (2, 40 * 5)
    assert len(dist) == edge_index.shape[1]
    assert (edge_index[0] != edge_index[1]).all()
    assert (dist > 0).all()
    assert np.bincount(edge_index[0], minlength=40).tolist() == [5] * 40


def test_knn_edges_finds_the_true_nearest_neighbour():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [100.0, 0.0]])
    edge_index, _ = knn_edges(coords, k=1)
    pairs = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    assert (0, 1) in pairs and (1, 0) in pairs
    assert (0, 2) not in pairs


def test_knn_edges_degenerate_inputs():
    assert knn_edges(np.zeros((1, 2)), k=5)[0].shape == (2, 0)
    with pytest.raises(ValueError):
        knn_edges(np.zeros((5, 3)), k=2)


def test_knn_edges_handles_coincident_points():
    coords = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [10.0, 0.0]])
    edge_index, _ = knn_edges(coords, k=2)
    assert (edge_index[0] != edge_index[1]).all()


def test_edge_weight_modes():
    d = np.array([0.0, 500.0, 5000.0])
    assert np.allclose(edge_weights(d, "none"), 1.0)
    assert np.allclose(edge_weights(d, "raw"), d)
    inv = edge_weights(d, "inverse", scale_m=500.0)
    # bounded in (0, 1] and strictly decreasing in distance
    assert inv[0] == 1.0 and (np.diff(inv) < 0).all() and (inv > 0).all()
    with pytest.raises(ValueError):
        edge_weights(d, "nonsense")


def test_normalized_adjacency_is_symmetric_with_unit_spectral_radius():
    rng = np.random.default_rng(1)
    coords = rng.uniform(0, 1000, size=(60, 2))
    A = build_adjacency(coords, k=5).toarray()
    assert np.allclose(A, A.T, atol=1e-12)
    eig = np.linalg.eigvalsh(A)
    # D^-1/2 (A+I) D^-1/2 has its spectrum inside [-1, 1], with 1 attained
    assert eig.max() == pytest.approx(1.0, abs=1e-8)
    assert eig.min() >= -1.0 - 1e-8


def test_self_loops_keep_isolated_nodes_connected():
    A = normalized_adjacency(np.zeros((2, 0), dtype=np.int64), np.zeros(0), 3).toarray()
    assert np.allclose(A, np.eye(3))


def test_normalized_adjacency_rejects_mismatched_weights():
    with pytest.raises(ValueError):
        normalized_adjacency(np.array([[0], [1]]), np.array([1.0, 2.0]), 2)


def test_normalized_adjacency_matches_the_kipf_welling_formula():
    """D^-1/2 (A + I) D^-1/2, computed independently from the implementation."""
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    edge_index, dist = knn_edges(coords, k=2)
    weights = edge_weights(dist, "inverse", scale_m=1.0)
    implemented = normalized_adjacency(edge_index, weights, len(coords)).toarray()

    A = np.zeros((4, 4))
    for (i, j), w in zip(edge_index.T, weights):
        A[i, j] = max(A[i, j], w)
    A = np.maximum(A, A.T) + np.eye(4)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(A.sum(axis=1)))
    assert np.allclose(implemented, d_inv_sqrt @ A @ d_inv_sqrt)

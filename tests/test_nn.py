# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the hand-written networks.

The important ones are the gradient checks: an analytic backward pass that disagrees with
finite differences produces a model that trains to *something* without ever being correct, and
nothing else in the suite would notice.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_moons
from sklearn.metrics import roc_auc_score

from landrelease.graph import build_adjacency
from landrelease.nn import AdamW, FNNClassifier, GCNClassifier, bce_with_logits, sigmoid


def _jitter(model, seed: int = 5) -> None:
    """Move every parameter off its initial value.

    Biases start at exactly zero, and a dead ReLU row then sits exactly on the kink where the
    derivative is undefined - the analytic gradient says 0 while a central difference says 0.5.
    Perturbing the parameters first keeps the check on differentiable ground.
    """
    rng = np.random.default_rng(seed)
    for p in model._params()[0]:
        p += rng.normal(0.0, 0.3, size=p.shape)


def _max_relative_gradient_error(model, loss_fn, eps: float = 1e-6, per_param: int = 8) -> float:
    params, _ = model._params()
    _, grads = loss_fn()
    rng = np.random.default_rng(0)
    worst = 0.0
    for param, grad in zip(params, grads):
        flat = param.reshape(-1)
        gflat = np.asarray(grad).reshape(-1)
        assert param.shape == np.asarray(grad).shape
        for i in rng.choice(flat.size, size=min(per_param, flat.size), replace=False):
            original = flat[i]
            flat[i] = original + eps
            plus = loss_fn()[0]
            flat[i] = original - eps
            minus = loss_fn()[0]
            flat[i] = original
            numeric = (plus - minus) / (2 * eps)
            worst = max(worst, abs(numeric - gflat[i]) / max(abs(numeric), abs(gflat[i]), 1e-7))
    return worst


# --------------------------------------------------------------------------- primitives


def test_sigmoid_is_stable_at_extremes():
    z = np.array([-1e3, -50.0, 0.0, 50.0, 1e3])
    p = sigmoid(z)
    assert np.isfinite(p).all()
    assert p[0] == pytest.approx(0.0) and p[-1] == pytest.approx(1.0)
    assert p[2] == pytest.approx(0.5)
    assert np.allclose(p, 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700))), atol=1e-12)


def test_bce_matches_the_naive_formula_and_stays_finite():
    z = np.array([-8.0, -1.0, 0.0, 2.0, 9.0])
    y = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
    loss, grad = bce_with_logits(z, y)
    p = sigmoid(z)
    naive = -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()
    assert loss == pytest.approx(naive, rel=1e-10)
    assert np.allclose(grad, (p - y) / len(z))

    huge, _ = bce_with_logits(np.array([1e4, -1e4]), np.array([0.0, 1.0]))
    assert np.isfinite(huge)


def test_bce_sample_weights_are_a_weighted_mean():
    z = np.array([0.5, -0.5, 1.5])
    y = np.array([1.0, 0.0, 1.0])
    w = np.array([1.0, 3.0, 0.0])
    loss, _ = bce_with_logits(z, y, w)
    per = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
    assert loss == pytest.approx(float((per * w).sum() / w.sum()))
    # a zero-weight batch must not divide by zero
    zero_loss, zero_grad = bce_with_logits(z, y, np.zeros(3))
    assert zero_loss == 0.0
    assert np.allclose(zero_grad, 0.0)


def test_adamw_decays_only_the_masked_parameters():
    weight = np.array([1.0])
    bias = np.array([1.0])
    opt = AdamW([weight, bias], lr=0.1, weight_decay=0.5, decay_mask=[True, False])
    opt.step([np.zeros(1), np.zeros(1)])
    # zero gradient: the weight moves by decay alone, the bias does not move at all
    assert weight[0] == pytest.approx(1.0 - 0.1 * 0.5)
    assert bias[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------- gradients


def test_fnn_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 6))
    y = (rng.random(40) > 0.5).astype(float)
    w = rng.random(40) + 0.5
    model = FNNClassifier(hidden=(7, 5), dropout=0.3, class_weight=None)
    model._init(np.random.default_rng(0), X.shape[1])
    _jitter(model)
    assert _max_relative_gradient_error(model, lambda: model.loss_and_grads(X, y, w)) < 1e-5


@pytest.mark.parametrize("layers,residual", [(1, True), (1, False), (2, True), (3, False)])
def test_gcn_gradients_match_finite_differences(layers, residual):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 6))
    y = (rng.random(40) > 0.5).astype(float)
    A = build_adjacency(rng.uniform(0, 1000, size=(40, 2)), k=5)
    model = GCNClassifier(
        hidden_pre=(8, 4), gcn_hidden=6, gcn_layers=layers, hidden_post=(4,), residual=residual, class_weight=None
    )
    model._init(np.random.default_rng(3), X.shape[1])
    _jitter(model)
    assert _max_relative_gradient_error(model, lambda: model.loss_and_grads(X, y, A, None)) < 1e-4


# --------------------------------------------------------------------------- learning


def test_fnn_learns_a_non_linear_boundary():
    X, y = make_moons(n_samples=600, noise=0.2, random_state=0)
    model = FNNClassifier(hidden=(32, 16), dropout=0.0, lr=5e-3, epochs=200, patience=30, random_state=0).fit(X, y)
    auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
    assert auc > 0.95, f"a two-layer MLP should separate moons, got AUC {auc:.3f}"
    assert model.n_epochs_ <= 200


def test_gcn_beats_a_graph_blind_model_when_the_signal_is_spatial():
    """The label follows a smooth spatial field that each node only sees through heavy noise.

    A per-node model can do little better than the noise allows; aggregating five neighbours
    recovers the field. This is exactly the effect the paper reports for GNN over FNN.
    """
    rng = np.random.default_rng(0)
    n = 600
    coords = rng.uniform(0, 3000, size=(n, 2))
    latent = np.sin(coords[:, 0] / 400) + np.cos(coords[:, 1] / 400)
    X = np.column_stack([latent + rng.normal(0, 1.2, size=n), rng.normal(size=(n, 2))])
    y = (latent > 0).astype(int)

    fnn = FNNClassifier(hidden=(32, 16), dropout=0.0, lr=5e-3, epochs=200, patience=30, random_state=0).fit(X, y)
    gcn = GCNClassifier(
        hidden_pre=(32,),
        gcn_hidden=32,
        hidden_post=(16,),
        dropout=0.0,
        lr=5e-3,
        epochs=200,
        patience=30,
        random_state=0,
    ).fit(X, y, coords=coords)

    fnn_auc = roc_auc_score(y, fnn.predict_proba(X)[:, 1])
    gcn_auc = roc_auc_score(y, gcn.predict_proba(X, coords=coords)[:, 1])
    assert gcn_auc > fnn_auc + 0.05, f"GCN {gcn_auc:.3f} did not improve on FNN {fnn_auc:.3f}"


def test_gcn_requires_coordinates():
    X = np.random.default_rng(0).normal(size=(20, 3))
    y = np.arange(20) % 2
    model = GCNClassifier(epochs=2)
    with pytest.raises(ValueError, match="coordinates"):
        model.fit(X, y)
    with pytest.raises(ValueError, match="rows"):
        model.fit(X, y, coords=np.zeros((5, 2)))


def test_predict_proba_rows_sum_to_one():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    y = (X[:, 0] > 0).astype(int)
    model = FNNClassifier(hidden=(8,), epochs=20, patience=5, random_state=0).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (50, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.array_equal(model.predict(X), (proba[:, 1] >= 0.5).astype(int))


def test_early_stopping_restores_the_best_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] + 0.2 * rng.normal(size=200) > 0).astype(int)
    model = FNNClassifier(hidden=(16,), epochs=500, patience=5, random_state=0).fit(X, y)
    assert model.n_epochs_ < 500, "patience should have stopped training early"
    best = max(h["val_accuracy"] for h in model.history_)
    assert model.best_val_accuracy_ == pytest.approx(best)


def test_gcn_forward_matches_an_explicit_hand_computation():
    """Gradient checks prove backward agrees with forward; this pins forward to the right math.

    pre-FNN -> two graph convolutions with skip connections -> post-FNN -> linear head.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 3))
    A = build_adjacency(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]), k=2).toarray()

    for residual in (True, False):
        model = GCNClassifier(
            hidden_pre=(5,),
            gcn_hidden=4,
            gcn_layers=2,
            hidden_post=(3,),
            dropout=0.0,
            residual=residual,
            class_weight=None,
        )
        model._init(np.random.default_rng(1), X.shape[1])
        logits, _ = model._forward(X, A, training=False, rng=None)

        relu = lambda z: np.maximum(z, 0.0)
        H = X
        for layer in model.pre_:
            H = relu(H @ layer.W + layer.b)
        for layer in model.conv_:
            conv = relu(A @ (H @ layer.W) + layer.b)
            H = conv + H if residual else conv
        for layer in model.post_:
            H = relu(H @ layer.W + layer.b)
        assert np.allclose(logits, (H @ model.w_out_ + model.b_out_).reshape(-1))


def test_balanced_class_weights_match_scikit_learn():
    from sklearn.utils.class_weight import compute_sample_weight

    from landrelease.nn import _BaseNet

    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    mine = _BaseNet(50, 0.15, 0, "balanced")._sample_weights(y)
    assert np.allclose(mine, compute_sample_weight("balanced", y))
    assert _BaseNet(50, 0.15, 0, None)._sample_weights(y) is None


def test_fitted_gcn_retains_no_training_labels():
    """Inference aggregates neighbours' *features*; supervision must not travel with them."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] > 0).astype(int)
    coords = rng.uniform(0, 1000, size=(80, 2))
    model = GCNClassifier(hidden_pre=(8,), gcn_hidden=8, hidden_post=(4,), epochs=20, patience=5).fit(
        X, y, coords=coords
    )
    arrays = {k: v for k, v in vars(model).items() if isinstance(v, np.ndarray)}
    assert set(arrays) == {"context_X_", "context_coords_", "w_out_", "b_out_"}
    assert not any(v.shape == y.shape and np.array_equal(v, y) for v in arrays.values())


def test_early_stopping_restores_weights_in_place_so_the_optimiser_stays_valid():
    """`_restore` must write through the arrays AdamW holds, not rebind new ones."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] > 0).astype(int)
    model = FNNClassifier(hidden=(8,), epochs=30, patience=5, random_state=0).fit(X, y)
    params_before = model._params()[0]
    snapshot = model._snapshot()
    params_before[0] += 1.0
    model._restore(snapshot)
    assert params_before[0] is model._params()[0][0], "restore rebound the array instead of writing into it"
    assert np.allclose(model._params()[0][0], snapshot[0])

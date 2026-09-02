# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Neural models for landmine risk (reference paper, section 5), implemented on NumPy.

Two estimators live here:

:class:`FNNClassifier`
    The paper's feedforward network: a stack of ReLU layers with dropout, trained with AdamW
    and stopped early on validation accuracy (patience 50).
:class:`GCNClassifier`
    The paper's graph model: an FNN module that produces initial node representations, two
    graph-convolution layers over the five-nearest-neighbour location graph, a second FNN
    module, and a sigmoid output. Two convolution layers is the paper's choice - stacking more
    over-smooths node representations.

Both are written directly against NumPy rather than a deep-learning framework. The networks
are small (a few thousand parameters over a few thousand nodes), so the framework would buy
nothing but a heavy dependency; and the explicit backward passes are checked against
finite differences in the test suite, which is what keeps hand-written gradients honest.

Inputs are expected to be already imputed and standardised - :mod:`landrelease.models` wraps
these estimators in a preprocessing pipeline that does exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from landrelease.graph import build_adjacency

ArrayList = List[np.ndarray]


# --------------------------------------------------------------------------- primitives


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(z, dtype="float64")
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def bce_with_logits(z: np.ndarray, y: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
    """Mean binary cross-entropy from logits, plus its gradient w.r.t. ``z``.

    Uses the ``max(z, 0) - z*y + log1p(exp(-|z|))`` form, which never exponentiates a large
    positive number and so stays finite for confident predictions.
    """
    z = np.asarray(z, dtype="float64").reshape(-1)
    y = np.asarray(y, dtype="float64").reshape(-1)
    per_sample = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    grad = sigmoid(z) - y
    if weights is not None:
        w = np.asarray(weights, dtype="float64").reshape(-1)
        total = w.sum()
        if total <= 0:
            return 0.0, np.zeros_like(z)
        return float((per_sample * w).sum() / total), (grad * w) / total
    n = max(z.size, 1)
    return float(per_sample.mean()), grad / n


def glorot(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    """Glorot-uniform initialisation, the Keras default the paper's FNN would have used."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, size=(fan_in, fan_out))


class AdamW:
    """Decoupled weight-decay Adam (Loshchilov & Hutter 2017), the paper's optimiser.

    Decay is applied directly to the parameter rather than folded into the gradient, which is
    what makes it *decoupled*; biases are excluded via ``decay_mask``.
    """

    def __init__(
        self,
        params: ArrayList,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        decay_mask: Optional[Sequence[bool]] = None,
    ):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.decay_mask = list(decay_mask) if decay_mask is not None else [True] * len(params)
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: ArrayList) -> None:
        self.t += 1
        bias1 = 1.0 - self.b1**self.t
        bias2 = 1.0 - self.b2**self.t
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * (g * g)
            m_hat = self.m[i] / bias1
            v_hat = self.v[i] / bias2
            if self.weight_decay and self.decay_mask[i]:
                p -= self.lr * self.weight_decay * p
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# --------------------------------------------------------------------------- layers


@dataclass
class Dense:
    W: np.ndarray
    b: np.ndarray


def mlp_forward(
    layers: Sequence[Dense],
    X: np.ndarray,
    dropout: float,
    training: bool,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, list]:
    """ReLU stack with inverted dropout. Returns the activation and a backward cache."""
    cache = []
    A = X
    for layer in layers:
        Z = A @ layer.W + layer.b
        R = np.maximum(Z, 0.0)
        mask = None
        if training and dropout > 0.0:
            assert rng is not None
            mask = (rng.random(R.shape) >= dropout).astype("float64") / (1.0 - dropout)
            R = R * mask
        cache.append((A, Z, mask))
        A = R
    return A, cache


def mlp_backward(layers: Sequence[Dense], cache: list, dA: np.ndarray) -> Tuple[np.ndarray, ArrayList]:
    """Backward pass matching :func:`mlp_forward`; returns ``(dX, [dW0, db0, dW1, db1, ...])``."""
    grads: ArrayList = []
    for layer, (A_prev, Z, mask) in zip(reversed(layers), reversed(cache)):
        if mask is not None:
            dA = dA * mask
        dZ = dA * (Z > 0.0)
        grads.append(dZ.sum(axis=0))  # db
        grads.append(A_prev.T @ dZ)  # dW
        dA = dZ @ layer.W.T
    grads.reverse()  # -> [dW0, db0, dW1, db1, ...]
    return dA, grads


def build_mlp(rng: np.random.Generator, sizes: Sequence[int]) -> List[Dense]:
    """Dense layers connecting consecutive entries of ``sizes``."""
    return [Dense(glorot(rng, a, b), np.zeros(b)) for a, b in pairwise(sizes)]


def mlp_params(layers: Sequence[Dense]) -> Tuple[ArrayList, List[bool]]:
    params: ArrayList = []
    decay: List[bool] = []
    for layer in layers:
        params.extend([layer.W, layer.b])
        decay.extend([True, False])
    return params, decay


# --------------------------------------------------------------------------- estimators


class _BaseNet:
    """Shared training scaffolding: early stopping, class weights, sklearn-ish surface."""

    classes_ = np.array([0, 1])

    def __init__(self, patience: int, validation_fraction: float, random_state: int, class_weight: Optional[str]):
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.class_weight = class_weight
        self.history_: List[dict] = []

    def _split(self, y: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """Stratified train/validation split of the row indices."""
        n = len(y)
        if self.validation_fraction <= 0 or n < 10:
            idx = np.arange(n)
            return idx, idx
        train_idx: List[np.ndarray] = []
        val_idx: List[np.ndarray] = []
        for cls in np.unique(y):
            members = np.flatnonzero(y == cls)
            rng.shuffle(members)
            n_val = max(1, round(len(members) * self.validation_fraction))
            n_val = min(n_val, len(members) - 1) if len(members) > 1 else 0
            val_idx.append(members[:n_val])
            train_idx.append(members[n_val:])
        train = np.concatenate(train_idx)
        val = np.concatenate(val_idx)
        if len(val) == 0 or len(np.unique(y[val])) < 2:
            return np.arange(n), np.arange(n)
        return train, val

    def _sample_weights(self, y: np.ndarray) -> Optional[np.ndarray]:
        """``balanced`` weights, mirroring scikit-learn's ``n / (n_classes * n_c)`` formula."""
        if self.class_weight != "balanced":
            return None
        classes, counts = np.unique(y, return_counts=True)
        weight_of = {c: len(y) / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
        return np.array([weight_of[v] for v in y], dtype="float64")

    @staticmethod
    def _accuracy(logits: np.ndarray, y: np.ndarray) -> float:
        return float(((logits.reshape(-1) >= 0.0).astype(int) == y.reshape(-1)).mean())

    def predict(self, X, **kw) -> np.ndarray:
        return (self.predict_proba(X, **kw)[:, 1] >= 0.5).astype(int)


class FNNClassifier(_BaseNet):
    """Feedforward network with AdamW and early stopping on validation accuracy."""

    def __init__(
        self,
        hidden: Sequence[int] = (64, 32),
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        epochs: int = 400,
        batch_size: int = 64,
        patience: int = 50,
        validation_fraction: float = 0.15,
        class_weight: Optional[str] = "balanced",
        random_state: int = 0,
    ):
        super().__init__(patience, validation_fraction, random_state, class_weight)
        self.hidden = tuple(int(h) for h in hidden)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)

    # -- forward/backward -------------------------------------------------
    def _init(self, rng: np.random.Generator, n_features: int) -> None:
        sizes = [n_features, *self.hidden]
        self.layers_ = build_mlp(rng, sizes)
        self.w_out_ = glorot(rng, sizes[-1], 1)
        self.b_out_ = np.zeros(1)

    def _params(self) -> Tuple[ArrayList, List[bool]]:
        params, decay = mlp_params(self.layers_)
        return params + [self.w_out_, self.b_out_], decay + [True, False]

    def _forward(self, X: np.ndarray, training: bool, rng: Optional[np.random.Generator]) -> Tuple[np.ndarray, tuple]:
        H, cache = mlp_forward(self.layers_, X, self.dropout, training, rng)
        logits = (H @ self.w_out_ + self.b_out_).reshape(-1)
        return logits, (H, cache)

    def _backward(self, cache: tuple, dlogits: np.ndarray) -> ArrayList:
        H, mlp_cache = cache
        dl = dlogits.reshape(-1, 1)
        dw_out = H.T @ dl
        db_out = dl.sum(axis=0)
        dH = dl @ self.w_out_.T
        _, grads = mlp_backward(self.layers_, mlp_cache, dH)
        return grads + [dw_out, db_out]

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[float, ArrayList]:
        """Deterministic (dropout-free) loss and gradients - used by the gradient check."""
        logits, cache = self._forward(X, training=False, rng=None)
        loss, dlogits = bce_with_logits(logits, y, weights)
        return loss, self._backward(cache, dlogits)

    # -- sklearn surface --------------------------------------------------
    def fit(self, X, y, coords=None) -> "FNNClassifier":
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y).astype("float64").reshape(-1)
        rng = np.random.default_rng(self.random_state)
        self._init(rng, X.shape[1])
        params, decay = self._params()
        opt = AdamW(params, lr=self.lr, weight_decay=self.weight_decay, decay_mask=decay)

        weights = self._sample_weights(y)
        train_idx, val_idx = self._split(y, rng)
        best_score, best_state, waited = -np.inf, self._snapshot(), 0
        self.history_ = []

        for epoch in range(self.epochs):
            order = rng.permutation(train_idx)
            batch = self.batch_size if self.batch_size > 0 else len(order)
            for start in range(0, len(order), batch):
                sel = order[start : start + batch]
                logits, cache = self._forward(X[sel], training=True, rng=rng)
                _, dlogits = bce_with_logits(logits, y[sel], None if weights is None else weights[sel])
                opt.step(self._backward(cache, dlogits))

            val_logits, _ = self._forward(X[val_idx], training=False, rng=None)
            score = self._accuracy(val_logits, y[val_idx])
            self.history_.append({"epoch": epoch, "val_accuracy": score})
            if score > best_score:
                best_score, best_state, waited = score, self._snapshot(), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break

        self._restore(best_state)  # early stopping restores the best weights, as Keras does
        self.best_val_accuracy_ = float(best_score)
        self.n_epochs_ = len(self.history_)
        return self

    def predict_proba(self, X, coords=None) -> np.ndarray:
        logits, _ = self._forward(np.asarray(X, dtype="float64"), training=False, rng=None)
        p = sigmoid(logits)
        return np.column_stack([1.0 - p, p])

    def _snapshot(self) -> list:
        return [p.copy() for p in self._params()[0]]

    def _restore(self, state: list) -> None:
        for p, saved in zip(self._params()[0], state):
            p[...] = saved


@dataclass
class GCNLayer:
    W: np.ndarray
    b: np.ndarray
    residual: bool = True


class GCNClassifier(_BaseNet):
    """Graph convolutional classifier over the five-nearest-neighbour location graph.

    The graph is rebuilt at inference time over the union of the training anchors and the
    query points, so a prediction for a new location aggregates the features of the training
    points around it. Training *labels* never enter the forward pass, so this adds spatial
    context without leaking supervision; it is the inductive reading of the paper's
    transductive node-classification setup.
    """

    def __init__(
        self,
        hidden_pre: Sequence[int] = (64,),
        gcn_hidden: int = 64,
        gcn_layers: int = 2,
        hidden_post: Sequence[int] = (32,),
        dropout: float = 0.2,
        lr: float = 5e-3,
        weight_decay: float = 1e-2,
        epochs: int = 400,
        patience: int = 50,
        validation_fraction: float = 0.15,
        class_weight: Optional[str] = "balanced",
        k: int = 5,
        weight: str = "inverse",
        weight_scale_m: float = 500.0,
        residual: bool = True,
        max_context: int = 20_000,
        random_state: int = 0,
    ):
        super().__init__(patience, validation_fraction, random_state, class_weight)
        self.hidden_pre = tuple(int(h) for h in hidden_pre)
        self.gcn_hidden = int(gcn_hidden)
        self.gcn_layers = int(gcn_layers)
        self.hidden_post = tuple(int(h) for h in hidden_post)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.k = int(k)
        self.weight = weight
        self.weight_scale_m = float(weight_scale_m)
        self.residual = bool(residual)
        self.max_context = int(max_context)

    # -- forward/backward -------------------------------------------------
    def _init(self, rng: np.random.Generator, n_features: int) -> None:
        # The pre-module always ends at ``gcn_hidden`` so the convolutions can use residuals.
        pre_sizes = [n_features, *self.hidden_pre, self.gcn_hidden]
        self.pre_ = build_mlp(rng, pre_sizes)
        self.conv_ = [
            GCNLayer(glorot(rng, self.gcn_hidden, self.gcn_hidden), np.zeros(self.gcn_hidden), self.residual)
            for _ in range(self.gcn_layers)
        ]
        post_sizes = [self.gcn_hidden, *self.hidden_post]
        self.post_ = build_mlp(rng, post_sizes)
        self.w_out_ = glorot(rng, post_sizes[-1], 1)
        self.b_out_ = np.zeros(1)

    def _params(self) -> Tuple[ArrayList, List[bool]]:
        params, decay = mlp_params(self.pre_)
        for layer in self.conv_:
            params.extend([layer.W, layer.b])
            decay.extend([True, False])
        post_params, post_decay = mlp_params(self.post_)
        params.extend(post_params)
        decay.extend(post_decay)
        return params + [self.w_out_, self.b_out_], decay + [True, False]

    def _forward(self, X, A_hat, training, rng) -> Tuple[np.ndarray, tuple]:
        H, pre_cache = mlp_forward(self.pre_, X, self.dropout, training, rng)
        conv_cache = []
        for layer in self.conv_:
            T = H @ layer.W
            S = A_hat @ T + layer.b
            R = np.maximum(S, 0.0)
            mask = None
            if training and self.dropout > 0.0:
                mask = (rng.random(R.shape) >= self.dropout).astype("float64") / (1.0 - self.dropout)
                R = R * mask
            out = R + H if layer.residual else R
            conv_cache.append((H, S, mask))
            H = out
        P, post_cache = mlp_forward(self.post_, H, self.dropout, training, rng)
        logits = (P @ self.w_out_ + self.b_out_).reshape(-1)
        return logits, (pre_cache, conv_cache, post_cache, P)

    def _backward(self, cache: tuple, dlogits: np.ndarray, A_hat) -> ArrayList:
        pre_cache, conv_cache, post_cache, P = cache
        dl = dlogits.reshape(-1, 1)
        dw_out = P.T @ dl
        db_out = dl.sum(axis=0)
        dP = dl @ self.w_out_.T
        dH, post_grads = mlp_backward(self.post_, post_cache, dP)

        conv_grads: ArrayList = []
        for layer, (H_in, S, mask) in zip(reversed(self.conv_), reversed(conv_cache)):
            dR = dH.copy()
            if mask is not None:
                dR = dR * mask
            dS = dR * (S > 0.0)
            db = dS.sum(axis=0)
            dT = A_hat.T @ dS  # A_hat is symmetric, but transposing keeps this correct regardless
            dW = H_in.T @ dT
            dH_new = dT @ layer.W.T
            if layer.residual:
                dH_new = dH_new + dH  # the skip connection carries the upstream gradient through
            conv_grads.append(db)
            conv_grads.append(dW)
            dH = dH_new
        conv_grads.reverse()

        _, pre_grads = mlp_backward(self.pre_, pre_cache, dH)
        return pre_grads + conv_grads + post_grads + [dw_out, db_out]

    def loss_and_grads(self, X, y, A_hat, weights=None) -> Tuple[float, ArrayList]:
        """Deterministic loss and gradients over every node - used by the gradient check."""
        logits, cache = self._forward(X, A_hat, training=False, rng=None)
        loss, dlogits = bce_with_logits(logits, y, weights)
        return loss, self._backward(cache, dlogits, A_hat)

    # -- sklearn surface --------------------------------------------------
    def _adjacency(self, coords: np.ndarray) -> sp.csr_matrix:
        return build_adjacency(coords, k=self.k, weight=self.weight, weight_scale_m=self.weight_scale_m)

    def fit(self, X, y, coords=None) -> "GCNClassifier":
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y).astype("float64").reshape(-1)
        if coords is None:
            raise ValueError("GCNClassifier requires point coordinates to build the location graph")
        coords = np.asarray(coords, dtype="float64")
        if len(coords) != len(X):
            raise ValueError(f"coords has {len(coords)} rows but X has {len(X)}")

        rng = np.random.default_rng(self.random_state)
        self._init(rng, X.shape[1])
        params, decay = self._params()
        opt = AdamW(params, lr=self.lr, weight_decay=self.weight_decay, decay_mask=decay)

        A_hat = self._adjacency(coords)
        sample_w = self._sample_weights(y)
        train_idx, val_idx = self._split(y, rng)

        # Full-batch training with masked losses: message passing needs the whole graph, so
        # the split is expressed as per-node loss weights rather than as separate batches.
        train_mask = np.zeros(len(y)); train_mask[train_idx] = 1.0
        val_mask = np.zeros(len(y)); val_mask[val_idx] = 1.0
        train_w = train_mask if sample_w is None else train_mask * sample_w

        best_score, best_state, waited = -np.inf, self._snapshot(), 0
        self.history_ = []
        for epoch in range(self.epochs):
            logits, cache = self._forward(X, A_hat, training=True, rng=rng)
            _, dlogits = bce_with_logits(logits, y, train_w)
            opt.step(self._backward(cache, dlogits, A_hat))

            eval_logits, _ = self._forward(X, A_hat, training=False, rng=None)
            score = self._accuracy(eval_logits[val_idx], y[val_idx])
            self.history_.append({"epoch": epoch, "val_accuracy": score})
            if score > best_score:
                best_score, best_state, waited = score, self._snapshot(), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break

        self._restore(best_state)
        self.best_val_accuracy_ = float(best_score)
        self.n_epochs_ = len(self.history_)

        # Keep the training points as spatial context for inference.
        if len(X) > self.max_context:
            keep = np.random.default_rng(self.random_state).choice(len(X), self.max_context, replace=False)
            self.context_X_, self.context_coords_ = X[keep], coords[keep]
        else:
            self.context_X_, self.context_coords_ = X, coords
        return self

    def predict_proba(self, X, coords=None) -> np.ndarray:
        X = np.asarray(X, dtype="float64")
        if coords is None:
            raise ValueError("GCNClassifier requires point coordinates at prediction time")
        coords = np.asarray(coords, dtype="float64")
        # Query nodes are appended to the training anchors, the graph is rebuilt over the
        # union, and only the query rows are read back out.
        X_all = np.vstack([self.context_X_, X])
        coords_all = np.vstack([self.context_coords_, coords])
        A_hat = self._adjacency(coords_all)
        logits, _ = self._forward(X_all, A_hat, training=False, rng=None)
        p = sigmoid(logits[len(self.context_X_) :])
        return np.column_stack([1.0 - p, p])

    def _snapshot(self) -> list:
        return [p.copy() for p in self._params()[0]]

    def _restore(self, state: list) -> None:
        for p, saved in zip(self._params()[0], state):
            p[...] = saved

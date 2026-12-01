# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Which cross-validation group goes to which fold: the one split every stage iterates.

Without a fold seed the split is scikit-learn's ``GroupKFold``, unshuffled: groups placed largest first, each in the
fold with the fewest rows. That is deterministic and is what every run before ``evaluation.fold_seed`` existed was
scored on, so it stays exactly as it was.

With a fold seed the groups are taken in a seeded random order instead, each again into the fold with the fewest
rows so far (ties by the lowest fold index). Folds stay balanced in rows to within one group, every group stays
whole, and a different seed gives a different composition - which is what a repeat needs to see how much a figure
moves with the split alone. ``GroupKFold(shuffle=True)`` is not used: it splits the shuffled groups into equal
*counts* of groups, so folds come out uneven in rows when group sizes vary.

Pure functions; no ``Config``. Callers cap ``n_splits`` at the number of groups.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

#: Upper bound of a seed, so that every consumer (NumPy, scikit-learn's ``random_state``) accepts it.
MAX_SEED = 2**32 - 1


def split_indices(
    groups: Sequence[int] | np.ndarray, y: Sequence[int] | np.ndarray, n_splits: int, fold_seed: int | None = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """``(train_idx, test_idx)`` per fold, in fold order: ``GroupKFold`` unseeded, seeded balanced otherwise."""
    groups = np.asarray(groups)
    if fold_seed is None:
        yield from GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), np.asarray(y), groups)
        return
    fold = seeded_group_folds(groups, n_splits, fold_seed)
    for number in range(n_splits):
        test = fold == number
        yield np.flatnonzero(~test), np.flatnonzero(test)


def seeded_group_folds(groups: Sequence[int] | np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """The fold of every row: groups in a seeded order, each to the fold with the fewest rows so far."""
    groups = np.asarray(groups)
    unique, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if n_splits > len(unique):
        raise ValueError(f"cannot make {n_splits} folds from {len(unique)} group(s)")
    order = np.random.default_rng(seed).permutation(len(unique))
    rows = np.zeros(n_splits, dtype=np.int64)
    fold_of_group = np.empty(len(unique), dtype=np.int64)
    for position in order:
        lightest = int(np.argmin(rows))  # argmin returns the lowest index among ties
        fold_of_group[position] = lightest
        rows[lightest] += sizes[position]
    return fold_of_group[inverse.reshape(-1)]


def inner_fold_seed(fold_seed: int | None, outer_index: int) -> int:
    """The seed of the inner folds inside outer fold ``outer_index``; an unseeded run counts as seed 0."""
    base = 0 if fold_seed is None else int(fold_seed)
    return int(np.random.SeedSequence([base, int(outer_index)]).generate_state(1)[0])

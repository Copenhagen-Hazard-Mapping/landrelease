# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Per-cell path contributions of a random forest, and the words they are reported in.

For each tree, the positive-class share at the root is that tree's bias. Every split on a cell's
decision path credits the change in the positive share, from parent to child, to the column the parent
splits on. The forest's bias and contributions are the means over its trees, so **bias + the sum of a
cell's contributions equals the forest's score for that cell**. This is the path attribution usually
credited to Saabas. It is not a Shapley value, and it is named "path contributions" everywhere.

Contributions are computed on the encoded columns and summed back to the input feature: a categorical's
one-hot columns to that categorical. The decided groups of correlated features are then summed into one
group each (:data:`GROUPS`).

The bias is the training balance (about 0.5 for balanced samples), far above most scores on the map, so
contributions are re-referenced to **the country average** before they are put into words: each feature's
mean contribution over a sample of assessed cells is subtracted (:func:`reference`, :func:`rereference`),
and a cell's re-referenced contributions sum to its score minus that sample's mean score.

Pure functions: no I/O, no ``Config``. Choosing cells, reading models and writing layers is the job of
``scripts/explain_cells.py``. Nothing here explains a cause on the ground, and nothing here produces a
Shapley value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

from landrelease.models import Model
from landrelease.oof_metrics import BUDGETS

#: The method's name in every output and document.
METHOD = "path contributions"

#: What the method does not show, stated wherever its results are.
LIMITS = (
    (
        "Path contributions (Saabas) are not Shapley values, and they are known to over-credit features "
        "split near the leaves."
    ),
    "They explain the model's score, not causes on the ground.",
    (
        "Correlated features are read as groups: the NDVI 2020 percentiles, and the distances to education, "
        "health and financial services."
    ),
    "A missing value the model imputed is credited to its feature.",
    "The score is a contamination probability from a model: decision support, not survey evidence.",
    "A cell outside the budget is not cleared, and low risk is not cleared.",
)

#: What the re-referenced contributions are compared with, in every output.
REFERENCE = "the country average"

#: The smallest lowering contribution (score units, against the reference) that is named; smaller ones are noise.
LOWERING_MINIMUM = 0.001

#: The heat-map legend's class labels (``styles/class.qml``), copied exactly so the map tip matches the legend.
CLASS_LABELS = ("top 1 % of area by model rank", "1-2 %", "2-5 %", "5-10 %")

#: The decided groups of correlated features (A4, Spearman), each summed into one column.
GROUPS: dict[str, tuple[str, ...]] = {
    "group_ndvi2020": ("ndvi2020_p10", "ndvi2020_p50", "ndvi2020_p90"),
    "group_services": ("dist_education", "dist_health", "dist_financial"),
}

_LAND_COVER = ("water", "trees", "flooded_vegetation", "crops", "built_area", "bare_ground", "snow_ice", "rangeland")

#: Plain-language labels, one per input feature and group. AOAV-derived features are named, never valued.
LABELS: dict[str, str] = {
    "dist_buildings": "distance to buildings",
    "dist_roads": "distance to roads",
    "dist_waterways": "distance to waterways",
    "dist_border": "distance to the national border",
    "dist_financial": "distance to financial services",
    "dist_education": "distance to education facilities",
    "dist_airports": "distance to airport features",
    "dist_health": "distance to health facilities",
    "dist_control_areas": "distance to areas of control",
    "dist_conflicts": "distance to recorded conflict events",
    "conflict_deaths": "deaths at the nearest recorded conflict event",
    "dist_aoav_mine": "distance to towns with reported mine-related incidents",
    "elevation": "elevation",
    "slope": "slope",
    "population": "population",
    **{f"lulc2018_{name}": f"land cover 2018: {name.replace('_', ' ')}" for name in _LAND_COVER},
    "ndvi2020_p10": "vegetation (NDVI 2020, 10th percentile)",
    "ndvi2020_p50": "vegetation (NDVI 2020, median)",
    "ndvi2020_p90": "vegetation (NDVI 2020, 90th percentile)",
    "cat_education": "type of the nearest education facility",
    "cat_airports": "type of the nearest airport feature",
    "cat_health": "type of the nearest health facility",
    "cat_control_areas": "authority of the nearest area of control",
    "cat_aoav_mine": "type of the nearest town-level mine-related incident",
    "group_ndvi2020": "vegetation (NDVI 2020)",
    "group_services": "distance to services (education, health, financial)",
}


@dataclass(frozen=True)
class PathContributions:
    """A forest's bias and each cell's contributions, both in units of the score (0-1).

    ``by_feature`` has one row per cell, indexed like the input frame, and one column per input feature in
    the model's spec order. An input feature the model never saw (dropped as all-missing) is all zero.
    """

    bias: float
    by_feature: pd.DataFrame


@dataclass(frozen=True)
class Reference:
    """The mean contribution per feature or group over a set of reference cells, and their mean score."""

    score: float
    means: pd.Series
    n_cells: int


def path_contributions(model: Model, X: pd.DataFrame) -> PathContributions:
    """Bias and per-feature contributions of ``model``'s random forest for the cells in ``X``.

    Memory grows with cells × trees × path length (the decision-path indicator), so a caller with many
    cells passes them in chunks. Raises ``TypeError`` for any estimator that is not a random forest.
    """
    forest = model.estimator
    if not isinstance(forest, RandomForestClassifier):
        raise TypeError(
            f"path contributions are implemented for a random forest only; got {type(forest).__name__}. "
            "Explain the random_forest model, or leave this model unexplained."
        )
    owners = encoded_owners(model.preprocessor)
    if len(owners) != forest.n_features_in_:
        raise ValueError(
            f"the preprocessor yields {len(owners)} columns but the forest was fitted on {forest.n_features_in_}"
        )
    matrix = model.preprocessor.transform(X[model.spec.columns])
    indicator, node_ptr = forest.decision_path(matrix)
    deltas, bias = _node_deltas(forest, int(node_ptr[-1]))
    encoded = np.asarray((indicator @ deltas).todense()) / len(forest.estimators_)
    to_input = _owner_matrix(owners, model.spec.columns)
    return PathContributions(bias, pd.DataFrame(encoded @ to_input, index=X.index, columns=model.spec.columns))


def encoded_owners(preprocessor: ColumnTransformer) -> list[str]:
    """The input feature each encoded column comes from, in the encoded order.

    A numeric the median imputer dropped (all missing at fit) has no encoded column; a categorical owns one
    column per category it was fitted on.
    """
    owners: list[str] = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        if name == "num":
            owners.extend(str(column) for column in transformer.get_feature_names_out(columns))
        elif name == "cat":
            encoder = transformer.named_steps["onehot"]
            for column, categories in zip(columns, encoder.categories_, strict=True):
                owners.extend([column] * len(categories))
        else:
            raise ValueError(f"unknown preprocessing step {name!r}; expected 'num' or 'cat'")
    return owners


def _node_deltas(forest: RandomForestClassifier, n_nodes: int) -> tuple[sparse.csr_matrix, float]:
    """Each node's change in positive share against its parent, at (node, parent's split column).

    Rows run over the nodes of all trees, in the order of ``decision_path``'s indicator columns. Root rows
    stay empty: the roots' shares are the bias, the mean over trees returned beside the matrix.
    """
    positive = list(forest.classes_).index(1)
    rows, cols, values, roots = [], [], [], []
    offset = 0
    for tree in forest.estimators_:
        structure = tree.tree_
        counts = structure.value[:, 0, :]
        share = counts[:, positive] / counts.sum(axis=1)
        parents = np.flatnonzero(structure.children_left != -1)
        for children in (structure.children_left[parents], structure.children_right[parents]):
            rows.append(children + offset)
            cols.append(structure.feature[parents])
            values.append(share[children] - share[parents])
        roots.append(share[0])
        offset += structure.node_count
    shape = (n_nodes, forest.n_features_in_)
    matrix = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=shape)
    return matrix, float(np.mean(roots))


def _owner_matrix(owners: Sequence[str], features: Sequence[str]) -> np.ndarray:
    """A 0/1 matrix summing encoded columns (rows) into their input features (columns)."""
    position = {feature: j for j, feature in enumerate(features)}
    matrix = np.zeros((len(owners), len(features)))
    matrix[np.arange(len(owners)), [position[owner] for owner in owners]] = 1.0
    return matrix


def group_contributions(by_feature: pd.DataFrame) -> pd.DataFrame:
    """Sum the members of each group in :data:`GROUPS` into the group, appended after the other columns.

    A group none of whose members is present is left out; the members present are summed.
    """
    out = by_feature.copy()
    for group, members in GROUPS.items():
        present = [member for member in members if member in out.columns]
        if not present:
            continue
        out[group] = out[present].sum(axis=1)
        out = out.drop(columns=present)
    return out


def reference(bias: float, contributions: pd.DataFrame) -> Reference:
    """The reference cells' mean contribution per column; bias + their sum is the cells' mean score."""
    means = contributions.mean()
    return Reference(score=float(bias + means.sum()), means=means, n_cells=len(contributions))


def rereference(contributions: pd.DataFrame, ref: Reference) -> pd.DataFrame:
    """Contributions against ``ref``: per row they sum to the cell's score minus ``ref.score``."""
    return contributions - ref.means[contributions.columns]


def strongest(contributions: pd.DataFrame, n_raise: int = 3) -> pd.DataFrame:
    """Per row, up to ``n_raise`` raising columns, largest first, and the one most lowering; ties by name.

    Returns ``raise1``... and ``lower1`` (column names) with ``<slot>_contribution`` (signed values). Only a
    positive contribution is named as raising, and only one of at most ``-LOWERING_MINIMUM`` as lowering;
    an unfilled slot is empty (a missing name, value NaN).
    """
    names = sorted(contributions.columns)
    values = contributions[names].to_numpy(dtype="float64")
    out = pd.DataFrame(index=contributions.index)
    raising = np.argsort(-values, axis=1, kind="stable")[:, :n_raise]
    lowering = np.argsort(values, axis=1, kind="stable")[:, :1]
    slots = [(f"raise{k + 1}", raising[:, k], 1.0, 0.0) for k in range(raising.shape[1])]
    slots.append(("lower1", lowering[:, 0], -1.0, LOWERING_MINIMUM))
    for slot, column, sign, minimum in slots:
        picked = values[np.arange(len(values)), column]
        named = (sign * picked > 0) & (sign * picked >= minimum)
        out[slot] = np.where(named, np.asarray(names, dtype=object)[column], None)
        out[f"{slot}_contribution"] = np.where(named, picked, np.nan)
    order = [slot for slot, *_ in slots]
    return out[[*order, *(f"{slot}_contribution" for slot in order)]]


def label(name: str, labels: Mapping[str, str] = LABELS) -> str:
    """The plain-language label of a feature or group in ``labels``; ``KeyError`` naming it if there is none.

    ``labels`` defaults to :data:`LABELS`; :func:`landrelease.layer_labels.labels` adds a config's own layers.
    """
    try:
        return labels[name]
    except KeyError:
        raise KeyError(f"no plain-language label for {name!r}; add one to explain.LABELS") from None


def sentence(
    rank: int,
    n_explained: int,
    budget: float,
    budget_class: int,
    reference_score: float,
    raising: Sequence[tuple[str, float]],
    lowering: Sequence[tuple[str, float]],
    labels: Mapping[str, str] = LABELS,
) -> str:
    """One cell's explanation in words: rank, budget, heat-map class, and its factors against the reference.

    ``raising`` and ``lowering`` are the named factors, strongest first, as :func:`strongest` picks them, named by
    ``labels`` (as :func:`label`). Only names appear: no value of any feature, and no contribution.
    """
    if not 1 <= budget_class <= len(BUDGETS):
        raise ValueError(
            f"budget class {budget_class} is outside the budgets: classes 1-{len(BUDGETS)} are the "
            f"{', '.join(_percent(b) for b in BUDGETS)} budgets, and only cells inside them are explained"
        )
    return (
        f"Ranked {rank:,} of {n_explained:,} in the {_percent(budget)} budget; "
        f"heat-map class {CLASS_LABELS[budget_class - 1]}. "
        f"Compared with {REFERENCE} (score {reference_score:.3f}): "
        f"{_side('raised', raising, labels)}; {_lowering(lowering, labels)}."
    )


def reference_note(reference_score: float, n_cells: int, seed: int) -> str:
    """How the contributions are referenced, for the metadata, the summary and the documentation."""
    return (
        f"Contributions are stated against {REFERENCE}: each feature's mean contribution over {n_cells:,} "
        f"assessed cells drawn at random (seed {seed}) is subtracted, so a cell's contributions sum to its "
        f"score minus those cells' mean score, {reference_score:.3f}. The values against the model's bias "
        "(the training balance) are kept beside them as *_contribution_vs_bias."
    )


def _side(verb: str, factors: Sequence[tuple[str, float]], labels: Mapping[str, str]) -> str:
    if not factors:
        return f"{verb} by no feature"
    return f"{verb} most by " + ", ".join(label(name, labels) for name, _ in factors)


def _lowering(factors: Sequence[tuple[str, float]], labels: Mapping[str, str]) -> str:
    return _side("lowered", factors, labels) if factors else "no factor lowers it notably"


def _percent(share: float) -> str:
    return f"{share * 100:g} %"

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Descriptive statistics of a run's training data: the samples' features and the hazard layer.

Pure functions over frames: no file I/O, no :class:`Config`, no plotting.
``scripts/describe_run.py`` reads the inputs and writes the tables and the figure.

What the module deliberately does not do:

* **No p-values and no significance tests.** The samples are spatially clustered and drawn by
  design - positives inside hazard polygons, negatives by the sampling scheme, half and half - so
  they are neither independent nor a population. The one test statistic used, the chi-square behind
  Cramér's V, is named as such wherever V appears.
* **No feature is dropped.** A strongly correlated pair is reported, never removed, and a feature
  with no information is listed by name rather than left out silently.
* **Nominal features never enter a correlation matrix.** ``cat_*`` columns, and any non-numeric
  column, are described by class shares per category and Cramér's V.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

from landrelease.areal import prepare_hazards
from landrelease.safe_text import md_cell
from landrelease.sampling import FOLD_COL, GROUP_COL, KIND_COL, LABEL_COL, LABEL_STATE_COL, hazard_label_states

POSITIVE = "positive"
NEGATIVE = "negative"
ALL = "all"
MISSING = "<missing>"
ABSENT = "<absent>"
HAZARD_FIELDS = ("source_org", "source_layer")
NOMINAL_PREFIX = "cat_"
CORRELATION_METHODS = ("spearman", "pearson")
STRONG_RHO = 0.8

LIMITS = (
    "The samples are a design, not a population: positives are drawn inside hazard polygons and "
    "negatives by the sampling scheme, half and half, and they are spatially clustered, so they are not "
    "independent. Class statistics and correlations describe the training data, not the country. No "
    "p-values are given. A single feature's ROC AUC is descriptive, neither the model's metric nor "
    "out-of-fold. Strongly correlated pairs are reported, not removed."
)
CRAMERS_V_NOTE = (
    "Cramér's V is computed from the chi-square statistic of the category x class table (no continuity "
    "correction); it is an effect size, and no p-value is given."
)


@dataclass(frozen=True)
class FeatureKinds:
    """The described features split by how they are described.

    ``no_information`` holds features constant on the deployment: a numeric feature with at most one
    distinct non-missing value, a nominal feature with at most one distinct value, missing counted as
    a category. They are named in every output and enter no table or matrix.
    """

    numeric: list[str]
    nominal: list[str]
    no_information: list[str]


@dataclass(frozen=True)
class HazardSummary:
    """Counts and areas of a hazard layer. Areas are in m² of the metric CRS.

    ``repair`` holds :func:`landrelease.areal.prepare_hazards`' counts: records in, empty or missing
    geometries dropped, geometries made valid.
    """

    by_state_org: pd.DataFrame
    by_layer: pd.DataFrame
    areas: pd.DataFrame
    repair: dict[str, int]


def split_features(frame: pd.DataFrame, columns: Sequence[str]) -> FeatureKinds:
    """Split ``columns`` into numeric, nominal and no-information features, keeping their order.

    Nominal: a ``cat_*`` name or a non-numeric dtype. Raises ``KeyError`` naming any column absent from
    ``frame``.
    """
    absent = [c for c in columns if c not in frame.columns]
    if absent:
        raise KeyError(f"feature columns absent from the features file: {absent}")
    numeric: list[str] = []
    nominal: list[str] = []
    constant: list[str] = []
    for column in columns:
        is_nominal = column.startswith(NOMINAL_PREFIX) or not pd.api.types.is_numeric_dtype(frame[column])
        if frame[column].nunique(dropna=not is_nominal) <= 1:
            constant.append(column)
        elif is_nominal:
            nominal.append(column)
        else:
            numeric.append(column)
    return FeatureKinds(numeric, nominal, constant)


def varying(frame: pd.DataFrame, numeric: Sequence[str]) -> list[str]:
    """The numeric features with more than one distinct non-missing value in ``frame``, in order.

    A feature constant within one class has no correlation there; the per-class matrices leave it out
    and name it, rather than show a row of NaN.
    """
    return [column for column in numeric if frame[column].nunique() > 1]


def class_parts(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """The frame split by label: positive (1), negative (0) and all rows, in that order."""
    label = frame[LABEL_COL]
    return [(POSITIVE, frame[label == 1]), (NEGATIVE, frame[label == 0]), (ALL, frame)]


def _numeric_row(values: pd.Series) -> dict[str, float]:
    quartiles = values.quantile([0.25, 0.5, 0.75])
    return {
        "n": float(len(values)),
        "missing_share": float(values.isna().mean()) if len(values) else math.nan,
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()),
        "p25": float(quartiles[0.25]),
        "p50": float(quartiles[0.5]),
        "p75": float(quartiles[0.75]),
        "max": float(values.max()),
    }


def summary_by_label(frame: pd.DataFrame, numeric: Sequence[str]) -> pd.DataFrame:
    """One row per feature and class: n, missing share, mean, standard deviation (ddof 1), quartiles.

    Statistics other than ``n`` and ``missing_share`` are over the non-missing values.
    """
    rows = []
    for column in numeric:
        for name, part in class_parts(frame):
            rows.append({"feature": column, "class": name, **_numeric_row(part[column])})
    return pd.DataFrame(rows)


def single_feature_auc(frame: pd.DataFrame, numeric: Sequence[str]) -> pd.DataFrame:
    """Each feature's ROC AUC alone against the label, over its non-missing rows.

    ``separation`` is max(AUC, 1 - AUC); ``direction`` says which end of the feature the positives lie
    at. NaN when the non-missing rows hold one class only. Descriptive, not out-of-fold.
    """
    rows = []
    for column in numeric:
        used = frame[[column, LABEL_COL]].dropna()
        auc = math.nan
        if used[LABEL_COL].nunique() == 2:
            auc = float(roc_auc_score(used[LABEL_COL], used[column]))
        direction = "higher_is_positive" if auc >= 0.5 else "lower_is_positive"
        rows.append(
            {
                "feature": column,
                "roc_auc": auc,
                "separation": max(auc, 1.0 - auc),
                "direction": direction if not math.isnan(auc) else "",
                "n_used": len(used),
            }
        )
    return pd.DataFrame(rows).sort_values("separation", ascending=False, kind="stable").reset_index(drop=True)


def correlation(frame: pd.DataFrame, numeric: Sequence[str], method: str) -> pd.DataFrame:
    """The pairwise-complete correlation matrix of ``numeric``; ``method`` is spearman or pearson."""
    if method not in CORRELATION_METHODS:
        raise ValueError(f"correlation method {method!r} is not one of {CORRELATION_METHODS}")
    return frame[list(numeric)].corr(method=method)


def strong_pairs(corr: pd.DataFrame, threshold: float = STRONG_RHO) -> pd.DataFrame:
    """Each unordered pair with ``|rho| >= threshold`` once, sorted by ``|rho|`` descending."""
    names = list(corr.columns)
    rows = []
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            rho = corr.loc[first, second]
            if abs(rho) >= threshold:
                rows.append({"feature_a": first, "feature_b": second, "rho": float(rho)})
    pairs = pd.DataFrame(rows, columns=["feature_a", "feature_b", "rho"])
    order = pairs["rho"].abs().sort_values(ascending=False, kind="stable").index
    return pairs.loc[order].reset_index(drop=True)


def _categories(values: pd.Series) -> pd.Series:
    return values.astype("string").fillna(MISSING)


def nominal_shares(frame: pd.DataFrame, nominal: Sequence[str]) -> pd.DataFrame:
    """Per nominal feature and category: the count and the share of each class's samples in it.

    ``share_positive`` is the category's count among positives over all positives; likewise
    ``share_negative``. Missing values form the category ``<missing>``.
    """
    rows = []
    label = frame[LABEL_COL]
    for column in nominal:
        table = pd.crosstab(_categories(frame[column]), label)
        for category, counts in table.iterrows():
            positive, negative = int(counts.get(1, 0)), int(counts.get(0, 0))
            rows.append(
                {
                    "feature": column,
                    "category": category,
                    "count_positive": positive,
                    "count_negative": negative,
                    "share_positive": positive / max(int((label == 1).sum()), 1),
                    "share_negative": negative / max(int((label == 0).sum()), 1),
                }
            )
    return pd.DataFrame(rows)


def cramers_v(frame: pd.DataFrame, nominal: Sequence[str]) -> pd.DataFrame:
    """Cramér's V of each nominal feature against the label, from the chi-square statistic.

    V = sqrt(chi2 / (n * (min(categories, classes) - 1))), without continuity correction. The
    chi-square statistic is reported beside V because V is built from it; no p-value is reported.
    """
    rows = []
    for column in nominal:
        table = pd.crosstab(_categories(frame[column]), frame[LABEL_COL]).to_numpy()
        n = int(table.sum())
        k = min(table.shape) - 1
        chi2 = float(chi2_contingency(table, correction=False).statistic) if k > 0 else math.nan
        v = math.sqrt(chi2 / (n * k)) if k > 0 and n > 0 else math.nan
        rows.append({"feature": column, "categories": table.shape[0], "chi2_statistic": chi2, "cramers_v": v})
    return pd.DataFrame(rows)


#: The columns :func:`sample_counts` reads; run data written before one of them existed lacks it.
SAMPLE_COUNT_COLUMNS = (LABEL_COL, KIND_COL, LABEL_STATE_COL, FOLD_COL, GROUP_COL)


def sample_counts(frame: pd.DataFrame) -> dict[str, object]:
    """Counts by label, kind, label state and fold, and the number of groups. Counts only."""
    counts: dict[str, object] = {}
    for column in (LABEL_COL, KIND_COL, LABEL_STATE_COL, FOLD_COL):
        tally = frame[column].astype("string").fillna(MISSING).value_counts().sort_index()
        counts[column] = {str(key): int(value) for key, value in tally.items()}
    counts["samples"] = len(frame)
    counts["groups"] = int(frame[GROUP_COL].nunique())
    return counts


def hazard_field(hazards: gpd.GeoDataFrame, name: str) -> pd.Series:
    """A hazard field as text: a null is ``<missing>``; a field the layer lacks is ``<absent>`` throughout."""
    if name not in hazards.columns:
        return pd.Series(ABSENT, index=hazards.index, dtype="string")
    return hazards[name].astype("string").fillna(MISSING)


def hazard_summary(hazards: gpd.GeoDataFrame, crs_metric: str) -> HazardSummary:
    """Counts by label state and organisation, by source layer, and area quantiles per label state.

    The label state is read as sampling reads it (``undeclared`` where the layer has none). Counts are
    over every record. Areas are in m² of ``crs_metric``, taken after the layer is reprojected and
    passed through :func:`landrelease.areal.prepare_hazards` - the repair the areal metrics apply - so
    a record with an empty geometry has no area. Raises ``ValueError`` if a geometry stays invalid.
    """
    usable, repair = prepare_hazards(hazards.to_crs(crs_metric))
    area = usable.geometry.area.rename("area_m2")
    by_area = hazard_label_states(usable).rename(LABEL_STATE_COL)
    state = hazard_label_states(hazards).rename(LABEL_STATE_COL)
    organisation, layer = (hazard_field(hazards, name) for name in HAZARD_FIELDS)
    areas = area.groupby(by_area).describe(percentiles=[0.25, 0.5, 0.75])
    areas["sum"] = area.groupby(by_area).sum()
    return HazardSummary(
        by_state_org=pd.crosstab(state, organisation.rename(HAZARD_FIELDS[0]), margins=True),
        by_layer=layer.value_counts().sort_index().rename("records").to_frame(),
        areas=areas,
        repair=repair,
    )


def markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    """A GitHub-flavoured Markdown table of ``frame`` with its index; floats rounded to ``digits``."""
    shown = frame.reset_index()
    header = "| " + " | ".join(md_cell(c) for c in shown.columns) + " |"
    rule = "|" + "|".join("---" for _ in shown.columns) + "|"
    lines = [header, rule]
    for row in shown.itertuples(index=False):
        cells = [_cell(value, digits) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _cell(value: object, digits: int) -> str:
    if isinstance(value, float | np.floating):
        return "" if math.isnan(value) else f"{value:.{digits}f}"
    return md_cell(value)

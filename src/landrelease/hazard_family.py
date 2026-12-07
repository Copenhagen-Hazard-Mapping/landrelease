# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The hazard family of a record, from its raw type value and a map the owner fills in (owner, 2026-12-04).

The raw type attribute spells one family several ways, so a family is read from a CSV map (``raw_value``,
``family``) kept with the data, never in the repository. :func:`template` lists every distinct raw value with its
records and positive records and a blank family, for the owner to fill in; :func:`read_map` reads it back, a blank
family counting as unmapped; :func:`family_codes` gives each record its family's index in :data:`FAMILIES`. A missing
or blank raw value is the family ``missing`` without an entry in the map.

The raw values are data: the template writes them for the owner's local use, spreadsheet formulas defused
(:func:`landrelease.safe_text.csv_safe`, undone on reading); nothing here prints them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from landrelease.safe_text import csv_safe

#: The families, in the order of their category index.
FAMILIES = ("cluster_munition", "improvised_device", "mine", "erw_uxo", "battle_area", "other", "missing")
MISSING = "missing"
COLUMNS = ("raw_value", "records", "positive_records", "family")


class FamilyMapError(ValueError):
    """A family map that cannot be used; the message gives counts and column names, never a value."""


def raw_text(value: object) -> str | None:
    """The raw value as text; ``None`` when missing or blank."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    text = str(value)
    return text if text.strip() else None


def n_missing(values: pd.Series) -> int:
    return sum(raw_text(v) is None for v in values)


def template(values: pd.Series, positive: np.ndarray) -> pd.DataFrame:
    """Every distinct raw value (missing left out) with its records and positive records; most records first."""
    text = pd.Series([raw_text(v) for v in values], dtype=object)
    frame = pd.DataFrame({"raw_value": text, "positive": np.asarray(positive, dtype=bool)}).dropna(subset=["raw_value"])
    table = frame.groupby("raw_value").agg(records=("positive", "size"), positive_records=("positive", "sum"))
    table = table.reset_index().sort_values(["records", "raw_value"], ascending=[False, True], kind="stable")
    return table.assign(family="")[list(COLUMNS)].reset_index(drop=True)


def write_template(table: pd.DataFrame, path: Path) -> None:
    """Write the template; never over an existing file, which may be a filled-in map."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("the family map exists; move it away or name another file")
    table.assign(raw_value=[csv_safe(v) for v in table["raw_value"]]).to_csv(path, index=False)


def _read_back(text: str) -> str:
    """:func:`csv_safe` undone: a leading apostrophe before a formula lead."""
    return text[1:] if text.startswith("'") and csv_safe(text[1:]) == text else text


def read_map(path: Path) -> dict[str, str]:
    """Raw value -> family; a blank family is left out (unmapped). Refused: no ``raw_value`` and ``family`` columns,
    an unknown family, or one raw value with two families."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"raw_value", "family"} <= set(frame.columns):
        raise FamilyMapError("the family map needs the columns raw_value and family")
    frame = frame.assign(raw_value=[_read_back(v) for v in frame["raw_value"]], family=frame["family"].str.strip())
    frame = frame[frame["family"] != ""]
    unknown = int((~frame["family"].isin(FAMILIES)).sum())
    if unknown:
        raise FamilyMapError(f"{unknown} row(s) name a family that is not one of {', '.join(FAMILIES)}")
    twice = int((frame.groupby("raw_value")["family"].nunique() > 1).sum())
    if twice:
        raise FamilyMapError(f"{twice} raw value(s) have two families")
    return dict(zip(frame["raw_value"], frame["family"], strict=True))


def family_codes(values: pd.Series, mapping: dict[str, str]) -> tuple[np.ndarray, int, int]:
    """Each record's family index (:data:`FAMILIES`), -1 when unmapped; the unmapped values and their records."""
    index = {family: i for i, family in enumerate(FAMILIES)}
    text = [raw_text(v) for v in values]
    codes = np.array([index[MISSING] if t is None else index.get(mapping.get(t, ""), -1) for t in text], dtype=np.int64)
    unmapped = {t for t, c in zip(text, codes, strict=True) if c < 0}
    return codes, len(unmapped), int((codes < 0).sum())

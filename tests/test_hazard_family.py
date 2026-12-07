# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The hazard-family map (owner, 2026-12-04, item 4): raw type value -> family, a file the owner fills in.

Written before :mod:`landrelease.hazard_family`. Pinned: the seven families in a fixed order; the template (every
distinct raw value with its records and positive records, the family blank, a formula defused and read back); the map
read with blank families as unmapped and an unknown family refused; the codes of each record, missing values as the
family ``missing``, unmapped values counted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from landrelease import hazard_family as HF


def test_the_families_in_their_fixed_order():
    assert HF.FAMILIES == (
        "cluster_munition",
        "improvised_device",
        "mine",
        "erw_uxo",
        "battle_area",
        "other",
        "missing",
    )


def test_the_template_lists_every_raw_value_with_its_counts():
    values = pd.Series(["b", "a", "b", None, " ", "b", "=x"])
    positive = np.array([True, False, False, True, True, True, False])
    table = HF.template(values, positive)
    assert list(table.columns) == ["raw_value", "records", "positive_records", "family"]
    assert table["raw_value"].tolist() == ["b", "=x", "a"]  # most records first, then by value
    assert table["records"].tolist() == [3, 1, 1] and table["positive_records"].tolist() == [2, 0, 0]
    assert (table["family"] == "").all()
    assert HF.n_missing(values) == 2


def test_the_template_round_trips_through_the_file_with_a_formula_defused(tmp_path):
    path = tmp_path / "families.csv"
    table = HF.template(pd.Series(["=x", "mine-ap"]), np.array([True, True]))
    HF.write_template(table, path)
    assert "'=x" in path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        HF.write_template(table, path)
    filled = pd.read_csv(path, dtype=str, keep_default_na=False)
    filled["family"] = ["other", "mine"]
    filled.to_csv(path, index=False)
    assert HF.read_map(path) == {"=x": "other", "mine-ap": "mine"}


def test_a_blank_family_is_unmapped_and_an_unknown_one_refused(tmp_path):
    path = tmp_path / "families.csv"
    pd.DataFrame({"raw_value": ["a", "b"], "records": [1, 1], "family": ["mine", ""]}).to_csv(path, index=False)
    assert HF.read_map(path) == {"a": "mine"}
    pd.DataFrame({"raw_value": ["a", "b"], "family": ["mines", "landmine"]}).to_csv(path, index=False)
    with pytest.raises(HF.FamilyMapError, match="2 row"):
        HF.read_map(path)
    pd.DataFrame({"raw_value": ["a"]}).to_csv(path, index=False)
    with pytest.raises(HF.FamilyMapError, match="raw_value and family"):
        HF.read_map(path)


def test_each_records_family_code_and_the_unmapped_counted():
    values = pd.Series(["a", None, "b", "c", "c", ""])
    codes, unmapped_values, unmapped_records = HF.family_codes(values, {"a": "mine", "b": "other"})
    assert codes.tolist() == [2, 6, 5, -1, -1, 6]
    assert (unmapped_values, unmapped_records) == (1, 2)

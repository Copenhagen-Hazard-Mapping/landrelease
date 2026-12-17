# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The private names file of the inherited pilot's tests: the names are CHM's and are not published.

`tests/test_inherited_entrypoints.py` drives CHM's unpublished pilot scripts, which find their inputs by CHM's file
names. Those names come from the file `LANDRELEASE_INHERITED_NAMES` names; without it the module skips. Every name
below is invented.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from conftest import INHERITED_NAMES_ENV, INHERITED_NAMES_KEYS, inherited_names

REPO = Path(__file__).resolve().parents[1]
ENTRYPOINTS = REPO / "tests" / "test_inherited_entrypoints.py"

#: The delivery's naming scheme: a stem with a capital letter and a `_clean` / `_synthetic` / `_SYNTHETIC` part.
SCHEME = re.compile(r"(?<![\w.-])[A-Za-z0-9]*[A-Z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*?_(?:clean|synthetic|SYNTHETIC)\b")

INVENTED = {
    "merge_script": "pilot/merge_points.py",
    "inventory_script": "pilot/inventory.py",
    "fixture_shapes": {"points_synthetic.geojson": ["point", ["pid"]]},
    "merge_sources": {"points.geojson": "points_synthetic.geojson"},
    "merge_read": "points.geojson",
    "inventory_read": "points_synthetic.geojson",
}


def test_the_entrypoint_tests_hold_no_name_of_the_delivery_or_the_pilot():
    text = ENTRYPOINTS.read_text(encoding="utf-8")
    assert not SCHEME.search(text)
    assert "Data-organisation" not in text


def test_without_the_variable_there_are_no_names_and_the_module_skips(monkeypatch):
    monkeypatch.delenv(INHERITED_NAMES_ENV, raising=False)
    assert inherited_names() is None
    assert 'reason=f"{INHERITED_NAMES_ENV} is not set' in ENTRYPOINTS.read_text(encoding="utf-8")


def test_the_names_file_is_read_whole(tmp_path, monkeypatch):
    path = tmp_path / "names.json"
    path.write_text(json.dumps(INVENTED), encoding="utf-8")
    monkeypatch.setenv(INHERITED_NAMES_ENV, str(path))
    assert inherited_names() == INVENTED


def test_a_named_file_that_is_missing_fails_rather_than_skips(tmp_path, monkeypatch):
    monkeypatch.setenv(INHERITED_NAMES_ENV, str(tmp_path / "absent.json"))
    with pytest.raises(ValueError, match="does not exist"):
        inherited_names()


@pytest.mark.parametrize("key", INHERITED_NAMES_KEYS)
def test_a_names_file_without_one_of_its_keys_fails(tmp_path, monkeypatch, key):
    path = tmp_path / "names.json"
    path.write_text(json.dumps({k: v for k, v in INVENTED.items() if k != key}), encoding="utf-8")
    monkeypatch.setenv(INHERITED_NAMES_ENV, str(path))
    with pytest.raises(ValueError, match=f"lacks {key}"):
        inherited_names()

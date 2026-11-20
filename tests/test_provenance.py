# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the provenance guard.

The point of these tests is not that the synthetic files were moved - a move is trivially
reversible and a future refactor can undo it. The point is that an *attempt to ingest
synthetic data raises*, whatever route it arrives by: a declared provenance, a path, a
record ID, or a config trying to switch the guard off.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from landrelease.provenance import (
    FORBIDDEN_CONFIG_KEYS,
    PROVENANCE_FIELD,
    ProvenanceError,
    SyntheticDataError,
    guard,
    guard_frame,
    path_looks_synthetic,
    reject_config_override,
    require_provenance,
)

# --------------------------------------------------------------------------- rule 1: declared


def test_missing_provenance_is_a_hard_error_not_a_default():
    with pytest.raises(ProvenanceError, match="missing required field"):
        require_provenance({"_id_column": "polyId"}, source="source_01_polygons.yaml")


@pytest.mark.parametrize("value", [None, "", "   "])
def test_empty_provenance_is_rejected(value):
    with pytest.raises(ProvenanceError):
        require_provenance({PROVENANCE_FIELD: value})


@pytest.mark.parametrize("value", ["fake", "REAL-ish", "true", "1", "unknown"])
def test_invalid_provenance_value_is_rejected(value):
    with pytest.raises(ProvenanceError, match="not valid"):
        require_provenance({PROVENANCE_FIELD: value})


@pytest.mark.parametrize("value,expected", [("real", "real"), ("REAL", "real"), (" Synthetic ", "synthetic")])
def test_valid_provenance_is_normalised(value, expected):
    assert require_provenance({PROVENANCE_FIELD: value}) == expected


# --------------------------------------------------------------------------- rule 2: raises


def test_declared_synthetic_provenance_raises():
    with pytest.raises(SyntheticDataError, match="refusing to use synthetic data"):
        guard(provenance="synthetic", source="source_13_polygons")


@pytest.mark.parametrize(
    "path",
    [
        "synthetic/hazards/source_13_polygons_synthetic.geojson",
        "/data/Synthetic/hazards.gpkg",
        "data/raw/source_15_points_SYNTHETIC.geojson",
    ],
)
def test_synthetic_path_raises(path):
    assert path_looks_synthetic(path)
    with pytest.raises(SyntheticDataError, match="input path contains"):
        guard(path=path)


def test_real_path_does_not_raise():
    assert not path_looks_synthetic("parsed/completion_reports.geojson")
    guard(path="parsed/completion_reports.geojson", provenance="real")


@pytest.mark.parametrize("bad", ["SYN-HA-6237", "syn-ha-1", "SYN_HA_9", "  SYN-X"])
def test_synthetic_record_ids_raise(bad):
    with pytest.raises(SyntheticDataError, match=r"\^SYN-"):
        guard(ids=["HZ-CI-0001", bad, "HZ-CL-0002"])


@pytest.mark.parametrize("ok", ["HZ-CI-0001", "SYNTAX-1", "SYNC-4", "ASYN-2", None, 12345])
def test_ids_that_merely_look_similar_do_not_raise(ok):
    """The prefix is anchored and delimiter-bound; 'SYNTAX-1' is not synthetic."""
    guard(ids=["HZ-CI-1", ok])


def test_one_synthetic_id_among_many_real_ones_still_raises():
    ids = [f"HZ-CI-{i}" for i in range(500)] + ["SYN-HA-6237"]
    with pytest.raises(SyntheticDataError):
        guard(ids=ids)


def test_error_names_every_reason_at_once():
    with pytest.raises(SyntheticDataError) as excinfo:
        guard(provenance="synthetic", path="synthetic/x.geojson", ids=["SYN-HA-1"])
    message = str(excinfo.value)
    assert "dataProvenance" in message
    assert "input path contains" in message
    assert "^SYN-" in message


def test_clean_dataset_passes_and_reports_findings():
    findings = guard(provenance="real", path="data/raw/hazards.gpkg", ids=["HZ-CI-1"], source="FSD")
    assert findings["reasons"] == []
    assert findings["provenance"] == "real"
    assert findings["n_synthetic_ids"] == 0


# --------------------------------------------------------------------------- rule 3: not configurable


@pytest.mark.parametrize("key", FORBIDDEN_CONFIG_KEYS)
def test_config_cannot_switch_the_guard_off(key):
    """A guard that a YAML file can disable is not a guard."""
    with pytest.raises(ProvenanceError, match="must not be set from configuration"):
        require_provenance({PROVENANCE_FIELD: "synthetic", key: True})
    with pytest.raises(ProvenanceError, match="must not be set from configuration"):
        reject_config_override({key: False}, source="mapping.yaml")


def test_allow_synthetic_is_keyword_only():
    """It must be typed at the call site, never passed positionally by accident."""
    with pytest.raises(TypeError):
        guard("synthetic", True)  # type: ignore[misc]


def test_explicit_override_permits_synthetic_and_records_why():
    findings = guard(provenance="synthetic", path="synthetic/x.geojson", allow_synthetic=True, source="demo")
    assert findings["allow_synthetic"] is True
    assert len(findings["reasons"]) == 2  # the reasons are still reported, just not fatal


# --------------------------------------------------------------------------- frames


def _frame(ids, column="polyId"):
    return gpd.GeoDataFrame({column: ids}, geometry=[Point(0, i) for i in range(len(ids))], crs="EPSG:4326")


def test_guard_frame_finds_synthetic_ids_in_the_named_column():
    with pytest.raises(SyntheticDataError, match=r"\^SYN-"):
        guard_frame(_frame(["HZ-1", "SYN-HA-6237"]), id_column="polyId", provenance="real")


def test_guard_frame_scans_every_object_column_when_no_id_column_is_named():
    """The fabricated datasets keep their marker in whichever column is their key."""
    frame = gpd.GeoDataFrame(
        {"polyId": [1, 2], "kmzId": ["ok", "SYN-HA-1"]},
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:4326",
    )
    with pytest.raises(SyntheticDataError):
        guard_frame(frame)


def test_guard_frame_rejects_an_unknown_id_column():
    with pytest.raises(ProvenanceError, match="not found"):
        guard_frame(_frame(["HZ-1"]), id_column="nope")


def test_guard_frame_passes_a_real_layer():
    findings = guard_frame(_frame(["HZ-CI-1", "HZ-CI-2"]), id_column="polyId", provenance="real", source="FSD")
    assert findings["reasons"] == []


# --------------------------------------------------------------------------- the actual data


def test_the_real_synthetic_datasets_are_refused(tmp_path):
    """End-to-end on a frame shaped exactly like the moved hazard files."""
    fabricated = gpd.GeoDataFrame(
        {
            "polyId": ["SYN-HA-6237", "SYN-HA-6238"],
            "place": ["Village 114", "Village 115"],
            "hazardId": ["SYN-HA-6237", "SYN-HA-6238"],
        },
        geometry=[Point(43.2, 34.78), Point(43.3, 34.79)],
        crs="EPSG:4326",
    )
    path = tmp_path / "synthetic" / "hazards" / "source_13_polygons_synthetic.geojson"
    path.parent.mkdir(parents=True)
    fabricated.to_file(path, driver="GeoJSON")

    # every route independently refuses it
    with pytest.raises(SyntheticDataError):
        guard_frame(fabricated, id_column="polyId")
    with pytest.raises(SyntheticDataError):
        guard(path=path)
    with pytest.raises(SyntheticDataError):
        guard(provenance="synthetic")
    # and its mapping YAML would be refused for having no provenance at all
    with pytest.raises(ProvenanceError):
        require_provenance({"_id_column": "polyId"}, source="source_01_polygons_synthetic.yaml")


def test_frame_scan_is_not_defeated_by_string_dtype():
    """Regression: filtering on `dtype == object` scans nothing where pandas uses `str`.

    A guard that inspects no data and reports success is worse than no guard at all, so the
    scan deliberately covers every non-geometry column regardless of dtype.
    """
    frame = gpd.GeoDataFrame(
        {"n": [1, 2], "key": pd.array(["ok", "SYN-HA-1"], dtype="str")},
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:4326",
    )
    assert frame["key"].dtype != object, "fixture no longer exercises the non-object dtype path"
    with pytest.raises(SyntheticDataError):
        guard_frame(frame)


def test_frame_scan_covers_numeric_and_null_columns_without_crashing():
    frame = gpd.GeoDataFrame(
        {"n": [1, None], "f": [1.5, float("nan")], "key": ["HZ-1", None]},
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:4326",
    )
    assert guard_frame(frame, provenance="real")["reasons"] == []

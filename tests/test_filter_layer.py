# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/filter_layer.py``: keep the points of a layer whose value in one field is among a list.

The script is generic - any vector layer, one field, a list of values - and writes the filtered layer
with a provenance sidecar. These tests use invented points only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "filter_layer.py"

KINDS = ["alpha", "beta", "gamma", "beta", None, "alpha", "delta"]


@pytest.fixture(scope="module")
def filter_layer():
    if not SCRIPT.exists():
        raise ModuleNotFoundError(f"No module named 'filter_layer': {SCRIPT} does not exist yet")
    spec = importlib.util.spec_from_file_location("filter_layer", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["filter_layer"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def source(tmp_path) -> Path:
    """Seven invented points with a kind, a sub-kind, free text and an identifier."""
    points = gpd.GeoDataFrame(
        {
            "kind": KINDS,
            "sub": [f"s{i % 3}" for i in range(len(KINDS))],
            "note": [f"text {i}" for i in range(len(KINDS))],
            "ident": [f"id-{i}" for i in range(len(KINDS))],
        },
        geometry=gpd.points_from_xy([10.0 + i / 10 for i in range(len(KINDS))], [20.0] * len(KINDS)),
        crs="EPSG:4326",
    )
    path = tmp_path / "in" / "points.geojson"
    path.parent.mkdir()
    points.to_file(path, driver="GeoJSON")
    return path


def _run(filter_layer, source: Path, out: Path, *extra: str) -> int:
    return filter_layer.main(["--source", str(source), "--out", str(out), *extra])


def _sidecar(out: Path) -> Path:
    return out.with_name(out.stem + ".provenance.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------- T1, T2: what is kept


def test_keeps_only_rows_whose_field_is_among_the_values(filter_layer, source, tmp_path):
    out = tmp_path / "out" / "kept.geojson"
    out.parent.mkdir()
    assert _run(filter_layer, source, out, "--field", "kind", "--value", "alpha", "--value", "beta") == 0
    kept = gpd.read_file(out)
    assert sorted(kept["kind"]) == ["alpha", "alpha", "beta", "beta"]


def test_a_null_never_matches(filter_layer, source, tmp_path):
    out = tmp_path / "kept.geojson"
    assert _run(filter_layer, source, out, "--field", "kind", "--value", "alpha", "--value", "None") == 0
    assert gpd.read_file(out)["kind"].tolist() == ["alpha", "alpha"]


def test_writes_geometry_the_field_and_the_kept_fields_only(filter_layer, source, tmp_path):
    out = tmp_path / "kept.geojson"
    assert _run(filter_layer, source, out, "--field", "kind", "--value", "beta", "--keep", "sub") == 0
    kept = gpd.read_file(out)
    assert list(kept.columns) == ["kind", "sub", "geometry"]
    assert kept.crs.to_epsg() == 4326
    original = gpd.read_file(source)
    expected = original[original["kind"] == "beta"].geometry.reset_index(drop=True)
    assert kept.geometry.geom_equals_exact(expected, 1e-9).all()


# --------------------------------------------------------------- T3, T4: provenance and reproduction


def test_sidecar_records_source_filter_counts_and_hashes(filter_layer, source, tmp_path):
    out = tmp_path / "kept.geojson"
    assert _run(filter_layer, source, out, "--field", "kind", "--value", "alpha", "--value", "delta") == 0
    record = json.loads(_sidecar(out).read_text())
    assert record["source"] == str(source)
    assert record["source_sha256"] == _sha(source)
    assert record["field"] == "kind"
    assert record["values"] == ["alpha", "delta"]
    assert record["kept_fields"] == []
    assert (record["records_in"], record["records_out"]) == (7, 3)
    assert record["output"] == "kept.geojson"
    assert record["output_sha256"] == _sha(out)


def test_two_runs_write_byte_identical_layers(filter_layer, source, tmp_path):
    out = tmp_path / "kept.geojson"
    args = ("--field", "kind", "--value", "gamma", "--keep", "sub")
    assert _run(filter_layer, source, out, *args) == 0
    first = out.read_bytes()
    assert _run(filter_layer, source, out, *args) == 0
    assert out.read_bytes() == first
    assert not list(tmp_path.glob("*.partial"))


# --------------------------------------------------------------- T5-T7: refusals leave nothing behind


@pytest.mark.parametrize(
    "extra",
    [
        ("--field", "absent", "--value", "alpha"),
        ("--field", "kind", "--value", "alpha", "--keep", "absent"),
        ("--field", "kind", "--value", "omega"),
    ],
    ids=["absent-field", "absent-keep", "no-match"],
)
def test_input_problems_exit_1_and_write_nothing(filter_layer, source, tmp_path, extra):
    out = tmp_path / "kept.geojson"
    assert _run(filter_layer, source, out, *extra) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in"]


def test_refuses_to_overwrite_its_source(filter_layer, source):
    with pytest.raises(SystemExit) as exc:
        _run(filter_layer, source, source, "--field", "kind", "--value", "alpha")
    assert exc.value.code == 2


def test_refuses_an_output_that_is_not_geojson(filter_layer, source, tmp_path):
    with pytest.raises(SystemExit) as exc:
        _run(filter_layer, source, tmp_path / "kept.gpkg", "--field", "kind", "--value", "alpha")
    assert exc.value.code == 2


# --------------------------------------------------------------- T8: generic


def test_a_virtual_source_exits_1_before_gdal_and_writes_nothing(filter_layer, tmp_path, monkeypatch):
    """`--source` reaches GDAL; a `/vsi` URL there is refused by the input guard first."""
    calls = []
    monkeypatch.setattr(gpd, "read_file", lambda path, *a, **k: calls.append(str(path)))
    out = tmp_path / "out" / "kept.geojson"
    virtual = Path("/vsicurl/http://127.0.0.1:9/points.geojson")
    assert _run(filter_layer, virtual, out, "--field", "kind", "--value", "beta") == 1
    assert calls == []
    assert not out.parent.exists()


def test_the_script_names_no_particular_source():
    text = SCRIPT.read_text().lower()
    assert not [word for word in ("SOURCE", "SOURCE", "aoav", "ucdp", "SOURCE") if word in text]

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the real-hazard import path.

Two things matter here: that the guard is on this path (synthetic input must not become
hazards.gpkg), and that every record dropped between the parser output and the written
layer is counted rather than lost quietly.
"""

from __future__ import annotations

import json

import geopandas as gpd
import pytest
from shapely.geometry import Polygon

from landrelease import provenance as prov
from landrelease.hazards import (
    BUILDING_SCALE_M2,
    OUTPUT_COLUMNS,
    build_hazards,
    import_completions,
    label_state,
    load_completions,
    scale_class,
    write_hazards,
)


def _square(x, y, size=0.001):
    return Polygon([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])


def _completions(rows, crs="EPSG:4326"):
    """A frame shaped like the parser's GeoJSON output."""
    defaults = {
        "hazardId": None,
        "date": None,
        "district": None,
        "areaComputed": 500.0,
        "itemsFoundTotal": 0,
        "findings": None,
        "validationStatus": "pass",
        "geomSource": "pdf",
        "sourceStem": "stem",
    }
    records, geoms = [], []
    for row in rows:
        merged = dict(defaults)
        merged.update(row)
        geoms.append(merged.pop("geometry"))
        records.append(merged)
    return gpd.GeoDataFrame(records, geometry=geoms, crs=crs)


# --------------------------------------------------------------------------- labels


def test_label_state_never_calls_an_unparsed_zero_a_negative():
    """The parser writes 0 when nothing was parsed; that is not evidence of a clear area."""
    assert label_state(3, [{"type": "IED"}]) == "positive"
    assert label_state(0, [{"type": "IED"}]) == "zero"  # parsed, and empty
    assert label_state(0, None) == "unknown"  # nothing parsed
    assert label_state(None, None) == "unknown"


def test_scale_class_splits_building_from_area():
    assert scale_class(BUILDING_SCALE_M2 - 1) == "building"
    assert scale_class(BUILDING_SCALE_M2) == "area"
    assert scale_class(None) is None


# --------------------------------------------------------------------------- the guard


def test_synthetic_input_cannot_become_a_hazard_layer(tmp_path):
    """The whole point: fabricated hazards must not reach data/raw/hazards.gpkg."""
    fabricated = _completions([{"geometry": _square(43.2, 34.7), "hazardId": "SYN-HA-6237"}])
    path = tmp_path / "source_13_polygons_synthetic.geojson"
    fabricated.to_file(path, driver="GeoJSON")

    with pytest.raises(prov.SyntheticDataError):
        load_completions(path)
    with pytest.raises(prov.SyntheticDataError):
        import_completions(path, tmp_path / "hazards.gpkg")
    assert not (tmp_path / "hazards.gpkg").exists(), "a refused import must not write output"


def test_fabricated_ids_are_caught_even_from_an_innocent_path(tmp_path):
    """The ID check stands alone: a clean filename does not get the data past the guard.

    (This test is deliberately not named after the s-word: pytest builds tmp_path from the
    test name, and a path containing it would trip the *path* check first.)
    """
    fabricated = _completions([{"geometry": _square(43.2, 34.7), "hazardId": "SYN-HA-1"}])
    path = tmp_path / "perfectly_innocent_name.geojson"
    fabricated.to_file(path, driver="GeoJSON")
    with pytest.raises(prov.SyntheticDataError, match=r"\^SYN-"):
        load_completions(path)


def test_declaring_synthetic_provenance_refuses_the_build():
    frame = _completions([{"geometry": _square(43.2, 34.7)}])
    with pytest.raises(prov.SyntheticDataError):
        build_hazards(frame, provenance="synthetic")


def test_invalid_provenance_value_is_refused():
    frame = _completions([{"geometry": _square(43.2, 34.7)}])
    with pytest.raises(prov.ProvenanceError):
        build_hazards(frame, provenance="probably-real")


def test_explicit_override_lets_synthetic_through_for_a_deliberate_test(tmp_path):
    fabricated = _completions([{"geometry": _square(43.2, 34.7), "hazardId": "SYN-HA-1"}])
    path = tmp_path / "syn.geojson"
    fabricated.to_file(path, driver="GeoJSON")
    haz, _ = import_completions(path, tmp_path / "h.gpkg", provenance="synthetic", allow_synthetic=True)
    assert len(haz) == 1
    assert (haz[prov.PROVENANCE_FIELD] == "synthetic").all()


# --------------------------------------------------------------------------- accounting


def test_every_dropped_record_is_counted():
    frame = _completions(
        [
            {"geometry": _square(43.2, 34.7), "validationStatus": "pass"},
            {"geometry": _square(43.3, 34.7), "validationStatus": "fail"},  # dropped: status
            {"geometry": None, "validationStatus": "pass"},  # dropped: no geometry
        ]
    )
    haz, report = build_hazards(frame)
    assert len(haz) == 1
    stages = {s["stage"]: s for s in report.stages}
    assert stages["read"]["kept"] == 3
    assert stages["validation_status"]["dropped"] == 1
    assert stages["geometry_present"]["dropped"] == 1
    # the chain must balance: read - sum(drops) == final
    assert stages["read"]["kept"] - sum(s["dropped"] for s in report.stages) == len(haz)


def test_invalid_geometry_is_repaired_and_the_repair_is_reported():
    bowtie = Polygon([(0, 0), (0.01, 0.01), (0.01, 0), (0, 0.01)])
    frame = _completions([{"geometry": bowtie}])
    assert not frame.geometry.is_valid.all()
    haz, report = build_hazards(frame)
    assert report.invalid_geometries_repaired == 1
    assert report.unrepairable_geometries == 0
    assert len(haz) == 1 and haz.geometry.is_valid.all()


def test_duplicate_reports_of_one_area_collapse_to_one_polygon():
    """Three documents describing one cleared field must not become three hazards."""
    frame = _completions(
        [
            {"geometry": _square(43.2, 34.7), "sourceStem": "completion"},
            {"geometry": _square(43.2, 34.7), "sourceStem": "coordinates"},
            {"geometry": _square(43.2, 34.7), "sourceStem": "narrative"},
            {"geometry": _square(43.9, 34.9), "sourceStem": "other_area"},
        ]
    )
    haz, report = build_hazards(frame)
    assert len(haz) == 2
    assert report.dropped["duplicate_reports_of_same_area"] == 2
    assert sorted(haz["n_source_reports"]) == [1, 3]
    merged = haz[haz["n_source_reports"] == 3].iloc[0]["source_stems"]
    assert set(merged.split("; ")) == {"completion", "coordinates", "narrative"}


def test_dedup_keeps_the_positive_record_over_an_unknown_one():
    """Deduplication must never discard the only evidence at a location."""
    frame = _completions(
        [
            {"geometry": _square(43.2, 34.7), "itemsFoundTotal": 0, "findings": None},
            {"geometry": _square(43.2, 34.7), "itemsFoundTotal": 4, "findings": [{"type": "IED", "quantity": 4}]},
        ]
    )
    haz, _ = build_hazards(frame)
    assert len(haz) == 1
    assert haz.iloc[0]["label_state"] == "positive"
    assert haz.iloc[0]["items_found"] == 4


def test_dedup_can_be_disabled():
    frame = _completions([{"geometry": _square(43.2, 34.7)}, {"geometry": _square(43.2, 34.7)}])
    assert len(build_hazards(frame, dedup=False)[0]) == 2


def test_empty_input_produces_an_empty_layer_not_a_crash():
    frame = _completions([{"geometry": _square(43.2, 34.7), "validationStatus": "fail"}])
    haz, _report = build_hazards(frame)
    assert len(haz) == 0
    assert list(haz.columns) == OUTPUT_COLUMNS + ["geometry"]


# --------------------------------------------------------------------------- output


def test_written_layer_carries_provenance_and_the_report(tmp_path):
    frame = _completions([{"geometry": _square(43.2, 34.7), "hazardId": "HZ-CI-1"}])
    haz, report = build_hazards(frame)
    out = tmp_path / "hazards.gpkg"
    write_hazards(haz, out, report)

    assert out.exists()
    written = gpd.read_file(out)
    assert (written[prov.PROVENANCE_FIELD] == "real").all()
    assert set(OUTPUT_COLUMNS).issubset(written.columns)

    sidecar = tmp_path / "hazards.import.json"
    assert sidecar.exists()
    payload = json.loads(sidecar.read_text())
    assert payload["provenance"] == "real"
    assert payload["stages"][0]["stage"] == "read"


def test_the_written_layer_is_what_the_pipeline_samples_from(tmp_path):
    """sample_positives only needs geometry and a CRS; assert it can consume our output."""
    import numpy as np

    from landrelease.sampling import sample_positives

    frame = _completions([{"geometry": _square(43.2, 34.7)}, {"geometry": _square(43.9, 34.9)}])
    haz, _ = build_hazards(frame)
    metric = haz.to_crs("EPSG:32638")
    points = sample_positives(metric, 2, np.random.default_rng(0))
    assert len(points) == 4
    assert points.geometry.within(metric.geometry.union_all().buffer(1e-6)).all()

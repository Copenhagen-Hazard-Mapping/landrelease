# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the corpus descriptive statistics.

The module is the evidence base for design decisions, so the tests pin the behaviours that
would silently corrupt that evidence: conflating 0 with NULL, dropping records without
saying so, and reporting a variogram range the data does not support.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from landrelease import corpus_stats as cs


def _feature(**props):
    ring = props.pop("_ring_coords", None)
    geometry = {"type": "Polygon", "coordinates": [ring]} if ring else None
    return {"type": "Feature", "geometry": geometry, "properties": props}


def _square(x, y, size=0.001):
    return [[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]


# --------------------------------------------------------------------------- loading


def test_load_corpus_counts_every_stage(tmp_path):
    clean = tmp_path / "clean.geojson"
    quar = tmp_path / "quar.geojson"
    clean.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    _feature(hazardId="A", _ring_coords=_square(43.0, 36.0)),
                    _feature(hazardId="B"),  # no geometry
                ],
            }
        )
    )
    quar.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    _feature(hazardId="C", _ring_coords=_square(43.1, 36.1)),
                ],
            }
        )
    )
    load = cs.load_corpus(clean, quar)
    assert load.n_features_read == 3
    assert load.n_without_geometry == 1
    assert len(load.records) == 3
    assert load.source_files[str(clean)] == 2


def test_filter_by_status_reports_what_it_dropped():
    frame = pd.DataFrame({"validationStatus": ["pass", "warn", "fail", "fail"]})
    kept, counts = cs.filter_by_status(frame)
    assert len(kept) == 2
    assert counts == {"before": 4, "after": 2, "by_status": {"fail": 2, "pass": 1, "warn": 1}}


def test_value_counts_keeps_null_visible():
    frame = pd.DataFrame({"g": ["a", "a", None]})
    assert cs.value_counts_with_null(frame, "g") == {"a": 2, "<NULL>": 1}


def test_flag_frequency_groups_by_mode_and_can_keep_detail():
    frame = pd.DataFrame(
        {"validationFlags": [["area_mismatch:computed=1,reported=2"], ["area_mismatch:computed=3,reported=4"], None]}
    )
    assert cs.flag_frequency(frame) == {"area_mismatch": 2}
    assert len(cs.flag_frequency(frame, strip_detail=False)) == 2


# --------------------------------------------------------------------------- labels


def test_zero_and_null_are_never_conflated():
    """The distinction the whole label design rests on."""
    frame = pd.DataFrame({"itemsFoundTotal": [0, 0, 3, None]})
    counts = cs.label_counts(frame)
    assert counts["zero"] == 2
    assert counts["positive"] == 1
    assert counts["null"] == 1
    assert counts["zero"] + counts["positive"] + counts["null"] == counts["total"]


def test_label_counts_on_a_column_that_does_not_exist():
    assert cs.label_counts(pd.DataFrame({"x": [1, 2]}))["null"] == 2


def test_report_status_reads_imsma_field_32():
    frame = pd.DataFrame(
        {
            "checkboxSelected": [
                {"p1_x351_y376": {"field": "3.2 reportStatus", "value": "complete"}},
                {"p1_x351_y394": {"field": "3.2 reportStatus", "value": "suspended"}},
                {"p1_x999_y999": {"field": None, "value": None}},  # unmapped marker
                None,
            ]
        }
    )
    status = cs.report_status(frame)
    assert status.iloc[0] == "complete" and status.iloc[1] == "suspended"
    assert status.isna().iloc[2] and status.isna().iloc[3]
    assert cs.report_status_distribution(frame) == {"<unknown>": 2, "complete": 1, "suspended": 1}


def test_evidential_subset_excludes_non_complete_and_unknown():
    frame = pd.DataFrame(
        {
            "checkboxSelected": [
                {"a": {"field": "3.2 reportStatus", "value": "complete"}},
                {"a": {"field": "3.2 reportStatus", "value": "cancelled"}},
                None,
            ]
        }
    )
    kept, counts = cs.evidential_subset(frame)
    assert len(kept) == 1
    assert counts == {"before": 3, "after": 1, "excluded_not_complete": 1, "excluded_unknown_status": 1}


# --------------------------------------------------------------------------- hazard class


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("IED", "IED"),
        ("ied", "IED"),
        ("MPC", "IED"),
        ("plastic jug", "IED"),
        ("UXO", "UXO"),
        ("fuze", "UXO"),
        ("RPG7", "UXO"),
        ("mortar 82m", "UXO"),
        ("IED UXO", "IED/UXO"),
        ("uxo ied", "IED/UXO"),
        ("ied-uxo", "IED/UXO"),
        ("VS50", "Mine"),
        ("AT mine", "Mine"),
        ("PRESURE PLATE", "Other"),
        ("IEDUXO", "Other"),
        ("", "Other"),
        (None, "Other"),
    ],
)
def test_harmonisation_matches_the_shared_vocabulary(raw, expected):
    assert cs.harmonize_fsd(raw) == expected


def test_unmapped_types_are_reported_not_swallowed():
    frame = pd.DataFrame(
        {
            "findings": [
                [{"type": "IED"}, {"type": "PRESURE PLATE"}],
                [{"type": "PRESURE PLATE"}],
            ]
        }
    )
    assert cs.unmapped_finding_types(frame) == {"PRESURE PLATE": 2}
    assert cs.finding_type_frequency(frame)["IED"] == 1


def test_arabic_detection_and_counting():
    assert cs.contains_arabic("عبوه ناسيفه")
    assert not cs.contains_arabic("PRESURE PLATE")
    assert not cs.contains_arabic(None)
    frame = pd.DataFrame({"findings": [[{"type": "قذائف هاون 120"}, {"type": "IED"}]]})
    assert cs.arabic_finding_types(frame) == {"قذائف هاون 120": 1}


def test_record_class_distinguishes_none_other_and_mixed():
    assert cs.record_hazard_class(None) == "none"
    assert cs.record_hazard_class([]) == "none"
    assert cs.record_hazard_class([{"type": "PRESURE PLATE"}]) == "Other"
    assert cs.record_hazard_class([{"type": "IED"}, {"type": "IED"}]) == "IED"
    assert cs.record_hazard_class([{"type": "IED"}, {"type": "UXO"}]) == "mixed"
    # an unmapped string alongside a known one must not create a spurious 'mixed'
    assert cs.record_hazard_class([{"type": "IED"}, {"type": "PRESURE PLATE"}]) == "IED"


def test_hazard_class_by_governorate_keeps_null_governorate():
    frame = pd.DataFrame({"findings": [[{"type": "IED"}], [{"type": "UXO"}]], "governorate": ["Governorate-1", None]})
    table = cs.hazard_class_by_governorate(frame)
    assert "<NULL>" in table.index


# --------------------------------------------------------------------------- geometry


def test_area_distribution_splits_building_from_area_scale():
    frame = pd.DataFrame({"areaComputed": [100.0, 500.0, 5000.0, 20000.0, None]})
    out = cs.area_distribution(frame)
    assert out["building_scale"]["n"] == 2
    assert out["area_scale"]["n"] == 2
    assert out["n_null"] == 1
    assert out["overall"]["min"] == 100.0 and out["overall"]["max"] == 20000.0


def test_residual_ratio_only_uses_the_independent_subset():
    frame = pd.DataFrame(
        {
            "areaCheckType": ["independent", "derived", "none"],
            "areaResidual": [10.0, 999.0, 999.0],
            "areaComputed": [100.0, 100.0, 100.0],
        }
    )
    assert cs.area_check_residual_ratio(frame).tolist() == [0.1]


def test_describe_numeric_reports_nulls_separately():
    out = cs.describe_numeric([1.0, 2.0, 3.0, None])
    assert out["n"] == 3 and out["n_null"] == 1 and out["p50"] == 2.0


# --------------------------------------------------------------------------- spatial


def test_ring_centroid_handles_closed_and_open_rings():
    closed = cs.ring_centroid(_square(0.0, 0.0))
    assert closed == pytest.approx((0.0005, 0.0005))
    assert cs.ring_centroid(None) is None
    assert cs.ring_centroid([[0, 0], [1, 1]]) is None


def test_nearest_neighbour_distances_keep_zeros():
    """Coincident records are a real property of the corpus, not noise to filter."""
    coords = np.array([[0.0, 0.0], [0.0, 0.0], [100.0, 0.0]])
    nn = cs.nearest_neighbour_distances(coords)
    assert nn.tolist() == pytest.approx([0.0, 0.0, 100.0])
    assert len(cs.nearest_neighbour_distances(np.zeros((1, 2)))) == 0


def test_duplicate_stats_find_the_largest_cluster():
    coords = np.array([[0.0, 0.0]] * 3 + [[5.0, 5.0]] * 2 + [[9.0, 9.0]])
    stats = cs.duplicate_coordinate_stats(coords)
    assert stats["n_points"] == 6
    assert stats["n_distinct_locations"] == 3
    assert stats["n_duplicate_groups"] == 2
    assert stats["n_duplicated_points"] == 5
    assert stats["largest_cluster"] == 3
    assert stats["cluster_size_histogram"] == {2: 1, 3: 1}


def test_variogram_of_a_binary_label_is_half_the_disagreement_rate():
    coords = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    values = [0, 1, 0]
    vg = cs.empirical_variogram(coords, values, bin_edges=[0.0, 15.0, 30.0])
    # pairs within 15 m: (0,1) differ, (1,2) differ -> gamma = 0.5
    assert vg.iloc[0]["n_pairs"] == 2
    assert vg.iloc[0]["semivariance"] == pytest.approx(0.5)
    # pair at 20 m: (0,2) agree -> gamma = 0
    assert vg.iloc[1]["n_pairs"] == 1
    assert vg.iloc[1]["semivariance"] == pytest.approx(0.0)


def test_variogram_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="disagree"):
        cs.empirical_variogram(np.zeros((3, 2)), [0, 1])


def test_sill_is_p_times_one_minus_p():
    assert cs.variogram_sill([0, 0, 1, 1]) == pytest.approx(0.25)
    assert cs.variogram_sill([1, 1, 1]) == pytest.approx(0.0)


def test_range_is_refused_when_the_variogram_is_pure_nugget():
    """Reporting a range here would be fitting structure that is not in the data."""
    vg = pd.DataFrame(
        {
            "lag_center_m": [100.0, 300.0, 600.0, 1200.0],
            "n_pairs": [100, 100, 100, 100],
            "semivariance": [0.25, 0.25, 0.25, 0.25],
        }
    )
    out = cs.estimate_variogram_range(vg, sill=0.25)
    assert out["range_m"] is None
    assert "no spatial structure" in out["reason"]


def test_range_is_refused_when_too_few_pairs():
    vg = pd.DataFrame({"lag_center_m": [100.0, 200.0], "n_pairs": [2, 3], "semivariance": [0.1, 0.2]})
    out = cs.estimate_variogram_range(vg, sill=0.25)
    assert out["range_m"] is None and "unresolved" in out["reason"]


def test_range_is_reported_when_structure_is_present():
    vg = pd.DataFrame(
        {
            "lag_center_m": [100.0, 300.0, 600.0, 1200.0],
            "n_pairs": [100, 100, 100, 100],
            "semivariance": [0.02, 0.08, 0.24, 0.25],
        }
    )
    out = cs.estimate_variogram_range(vg, sill=0.25)
    assert out["range_m"] == 600.0


# --------------------------------------------------------------------------- temporal


def test_temporal_distribution_counts_undated_records():
    frame = pd.DataFrame({"date": ["2024-01-05", "2024-06-30", "2025-02-01", None, "not-a-date"]})
    out = cs.temporal_distribution(frame)
    assert out["n_dated"] == 3 and out["n_undated"] == 2
    assert out["per_year"] == {2024: 2, 2025: 1}
    assert out["min_date"] == "2024-01-05" and out["max_date"] == "2025-02-01"


def test_temporal_split_is_refused_when_one_side_is_too_small():
    frame = pd.DataFrame({"date": ["2024-01-01"] * 100 + ["2025-01-01"] * 3})
    out = cs.temporal_split_feasibility(frame, min_test=30)
    assert out["feasible"] is False
    assert out["best_cut"] is None


def test_temporal_split_is_reported_when_feasible():
    frame = pd.DataFrame({"date": ["2023-01-01"] * 60 + ["2024-01-01"] * 60})
    out = cs.temporal_split_feasibility(frame, min_test=30)
    assert out["feasible"] is True
    assert out["best_cut"]["cut_year"] == 2024

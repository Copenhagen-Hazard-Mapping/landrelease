# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Record keys on sampled points: which hazard records each point belongs to.

Cross-validation groups on the source record as well as the block, so every point must say which
records it came from. Positives name their record; ``hard_50`` negatives their nearest record(s),
every tie kept; ``zero_land`` points the ``zero`` records they fall inside; every other negative an
empty list. Every scene is built by hand in metres, so each expected key can be read off the
coordinates.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import box

from landrelease import records, sampling

CRS = "EPSG:32638"


def _layer(polygons, ids=None, states=None) -> gpd.GeoDataFrame:
    """A hazard layer; ``ids`` fills `source_id` when given, ``states`` fills `label_state`."""
    data = {}
    if ids is not None:
        data[records.RECORD_ID_COL] = list(ids)
    data[sampling.LABEL_STATE_COL] = list(states) if states is not None else ["positive"] * len(polygons)
    return gpd.GeoDataFrame(data, geometry=list(polygons), crs=CRS)


def _study(half=10_000) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[box(-half, -half, half, half)], crs=CRS)


def _keys(frame) -> list[list[str]]:
    return [list(k) for k in frame[sampling.RECORDS_COL]]


A = box(0, 0, 100, 100)
B = box(1000, 0, 1100, 100)


def test_each_positive_carries_its_own_record_and_no_other():
    got = sampling.sample_positives(_layer([A, B], ids=["A", "B"]), 2, np.random.default_rng(3))

    in_a = got.geometry.within(A).to_numpy()
    assert [k for k, a in zip(_keys(got), in_a) if a] == [["A"], ["A"]]
    assert [k for k, a in zip(_keys(got), in_a) if not a] == [["B"], ["B"]]


def test_nearest_records_keeps_every_tie():
    """(550, 50) is 450 m from both A and B; (150, 50) is 50 m from A and 850 m from B."""
    points = shapely.points([550.0, 150.0], [50.0, 50.0])

    assert records.nearest_records(points, _layer([A, B], ids=["A", "B"])) == [["A", "B"], ["A"]]


def test_only_the_50_m_ring_is_keyed_and_the_wider_rings_carry_no_record():
    got = sampling.sample_hard_negatives(
        _layer([A], ids=["A"]), _study(), [50, 500, 5000], None, 30, np.random.default_rng(5)
    )
    by_source = {s: _keys(got[got[sampling.SOURCE_COL] == s]) for s in ("hard_50", "hard_500", "hard_5000")}

    assert by_source["hard_50"] == [["A"]] * 10
    assert by_source["hard_500"] == [[]] * 10
    assert by_source["hard_5000"] == [[]] * 10


def test_a_hard_50_negative_is_keyed_to_an_unknown_record_when_that_is_nearest():
    """The whole layer is searched, not only the records that may supply positives."""
    layer = _layer([A, B], ids=["A", "U"], states=["positive", "unknown"])
    got = sampling.sample_hard_negatives(layer, _study(), [50], None, 40, np.random.default_rng(5))

    assert {k for key in _keys(got) for k in key} == {"A", "U"}
    assert all(len(key) == 1 for key in _keys(got)), "the two records are 900 m apart, so no 50 m point ties"


def test_random_negatives_carry_an_empty_list_never_a_null():
    got = sampling.sample_random_negatives(_study(), None, 5, np.random.default_rng(1))

    assert _keys(got) == [[]] * 5


def test_a_zero_land_point_inside_two_overlapping_zero_records_carries_both():
    """Z1 = [0, 200] x [0, 100], Z2 = [100, 300] x [0, 100]; grid centres at x = 25 ... 275, y = 25, 75."""
    layer = _layer([box(0, 0, 200, 100), box(100, 0, 300, 100)], ids=["Z1", "Z2"], states=["zero", "zero"])
    got = sampling.sample_zero_land(layer, _study(), 25.0, 50.0)
    keyed = sorted(zip(got.geometry.x.round(6), got.geometry.y.round(6), map(tuple, _keys(got))))

    assert keyed == [
        (25.0, 25.0, ("Z1",)),
        (25.0, 75.0, ("Z1",)),
        (75.0, 25.0, ("Z1",)),
        (75.0, 75.0, ("Z1",)),
        (125.0, 25.0, ("Z1", "Z2")),
        (125.0, 75.0, ("Z1", "Z2")),
        (175.0, 25.0, ("Z1", "Z2")),
        (175.0, 75.0, ("Z1", "Z2")),
        (225.0, 25.0, ("Z2",)),
        (225.0, 75.0, ("Z2",)),
        (275.0, 25.0, ("Z2",)),
        (275.0, 75.0, ("Z2",)),
    ]


def test_a_layer_without_source_id_keys_by_row_position():
    layer = _layer([A, B])

    assert records.record_ids(layer).tolist() == ["0", "1"]
    got = sampling.sample_positives(layer, 1, np.random.default_rng(3))
    assert sorted(_keys(got)) == [["0"], ["1"]]


def test_a_null_source_id_is_refused_naming_the_count():
    layer = _layer([A, B], ids=["A", None])

    with pytest.raises(ValueError, match=r"1 of 2 hazard record\(s\) have no 'source_id'"):
        records.record_ids(layer)


def test_samples_parquet_round_trips_the_record_keys(scene):
    samples = sampling.build_samples(scene)
    sampling.save_samples(samples, scene)
    loaded = pd.read_parquet(scene.path("samples"))

    assert [list(k) for k in loaded[sampling.RECORDS_COL]] == _keys(samples)
    assert any(len(k) for k in _keys(samples)), "the scene must key something, or this test proves nothing"

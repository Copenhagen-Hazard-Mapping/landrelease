# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Out-of-fold evaluation, group 3: the coverage curve, the budget table and the in-sample label.

The hand-built scene is a 10 x 10 grid of 100 m cells. Cell ``j * 10 + i`` is centred on
``(50 + 100 i, 50 + 100 j)`` and scores ``1 - position / 100``, so the ranking is the position
order and every cut-off is known. One `positive` record covers cells 0, 1, 10 and 11; one
`unknown` record cells 55 and 65; one `zero` record cell 99.
"""

from __future__ import annotations

import json
import re
from itertools import pairwise
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from sklearn.metrics import average_precision_score, roc_auc_score

from landrelease import areal, oof_metrics
from landrelease.pipeline import Pipeline

CRS = "EPSG:32638"
STEP = 100.0
N = 10


def _grid() -> gpd.GeoDataFrame:
    i, j = np.meshgrid(np.arange(N), np.arange(N))
    x = 50.0 + STEP * i.ravel()
    y = 50.0 + STEP * j.ravel()
    return gpd.GeoDataFrame({"cell_id": np.arange(N * N), "x": x, "y": y}, geometry=gpd.points_from_xy(x, y), crs=CRS)


def _hazards() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"source_id": ["p1", "u1", "z1"], "label_state": ["positive", "unknown", "zero"]},
        geometry=[shapely.box(0, 0, 200, 200), shapely.box(500, 500, 600, 700), shapely.box(900, 900, 1000, 1000)],
        crs=CRS,
    )


def _score() -> np.ndarray:
    return 1.0 - np.arange(N * N) / 100.0


def _samples() -> pd.DataFrame:
    """Three positives and two negatives, each placed in a cell."""
    return pd.DataFrame({"label": [1, 1, 1, 0, 0], "probability": [0.995, 0.97, 0.5, 0.92, 0.3]})


SAMPLE_CELLS = np.array([0, 1, 50, 70, 80])


def _cells():
    grid = _grid()
    hazards = _hazards()
    return oof_metrics.hazard_cells(areal.cell_squares(grid, STEP), hazards, hazards["source_id"].to_numpy())


def _table(mixed=None, threshold=0.4):
    grid, hazards = _grid(), _hazards()
    return oof_metrics.budget_table(
        grid,
        _score(),
        hazards,
        _cells(),
        _samples(),
        SAMPLE_CELLS,
        step_m=STEP,
        threshold=threshold,
        mixed=np.zeros(N * N, dtype=bool) if mixed is None else mixed,
    )


# --------------------------------------------------------------------------- cut-offs


def test_a_budget_flags_exactly_its_cell_count_ties_broken_by_cell_position():
    assert oof_metrics.budget_count(0.05, 70) == 4  # 3.5 rounds half up
    assert oof_metrics.budget_count(0.01, 7_000_676) == 70_007
    order = oof_metrics.rank_order(np.array([0.5, 0.9, 0.5, np.nan, 0.5]))
    assert order.tolist() == [1, 0, 2, 4]  # the unscored cell is not ranked at all


def test_each_table_rows_areal_columns_equal_the_areal_metrics_at_its_cut_off():
    grid, hazards, score = _grid(), _hazards(), _score()
    for row in _table():
        expected = areal.areal_metrics(grid, score, hazards, step_m=STEP, threshold=row["cut_off"])
        for key in oof_metrics.AREAL_KEYS:
            assert row[key] == expected[key], (row["row"], key)


def test_the_threshold_row_flags_every_cell_at_or_above_the_threshold():
    threshold_row = _table(threshold=0.4)[-1]
    assert threshold_row["row"] == "threshold"
    assert threshold_row["n_flagged"] == int((_score() >= 0.4).sum()) == 61
    assert [row["n_flagged"] for row in _table()[:-1]] == [1, 2, 5, 10]


def test_pod_and_far_rate_per_row_from_the_out_of_fold_samples_at_the_rows_cut_off():
    rows = _table()
    assert [row["cut_off"] for row in rows] == pytest.approx([1.0, 0.99, 0.96, 0.91, 0.4])
    assert [row["pod"] for row in rows] == pytest.approx([0.0, 1 / 3, 2 / 3, 2 / 3, 1.0])
    assert [row["far_rate"] for row in rows] == pytest.approx([0.0, 0.0, 0.0, 0.5, 0.5])


def test_pooled_roc_and_pr_auc_are_sklearns_over_the_concatenated_probabilities():
    samples = _samples()
    out = oof_metrics.threshold_free(samples)
    assert out["roc_auc"] == roc_auc_score(samples["label"], samples["probability"])
    assert out["pr_auc"] == average_precision_score(samples["label"], samples["probability"])
    assert out["positive_share"] == pytest.approx(0.6)
    assert out["n_samples"] == 5


def test_the_curve_never_falls_reaches_every_target_and_agrees_with_the_table():
    curve = oof_metrics.coverage_curve(_score(), _cells(), SAMPLE_CELLS, threshold=0.4)
    columns = [curve["points_captured"], *curve["polygons_touched"].values(), *curve["hazard_area_covered"].values()]
    for values in columns:
        assert all(b >= a for a, b in pairwise(values))
        assert values[-1] == pytest.approx(1.0)
    assert curve["area_share"][-1] == pytest.approx(1.0)

    for row in _table()[:-1]:
        at = curve["n_flagged"].index(row["n_flagged"])
        assert curve["hazard_area_covered"]["targets"][at] == pytest.approx(row["hazard_area_flagged_share"])
        assert curve["hazard_area_covered"]["positive"][at] == pytest.approx(row["positive_area_covered_share"])
        for state, counts in row["polygon_pod"]["by_label_state"].items():
            assert curve["polygons_touched"][state][at] == pytest.approx(counts["value"])


def test_lift_is_the_positive_area_captured_over_the_area_flagged():
    five = _table()[2]
    assert five["area_budget"] == 0.05
    assert five["positive_area_covered_share"] == pytest.approx(0.5)  # cells 0 and 1 of four
    assert five["lift"] == pytest.approx(10.0)  # 0.5 / 0.05


def test_the_mixed_excluded_columns_leave_mixed_cells_out_of_ground_and_samples():
    mixed = np.zeros(N * N, dtype=bool)
    mixed[0] = True
    one, two = _table(mixed=mixed)[:2]

    assert one["hazard_area_flagged_share"] == pytest.approx(1 / 6)  # cell 0 of 4 + 2 cells of targets
    assert one["polygon_pod"]["value"] == pytest.approx(0.5)
    assert one["mixed_excluded"]["n_cells_excluded"] == 1
    assert one["mixed_excluded"]["hazard_area_flagged_share"] == 0.0
    assert one["mixed_excluded"]["polygon_pod"]["value"] == 0.0
    # at 2 %, cells 0 and 1 are flagged; without cell 0 and its sample, pod is 0 of the 2 left
    assert two["pod"] == pytest.approx(1 / 3)
    assert two["mixed_excluded"]["pod"] == 0.0
    assert two["mixed_excluded"]["polygon_pod"]["by_label_state"]["positive"]["value"] == 1.0


# --------------------------------------------------------------------------- through predict


@pytest.fixture
def predicted(scene):
    pipe = Pipeline(scene)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    pipe.run_predict()
    return scene


def test_the_areal_artefact_states_it_is_in_sample(predicted):
    payload = json.loads(predicted.path("areal_metrics").read_text())
    assert payload["basis"].startswith("in-sample")


def _oof_section() -> str:
    text = (Path(__file__).resolve().parents[1] / "docs" / "metrics.md").read_text()
    start = text.index("## `oof_metrics.json`")
    end = text.find("\n## ", start + 1)
    return text[start : end if end > 0 else None]


def _documented(section: str) -> set[str]:
    return set(re.findall(r"^\| `([^`]+)`", section, flags=re.MULTILINE))


def test_every_key_of_the_out_of_fold_artefact_has_a_row_in_the_metrics_doc(predicted):
    payload = json.loads(predicted.path("oof_metrics").read_text())
    assert payload["schema"] == "landrelease/oof_metrics/1"
    assert payload["run_id"] == json.loads(predicted.path("metrics").read_text())["run_id"]

    model = next(iter(payload["models"].values()))
    row = model["table"][0]
    keys = (
        set(payload) - set(oof_metrics.HEADER_KEYS)
        | set(model)
        | set(model["threshold_free"])
        | set(row)
        | set(row["mixed_excluded"])
        | set(model["curve"])
    )
    missing = sorted(keys - _documented(_oof_section()))
    assert not missing, f"docs/metrics.md has no row for {missing}"

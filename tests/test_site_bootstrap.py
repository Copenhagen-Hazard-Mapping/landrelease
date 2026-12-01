# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The bootstrap over sites (:mod:`landrelease.site_bootstrap`) on hand-made tables.

Pinned (the Gate 2 plan, item 1): reproducible for its fixed seed; with every site and group drawn once it gives the
point estimate; capture and PoD are the resampled sites' sums; a group drawn twice counts its samples twice. The
check against a repeat's ``oof_metrics.json`` is in ``test_repeats.py``.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from sklearn.metrics import average_precision_score, roc_auc_score

from landrelease import areal, field_map, oof, oof_metrics
from landrelease import site_bootstrap as SB
from landrelease.field_config import FieldCfg

CRS, STEP, N = "EPSG:32638", 100.0, 10


def _sites(model: str = "m") -> pd.DataFrame:
    """Three sites: ground 1, 3 and 0 (a site of another state); flagged ground and detection per row."""
    frame = pd.DataFrame({"model": model, "inside": [True, True, False], "ground_m2": [1.0, 3.0, 0.0]})
    for i, row in enumerate(SB.ROWS):
        frame[f"covered_{row}"] = [min(1.0, 0.2 * (i + 1)), min(3.0, 0.5 * (i + 1)), 0.0]
        frame[f"detected_{row}"] = [i >= 1, i >= 3, False]
    return frame


def _samples(model: str = "m") -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = pd.DataFrame(
        {
            "model": model,
            "sample_id": range(8),
            "label": [1, 0, 1, 0, 1, 0, 0, 1],
            "probability": [0.9, 0.2, 0.6, 0.7, 0.4, 0.1, 0.3, 0.8],
        }
    )
    folds = pd.DataFrame({"sample_id": range(8), "group": [0, 0, 1, 1, 2, 2, 3, 3]})
    return samples, folds


def _surface() -> oof_metrics.OofSurface:
    """A 10 x 10 grid of 100 m cells scored by position; two overlapping positive records, an unknown and a zero one.

    Two cells are unscored, one of them under the first positive record, so the assessed area matters.
    """
    i, j = np.meshgrid(np.arange(N), np.arange(N))
    x, y = 50.0 + STEP * i.ravel(), 50.0 + STEP * j.ravel()
    grid = gpd.GeoDataFrame({"cell_id": np.arange(N * N), "x": x, "y": y}, geometry=gpd.points_from_xy(x, y), crs=CRS)
    boxes = [(0, 0, 200, 200), (150, 150, 350, 250), (500, 500, 600, 700), (900, 900, 1000, 1000)]
    hazards = gpd.GeoDataFrame(
        {"_record_id": ["p1", "p2", "u1", "z1"], "label_state": ["positive", "positive", "unknown", "zero"]},
        geometry=[shapely.box(*b) for b in boxes],
        crs=CRS,
    )
    cells = oof_metrics.hazard_cells(areal.cell_squares(grid, STEP), hazards, hazards["_record_id"].to_numpy())
    score = 1.0 - np.arange(N * N) / 100.0
    score[[1, 40]] = np.nan
    rules = pd.DataFrame({"rule": oof.RECORD, "fold": np.zeros(N * N, dtype=np.int64)})
    samples = pd.DataFrame(
        {
            "model": "m",
            "label": [1, 1, 1, 0, 0],
            "probability": [0.995, 0.97, 0.5, 0.92, 0.3],
            "x": x[[0, 2, 50, 70, 80]],
            "y": y[[0, 2, 50, 70, 80]],
        }
    )
    return oof_metrics.OofSurface(grid, hazards, cells, rules, {"m": score}, samples, [])


@pytest.mark.parametrize("threshold", [0.4, 0.95])
def test_every_site_drawn_once_gives_the_reports_capture_and_polygon_pod(threshold):
    surface = _surface()
    table = oof_metrics.report(surface, step_m=STEP, threshold=threshold)["models"]["m"]["table"]
    sites = SB.site_table(surface, threshold)
    assert len(sites) == 3 and sites["inside"].tolist() == [True, True, True]  # p1, p2, u1; released land is no site
    # the union, overlap counted once, less the unscored cell under p1: 40,000 + 20,000 - 2,500 - 10,000 m2
    assert sites["ground_m2"].sum() == pytest.approx(47_500.0, abs=1e-6)
    figures = SB.site_figures(sites, np.ones((1, len(sites)), dtype=np.int64))
    for name, row in zip(SB.ROWS, table, strict=True):
        assert figures[f"capture_{name}"]["point"] == pytest.approx(row["positive_area_covered_share"], abs=1e-12)
        assert figures[f"polygon_pod_{name}"]["point"] == pytest.approx(row["polygon_pod"]["value"], abs=1e-12)


LIMITS = (0.02, 0.05, 0.10)


@pytest.mark.parametrize("limits", [LIMITS, (0.03, 0.08, 0.2)])
def test_every_site_drawn_once_gives_what_each_field_map_class_held(limits):
    """Owner, 2026-11-26: the field map's band takes the bootstrap of what each class held (area-share rule)."""
    surface = _surface()
    artefact = oof_metrics.report(surface, step_m=STEP, threshold=0.4)
    plan = field_map.class_plan(field_map.read_curve(artefact, "m"), FieldCfg(limits=list(limits)))
    sites = SB.site_table(surface, 0.4, limits)
    # every target record's ground, positive or not, overlaps once, less the unscored cells: p1, p2 and u1
    assert sites["targets_ground_m2"].sum() == pytest.approx(47_500.0 + 20_000.0, abs=1e-6)
    figures = SB.class_figures(sites, np.ones((1, len(sites)), dtype=np.int64), limits)
    assert [f["point"] for f in figures] == pytest.approx([c.held for c in plan.classes], abs=1e-12)
    assert sum(f["point"] for f in figures) == pytest.approx(1.0)


def _class_sites() -> pd.DataFrame:
    """Two sites of ground 1 and 3: the first all in class 1, the second half in class 2 and half in class 4."""
    return pd.DataFrame(
        {
            "model": "m",
            "targets_ground_m2": [1.0, 3.0],
            SB.class_column(0.02): [1.0, 0.0],
            SB.class_column(0.05): [1.0, 1.5],
            SB.class_column(0.10): [1.0, 1.5],
        }
    )


def test_what_each_class_held_follows_the_drawn_sites():
    figures = SB.class_figures(_class_sites(), np.array([[1, 1], [2, 0], [0, 2]]), LIMITS)
    assert [f["point"] for f in figures] == pytest.approx([0.25, 0.375, 0.0, 0.375])
    # draws (2, 0) and (0, 2): class 1 held 1 or 0; class 2 held 0 or 0.5
    assert (figures[0]["low"], figures[0]["high"]) == pytest.approx((0.025, 0.975))
    assert (figures[1]["low"], figures[1]["high"]) == pytest.approx((0.0125, 0.4875))
    assert figures[2]["low"] == figures[2]["high"] == 0.0


def test_a_site_table_without_the_class_columns_of_these_limits_is_refused():
    with pytest.raises(ValueError, match="class columns"):
        SB.class_figures(_class_sites(), np.ones((1, 2), dtype=np.int64), (0.02, 0.05, 0.2))
    assert not any(c.startswith("targets_") for c in SB.site_table(_surface(), 0.4).columns)


def test_every_site_drawn_once_gives_the_point_estimate():
    sites = _sites()
    figures = SB.site_figures(sites, np.ones((1, 3), dtype=np.int64))
    assert figures["capture_budget_1"]["point"] == pytest.approx((0.2 + 0.5) / 4.0)
    assert figures["capture_threshold"]["point"] == pytest.approx((1.0 + 2.5) / 4.0)
    assert figures["polygon_pod_budget_1"]["point"] == 0.0
    assert figures["polygon_pod_budget_5"]["point"] == 0.5  # one of the two sites inside the assessed area
    assert figures["polygon_pod_budget_10"]["point"] == 1.0


def test_a_site_drawn_twice_counts_twice():
    figures = SB.site_figures(_sites(), np.array([[1, 1, 1], [2, 0, 1]]))
    # the draw (2, 0, 1): ground 2, flagged ground 0.4 at 1 %; PoD at 5 % 2 of 2
    assert figures["capture_budget_1"]["low"] == pytest.approx(0.2)
    assert figures["polygon_pod_budget_5"]["low"] == 1.0


def test_a_draw_with_no_ground_is_undefined_and_left_out():
    figures = SB.site_figures(_sites(), np.array([[1, 1, 1], [0, 0, 3], [0, 3, 0]]))
    assert figures["capture_budget_1"]["undefined_draws"] == 1
    assert figures["capture_budget_1"]["low"] == figures["capture_budget_1"]["high"] == pytest.approx(0.5 / 3.0)


def test_a_group_drawn_twice_counts_its_samples_twice():
    samples, _ = _samples()
    group_index = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    figures = SB.group_figures(samples, np.array([[1, 1, 1, 1], [2, 0, 1, 1]]), group_index)
    assert figures["roc_auc"]["point"] == pytest.approx(roc_auc_score(samples["label"], samples["probability"]))
    assert figures["pr_auc"]["point"] == pytest.approx(
        average_precision_score(samples["label"], samples["probability"])
    )
    repeated = pd.concat([samples.iloc[[0, 1, 0, 1]], samples.iloc[4:]])
    assert figures["roc_auc"]["low"] == pytest.approx(roc_auc_score(repeated["label"], repeated["probability"]))
    assert figures["pr_auc"]["low"] == pytest.approx(
        average_precision_score(repeated["label"], repeated["probability"])
    )


def test_the_bootstrap_is_reproducible_and_the_same_draws_serve_every_model():
    sites = pd.concat([_sites("a"), _sites("b")], ignore_index=True)
    samples, folds = _samples("a")
    samples = pd.concat([samples, samples.assign(model="b")], ignore_index=True)
    first, second = SB.intervals(sites, samples, folds, draws=200), SB.intervals(sites, samples, folds, draws=200)
    assert first == second
    assert first["models"]["a"] == first["models"]["b"]
    assert first["seed"] == SB.SEED and first["draws"] == 200
    low, high = first["models"]["a"]["roc_auc"]["low"], first["models"]["a"]["roc_auc"]["high"]
    assert low <= first["models"]["a"]["roc_auc"]["point"] <= high and low < high


def test_the_first_draw_is_the_data_and_the_rest_resample_with_replacement():
    counts = SB._counts(5, 50, SB.SITES_STREAM)
    assert counts.shape == (51, 5) and (counts[0] == 1).all() and (counts.sum(axis=1) == 5).all()
    assert (counts[1:] != 1).any()
    assert np.array_equal(counts, SB._counts(5, 50, SB.SITES_STREAM))
    assert not np.array_equal(counts, SB._counts(5, 50, SB.GROUPS_STREAM))


def test_a_sample_without_a_group_is_refused():
    samples, folds = _samples()
    with pytest.raises(ValueError, match="no group"):
        SB.intervals(_sites(), samples, folds.iloc[:-1], draws=10)

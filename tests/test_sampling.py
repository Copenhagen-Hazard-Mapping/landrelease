# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from landrelease import io, sampling


def _hazard_union(cfg):
    samples = sampling.build_samples(cfg)
    hazards = io.read_vec(cfg.path("hazards"), crs=str(samples.crs))
    return samples, hazards.geometry.union_all()


def test_positives_lie_inside_hazards(scene):
    samples, hazard_union = _hazard_union(scene)
    pos = samples[samples[sampling.LABEL_COL] == 1]
    assert len(pos) == scene.synthetic.n_hazards * scene.sampling.positives_per_polygon
    assert pos.geometry.within(hazard_union.buffer(1e-6)).all()


def test_dataset_is_balanced_and_labelled_by_strategy(scene):
    samples = sampling.build_samples(scene)
    assert set(samples[sampling.LABEL_COL].unique()) == {0, 1}
    n_pos = int((samples[sampling.LABEL_COL] == 1).sum())
    n_neg = int((samples[sampling.LABEL_COL] == 0).sum())
    assert n_neg == n_pos * scene.sampling.negatives_per_positive

    sources = set(samples[sampling.SOURCE_COL].unique())
    expected = {"positive", "random"} | {f"hard_{int(b)}" for b in scene.sampling.hard_buffers_m}
    assert sources == expected
    assert set(samples[sampling.KIND_COL].unique()) == {"positive", "random", "hard"}


def test_negatives_respect_exclusion_buffer(scene):
    samples, hazard_union = _hazard_union(scene)
    neg = samples[samples[sampling.LABEL_COL] == 0]
    dists = neg.geometry.distance(hazard_union)
    assert (dists >= scene.sampling.exclusion_buffer_m - 1e-6).all()


def test_ring_line_negatives_sit_at_their_nominal_buffer_distance(scene):
    """This is what makes a per-buffer dataset mean what its name says."""
    samples, hazard_union = _hazard_union(scene)
    for buffer_m in scene.sampling.hard_buffers_m:
        rows = samples[samples[sampling.SOURCE_COL] == sampling.hard_source(buffer_m)]
        assert len(rows) > 0
        dists = rows.geometry.distance(hazard_union).to_numpy()
        # shapely approximates the buffer arc with segments, so points fall marginally inside
        # the true offset circle; 0.5% covers the default quadrant resolution.
        assert np.allclose(dists, buffer_m, rtol=5e-3), f"{buffer_m} m ring: {dists.min()}..{dists.max()}"
        assert (rows[sampling.BUFFER_COL] == buffer_m).all()


def test_annulus_mode_bounds_distance_from_above(scene):
    cfg = dataclasses.replace(scene, sampling=dataclasses.replace(scene.sampling, hard_mode="annulus"))
    samples, hazard_union = _hazard_union(cfg)
    hard = samples[samples[sampling.KIND_COL] == "hard"]
    assert len(hard) > 0
    dists = hard.geometry.distance(hazard_union)
    assert (dists <= max(cfg.sampling.hard_buffers_m) + 1e-6).all()


def test_hard_strategy_uses_only_hard_negatives(scene):
    cfg = dataclasses.replace(scene, sampling=dataclasses.replace(scene.sampling, strategy="hard"))
    samples = sampling.build_samples(cfg)
    neg = samples[samples[sampling.LABEL_COL] == 0]
    assert (neg[sampling.KIND_COL] == "hard").all()
    # every configured buffer contributes
    assert len(set(neg[sampling.SOURCE_COL])) == len(cfg.sampling.hard_buffers_m)


def test_random_strategy_only_random_negatives(scene):
    cfg = dataclasses.replace(scene, sampling=dataclasses.replace(scene.sampling, strategy="random"))
    samples = sampling.build_samples(cfg)
    neg = samples[samples[sampling.LABEL_COL] == 0]
    assert (neg[sampling.SOURCE_COL] == "random").all()


def test_hybrid_respects_the_random_fraction(scene):
    samples = sampling.build_samples(scene)
    neg = samples[samples[sampling.LABEL_COL] == 0]
    share = (neg[sampling.SOURCE_COL] == "random").mean()
    assert share == pytest.approx(scene.sampling.random_fraction, abs=0.05)


def test_samples_are_written_in_a_metric_crs(scene):
    samples = sampling.build_samples(scene)
    from landrelease import crs as crs_mod

    metric, units = crs_mod.describe(str(samples.crs))
    assert metric and units == "metre"


def test_sampling_is_deterministic(scene):
    a = sampling.build_samples(scene)
    b = sampling.build_samples(scene)
    assert np.allclose(a["x"].to_numpy(), b["x"].to_numpy())
    assert np.allclose(a["y"].to_numpy(), b["y"].to_numpy())


def test_shortfall_is_redistributed_across_buffers(scene):
    """A buffer that runs out of room must not silently unbalance the dataset."""
    tight = dataclasses.replace(
        scene.sampling, strategy="hard", hard_buffers_m=[100, 500, 2000], ring_spacing_m=500, negatives_per_positive=1
    )
    samples = sampling.build_samples(dataclasses.replace(scene, sampling=tight))
    n_pos = int((samples[sampling.LABEL_COL] == 1).sum())
    n_neg = int((samples[sampling.LABEL_COL] == 0).sum())
    assert n_neg == n_pos


def test_split_counts_is_exact_and_even():
    assert sampling._split_counts(10, 3) == [4, 3, 3]
    assert sum(sampling._split_counts(101, 7)) == 101
    assert sampling._split_counts(5, 0) == []


def test_save_load_roundtrip_preserves_crs(scene):
    samples = sampling.build_samples(scene)
    sampling.save_samples(samples, scene)
    loaded = sampling.load_samples(scene)
    assert len(loaded) == len(samples)
    assert str(loaded.crs) == str(samples.crs)
    assert np.allclose(loaded["x"].to_numpy(), samples["x"].to_numpy())
    assert loaded.geometry.geom_type.eq("Point").all()


def test_allocate_by_capacity_fills_up_to_the_total():
    # even split when nothing is constrained
    assert sampling.allocate_by_capacity(9, [100, 100, 100]) == [3, 3, 3]
    # a saturated bucket hands its remainder to the others
    assert sampling.allocate_by_capacity(9, [1, 100, 100]) == [1, 4, 4]
    assert sum(sampling.allocate_by_capacity(9, [2, 2, 100])) == 9
    # and the allocation stops at the joint capacity rather than looping forever
    assert sampling.allocate_by_capacity(50, [2, 3]) == [2, 3]
    assert sampling.allocate_by_capacity(5, []) == []
    assert sampling.allocate_by_capacity(0, [10]) == [0]


def test_allocate_never_exceeds_capacity():
    rng = np.random.default_rng(0)
    for _ in range(50):
        caps = rng.integers(0, 20, size=int(rng.integers(1, 6))).tolist()
        total = int(rng.integers(0, 60))
        alloc = sampling.allocate_by_capacity(total, caps)
        assert all(a <= c for a, c in zip(alloc, caps))
        assert sum(alloc) == min(total, sum(caps))


def test_hard_negatives_are_never_duplicated(scene):
    """Redistribution must draw from the untaken candidates, not re-draw the whole pool."""
    tight = dataclasses.replace(
        scene.sampling,
        strategy="hard",
        # a coarse chainage starves the small rings, so the quota must be redistributed
        ring_spacing_m=2000,
        negatives_per_positive=2,
    )
    samples = sampling.build_samples(dataclasses.replace(scene, sampling=tight))
    negatives = samples[samples[sampling.LABEL_COL] == 0]
    counts = negatives[sampling.SOURCE_COL].value_counts()
    assert counts.nunique() > 1, "the fixture must actually saturate a ring and redistribute"

    coords = list(zip(negatives["x"].round(6), negatives["y"].round(6)))
    assert len(set(coords)) == len(coords), "the same location was sampled twice"


def test_rejection_sampling_is_uniform_over_a_concave_polygon():
    """A sampler that forgot to reject would leave mass in the notch of an L-shape."""
    from scipy import stats
    from shapely.geometry import Polygon

    shape = Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    points = sampling._uniform_points_in(shape, 20000, np.random.default_rng(0))
    assert len(points) == 20000
    assert all(shape.contains(p) for p in points)

    xy = np.array([(p.x, p.y) for p in points])
    observed = [
        int(((xy[:, 0] < 4) & (xy[:, 1] < 4)).sum()),
        int(((xy[:, 0] >= 4) & (xy[:, 1] < 4)).sum()),
        int((xy[:, 1] >= 4).sum()),
    ]
    areas = np.array([16.0, 24.0, 24.0])
    expected = areas / areas.sum() * len(xy)
    assert stats.chisquare(observed, expected).pvalue > 0.01, f"not uniform: {observed} vs {expected}"


def test_chainage_points_are_evenly_spaced():
    from shapely.geometry import box

    xs, ys = sampling._chainage_points(box(0, 0, 100, 100).boundary, 10.0)
    assert len(xs) == 40  # a 400 m perimeter at 10 m spacing
    gaps = np.hypot(np.diff(xs), np.diff(ys))
    assert np.allclose(gaps, 10.0)


def test_interior_fallback_returns_distinct_interior_points():
    """Used when rejection sampling gives up; repeating one location would duplicate a row."""
    from shapely.geometry import Polygon

    shapes = {
        "sliver": Polygon([(0, 0), (20000, 0), (20000, 0.01), (0, 0.01)]),
        "square": Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
        "with_hole": Polygon([(0, 0), (30, 0), (30, 30), (0, 30)], [[(10, 10), (20, 10), (20, 20), (10, 20)]]),
        "concave": Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]),
    }
    for name, shape in shapes.items():
        points = sampling._interior_fallback(shape, 3)
        assert len(points) == 3, f"{name}: got {len(points)}"
        assert len({(p.x, p.y) for p in points}) == 3, f"{name}: duplicate locations"
        assert all(shape.contains(p) for p in points), f"{name}: a point escaped the polygon"

    assert sampling._interior_fallback(shapes["square"], 0) == []
    single = sampling._interior_fallback(shapes["square"], 1)
    assert len(single) == 1 and shapes["square"].contains(single[0])


def test_sample_positives_falls_back_without_duplicating(monkeypatch):
    """Force the rejection sampler to fail so the fallback branch actually runs."""
    import geopandas as gpd
    from shapely.geometry import Polygon

    monkeypatch.setattr(sampling, "_uniform_points_in", lambda *a, **k: [])
    shape = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    layer = gpd.GeoDataFrame(geometry=[shape, shape], crs="EPSG:32642")
    out = sampling.sample_positives(layer, 2, np.random.default_rng(0))

    assert len(out) == 4
    assert len({(p.x, p.y) for p in out.geometry}) == 2, "each polygon must give 2 distinct points"
    assert out.geometry.within(shape.buffer(1e-9)).all()
    assert (out[sampling.LABEL_COL] == 1).all()


def test_empty_and_null_hazard_polygons_are_skipped():
    import geopandas as gpd
    from shapely.geometry import Polygon

    layer = gpd.GeoDataFrame(geometry=[Polygon(), Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])], crs="EPSG:32642")
    out = sampling.sample_positives(layer, 2, np.random.default_rng(0))
    assert len(out) == 2  # only the real polygon contributed


# --------------------------------------------------------- the recorded split (fold and block)


def test_the_sampling_stage_records_a_fold_and_block_for_every_sample(scene):
    """The split is a fact on disk: no consumer has to recompute which rows were tested together."""
    from landrelease.pipeline import Pipeline

    samples = Pipeline(scene).run_sampling()

    assert sampling.BLOCK_COL in samples.columns and sampling.FOLD_COL in samples.columns
    assert len(samples[sampling.BLOCK_COL]) == len(samples)
    assert samples[sampling.BLOCK_COL].notna().all() and samples[sampling.FOLD_COL].notna().all()
    assert samples[sampling.BLOCK_COL].min() == 0, "block ids are dense from zero"
    for block, rows in samples.groupby(sampling.BLOCK_COL):
        assert rows[sampling.FOLD_COL].nunique() == 1, f"block {block} is split across folds"


def test_the_recorded_fold_is_the_one_cross_validation_would_use(scene):
    from landrelease.evaluation import fold_labels
    from landrelease.pipeline import Pipeline

    samples = Pipeline(scene).run_sampling()
    expected = fold_labels(
        samples[sampling.BLOCK_COL].to_numpy(), samples[sampling.LABEL_COL], scene.evaluation.n_splits
    )
    assert (samples[sampling.FOLD_COL].to_numpy() == expected).all()


def test_the_fold_and_block_columns_survive_the_parquet_round_trip(scene):
    from landrelease.pipeline import Pipeline

    written = Pipeline(scene).run_sampling()
    read_back = sampling.load_samples(scene)

    for column in (sampling.BLOCK_COL, sampling.FOLD_COL):
        assert (read_back[column].to_numpy() == written[column].to_numpy()).all()
    assert read_back[sampling.FOLD_COL].dtype.kind == "i", "a fold id is an integer, including -1"


def test_the_split_is_exported_as_geojson_beside_the_samples(scene):
    from landrelease import io
    from landrelease.pipeline import Pipeline

    samples = Pipeline(scene).run_sampling()
    path = scene.path("splits")

    assert path.exists() and path.suffix == ".geojson"
    export = io.read_vec(path)
    assert len(export) == len(samples)
    assert {sampling.FOLD_COL, sampling.BLOCK_COL, sampling.LABEL_COL, "sample_id"} <= set(export.columns)
    assert (
        export.sort_values("sample_id")[sampling.FOLD_COL].to_numpy() == samples[sampling.FOLD_COL].to_numpy()
    ).all()
    assert (path.parent / "splits.crs.txt").read_text().strip() == str(samples.crs)


def test_training_folds_on_the_recorded_blocks_rather_than_recomputing_them(scene, caplog):
    """Re-anchoring the grid on the surviving rows would let one sample set fold two ways."""
    import logging

    from landrelease.pipeline import Pipeline

    pipe = Pipeline(scene)
    features = pipe.run_features(pipe.run_sampling())
    assert sampling.BLOCK_COL in features.columns, "the block must reach the feature table"

    groups = pipe._block_groups(features)
    assert (groups == features[sampling.BLOCK_COL].to_numpy()).all()

    with caplog.at_level(logging.WARNING):
        fallback = pipe._block_groups(features.drop(columns=[sampling.BLOCK_COL]))
    assert len(fallback) == len(features)
    assert "re-run `sample`" in caplog.text.lower() or "re-run `sample`" in caplog.text

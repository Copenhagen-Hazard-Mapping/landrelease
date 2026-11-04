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
        samples[sampling.GROUP_COL].to_numpy(), samples[sampling.LABEL_COL], scene.evaluation.n_splits
    )
    assert (samples[sampling.FOLD_COL].to_numpy() == expected).all()


def test_the_fold_and_block_columns_survive_the_parquet_round_trip(scene):
    from landrelease.pipeline import Pipeline

    written = Pipeline(scene).run_sampling()
    read_back = sampling.load_samples(scene)

    for column in (sampling.BLOCK_COL, sampling.GROUP_COL, sampling.FOLD_COL):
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
    assert {sampling.FOLD_COL, sampling.BLOCK_COL, sampling.GROUP_COL, sampling.LABEL_COL, "sample_id"} <= set(
        export.columns
    )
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
    assert sampling.GROUP_COL in features.columns, "the group must reach the feature table"

    groups = pipe._block_groups(features)
    assert (groups == features[sampling.GROUP_COL].to_numpy()).all()

    with caplog.at_level(logging.WARNING):
        blocks_only = pipe._block_groups(features.drop(columns=[sampling.GROUP_COL]))
    assert (blocks_only == features[sampling.BLOCK_COL].to_numpy()).all()
    assert "before record grouping" in caplog.text
    caplog.clear()

    with caplog.at_level(logging.WARNING):
        fallback = pipe._block_groups(features.drop(columns=[sampling.GROUP_COL, sampling.BLOCK_COL]))
    assert len(fallback) == len(features)
    assert "re-run `sample`" in caplog.text.lower() or "re-run `sample`" in caplog.text


# ---------------------------------------------------------------------- negatives on released land
#
# A `zero` polygon is released land: it records no evidence of contamination, so it supplies
# negatives of its own - stratum `zero_land` - on a regular grid at the hard-negative spacing,
# never within the exclusion buffer of any non-zero polygon. They are added to the hybrid set,
# not substituted for any of it.


def _zero_layer(polygons, states, crs="EPSG:32638"):
    import geopandas as gpd

    return gpd.GeoDataFrame({sampling.LABEL_STATE_COL: list(states)}, geometry=list(polygons), crs=crs)


def _study(crs="EPSG:32638", half=10_000):
    import geopandas as gpd
    from shapely.geometry import box

    return gpd.GeoDataFrame(geometry=[box(-half, -half, half, half)], crs=crs)


def _xy(frame):
    return sorted(zip(frame.geometry.x.round(6), frame.geometry.y.round(6)))


def test_zero_land_negatives_sit_on_the_grid_inside_a_zero_polygon():
    """A 200 m x 100 m `zero` polygon at a 50 m spacing: the eight cell centres, and nothing else."""
    from shapely.geometry import box

    hazards = _zero_layer([box(0, 0, 200, 100)], ["zero"])
    got = sampling.sample_zero_land(hazards, _study(), 25.0, 50.0)

    assert _xy(got) == [(x, y) for x in (25.0, 75.0, 125.0, 175.0) for y in (25.0, 75.0)]
    assert set(got[sampling.LABEL_COL]) == {0}
    assert set(got[sampling.SOURCE_COL]) == {sampling.ZERO_LAND}
    assert set(got[sampling.KIND_COL]) == {sampling.ZERO_LAND}
    assert set(got[sampling.LABEL_STATE_COL]) == {"zero"}
    assert got[sampling.BUFFER_COL].isna().all()
    assert sampling.ZERO_LAND == "zero_land"


def test_zero_land_keeps_the_exclusion_buffer_of_any_non_zero_polygon():
    """An `unknown` neighbour from x = 140: x = 175 falls inside it, x = 125 within 25 m of it.

    The four points at x = 25 and 75 remain. The neighbour's state does not matter - any
    non-zero polygon is excluded ground, whatever the positive policy admits.
    """
    from shapely.geometry import box

    hazards = _zero_layer([box(0, 0, 200, 100), box(140, 0, 400, 100)], ["zero", "unknown"])
    got = sampling.sample_zero_land(hazards, _study(), 25.0, 50.0)

    assert _xy(got) == [(25.0, 25.0), (25.0, 75.0), (75.0, 25.0), (75.0, 75.0)]


def test_zero_land_stays_inside_the_study_area():
    from shapely.geometry import box

    hazards = _zero_layer([box(0, 0, 200, 100)], ["zero"])
    got = sampling.sample_zero_land(hazards, _study(half=100), 25.0, 50.0)

    assert _xy(got) == [(25.0, 25.0), (25.0, 75.0), (75.0, 25.0), (75.0, 75.0)]


def test_a_layer_without_zero_records_supplies_no_zero_land():
    from shapely.geometry import box

    plain = _zero_layer([box(0, 0, 200, 100)], ["positive"]).drop(columns=[sampling.LABEL_STATE_COL])
    positive = _zero_layer([box(0, 0, 200, 100)], ["positive"])

    assert len(sampling.sample_zero_land(plain, _study(), 25.0, 50.0)) == 0
    assert len(sampling.sample_zero_land(positive, _study(), 25.0, 50.0)) == 0


def _with_a_zero_polygon(scene):
    """Mark the scene's first hazard polygon `zero` and the rest `positive`; return that polygon."""
    hazards = io.read_vec(scene.path("hazards"))
    hazards[sampling.LABEL_STATE_COL] = ["zero"] + ["positive"] * (len(hazards) - 1)
    io.write_vec(hazards, scene.path("hazards"))
    return hazards


def _zero_land_on(cfg, fraction=0.25):
    """The config with the stratum switched on: the code default and both YAML files say 0.0."""
    return dataclasses.replace(cfg, sampling=dataclasses.replace(cfg.sampling, zero_land_fraction=fraction))


def test_hybrid_adds_zero_land_on_top_of_the_negatives_it_already_draws(scene):
    hazards = _with_a_zero_polygon(scene)
    samples = sampling.build_samples(_zero_land_on(scene))

    zero_land = samples[samples[sampling.SOURCE_COL] == sampling.ZERO_LAND]
    others = samples[(samples[sampling.LABEL_COL] == 0) & (samples[sampling.SOURCE_COL] != sampling.ZERO_LAND)]
    n_pos = int((samples[sampling.LABEL_COL] == 1).sum())
    released = hazards.to_crs(samples.crs).geometry.iloc[0]

    assert len(zero_land) > 0
    assert zero_land.geometry.within(released).all()
    assert len(others) == n_pos * scene.sampling.negatives_per_positive, "added, not substituted"


def test_only_hybrid_draws_zero_land(scene):
    _with_a_zero_polygon(scene)
    on = _zero_land_on(scene)
    for strategy in ("random", "hard"):
        cfg = dataclasses.replace(on, sampling=dataclasses.replace(on.sampling, strategy=strategy))
        samples = sampling.build_samples(cfg)
        assert sampling.ZERO_LAND not in set(samples[sampling.SOURCE_COL]), strategy


# ---------------------------------------------------------------------- the zero_land cap
#
# Amendment of 2026-09-23: `zero_land` is capped at `sampling.zero_land_fraction` of the quota
# negatives, drawn at random from the grid points with the project seed above the cap, all kept
# below it.

GRID_8 = [(x, y) for x in (25.0, 75.0, 125.0, 175.0) for y in (25.0, 75.0)]


def _released_200_by_100():
    from shapely.geometry import box

    return _zero_layer([box(0, 0, 200, 100)], ["zero"])


def test_the_cap_draws_that_many_distinct_grid_points():
    got = sampling.sample_zero_land(_released_200_by_100(), _study(), 25.0, 50.0, 3, np.random.default_rng(7))

    assert len(got) == 3
    assert set(_xy(got)) <= set(GRID_8)
    assert len(set(_xy(got))) == 3


def test_the_capped_draw_is_reproducible_under_the_seed():
    first = sampling.sample_zero_land(_released_200_by_100(), _study(), 25.0, 50.0, 3, np.random.default_rng(7))
    again = sampling.sample_zero_land(_released_200_by_100(), _study(), 25.0, 50.0, 3, np.random.default_rng(7))

    assert _xy(first) == _xy(again)


def test_below_the_cap_every_grid_point_is_kept_in_grid_order():
    for cap in (8, 50):
        got = sampling.sample_zero_land(_released_200_by_100(), _study(), 25.0, 50.0, cap, np.random.default_rng(7))
        assert list(zip(got.geometry.x, got.geometry.y)) == GRID_8, cap


def test_a_cap_of_zero_draws_none():
    got = sampling.sample_zero_land(_released_200_by_100(), _study(), 25.0, 50.0, 0, np.random.default_rng(7))
    assert len(got) == 0


def test_build_samples_caps_zero_land_at_the_configured_fraction_of_the_quota(scene):
    hazards = _with_a_zero_polygon(scene)
    scene = _zero_land_on(scene)
    samples = sampling.build_samples(scene)

    n_pos = int((samples[sampling.LABEL_COL] == 1).sum())
    n_neg = n_pos * scene.sampling.negatives_per_positive
    boundary = io.read_vec(scene.path("boundary"), crs=samples.crs)
    grid = sampling.sample_zero_land(
        hazards.to_crs(samples.crs), boundary, scene.sampling.exclusion_buffer_m, scene.sampling.ring_spacing_m
    )
    cap = round(n_neg * scene.sampling.zero_land_fraction)
    zero_land = samples[samples[sampling.SOURCE_COL] == sampling.ZERO_LAND]
    quota = samples[(samples[sampling.LABEL_COL] == 0) & (samples[sampling.SOURCE_COL] != sampling.ZERO_LAND)]

    assert cap > 0, "a cap of 0 draws nothing, and this test would prove nothing"
    assert len(grid) > cap, "the scene must make the cap bind, or this test proves nothing"
    assert len(zero_land) == cap
    assert set(_xy(zero_land)) <= set(_xy(grid))
    assert len(quota) == n_neg, "added, not substituted"


def test_the_cap_leaves_the_quota_negatives_untouched(scene):
    """The cap draws after the random negatives, so changing it moves no other sample."""
    _with_a_zero_polygon(scene)
    runs = []
    for fraction in (0.25, 1.0):
        cfg = dataclasses.replace(scene, sampling=dataclasses.replace(scene.sampling, zero_land_fraction=fraction))
        samples = sampling.build_samples(cfg)
        runs.append(_xy(samples[samples[sampling.SOURCE_COL] != sampling.ZERO_LAND]))

    assert runs[0] == runs[1]


def test_a_hazard_layer_without_a_crs_is_refused_unless_declared(scene):
    """Sampling used to give such a layer the working CRS without a word (L-15)."""
    import geopandas as gpd

    hazards = io.read_vec(scene.path("hazards"), repair=False)
    io.write_vec(
        gpd.GeoDataFrame(hazards.drop(columns="geometry"), geometry=hazards.geometry.to_numpy()), scene.path("hazards")
    )
    with pytest.raises(io.MissingCRSError, match=r"hazards\.\w+ has no CRS.*paths\.crs"):
        sampling.build_samples(scene)
    declared = dataclasses.replace(scene, paths=dataclasses.replace(scene.paths, crs={"hazards": "EPSG:32642"}))
    assert len(sampling.build_samples(declared)) > 0

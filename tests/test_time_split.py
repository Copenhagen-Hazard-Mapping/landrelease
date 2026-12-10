# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The test by time (owner, 2026-12-09): train on the records dated up to a cut year, rank the region, and measure
how much of the later records' ground the ranking finds. Synthetic data only.

Pinned here: which record plays which part; the guard that fails the command when a later or undated record enters
the sampling or the distance; a region where later sites lie next to earlier ones (the baseline does well) and one
where they follow a feature far away (the forest does well, the baseline does not); the command end to end on the
synthetic scene, writing its own folder and nothing of the run.

Added 2026-12-10: the zones (a region where the forest beats chance beyond 5 km, one where it must not), ``zoned``
equal to ``nearest_positive`` at the budgets its first zone fills, and the sampling variants: the same positives and
number of negatives, no hard negative nearer than the largest ring under ``far-rings``, none on a ring under
``random``, and the guard under each.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import numpy as np
import pandas as pd
import pytest
import shapely
import yaml
from conftest import _small_config_dict
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier

from landrelease import cell_features, cli, oof_metrics, records, sampling
from landrelease import time_metrics as TM
from landrelease import time_split as TS
from landrelease import time_zones as TZ
from landrelease.config import load_config
from landrelease.digest import sha256
from landrelease.pipeline import Pipeline
from landrelease.sampling import LABEL_COL, RECORDS_COL, SOURCE_COL

STEP = 100.0


# --------------------------------------------------------------------------- who plays which part


def test_each_record_gets_its_part_from_its_year_state_and_the_cut():
    states = np.array(["positive", "positive", "positive", "zero", "zero", "unknown", "positive", "undeclared"])
    years = pd.array([2010, 2014, 2015, 2012, 2016, 2010, None, 2020], dtype="Int64")
    positive = np.array([True, True, True, False, False, False, True, True])
    roles = TS.roles(states, positive, years, 2014)
    assert roles.tolist() == [
        TS.TRAIN,
        TS.TRAIN,  # the cut year is training
        TS.TEST,
        TS.KNOWN,  # dated up to the cut, not positive: the sampler knows it (released land, rings)
        TS.LATER,  # dated after the cut, not positive: neither trained on nor tested, its ground stays ranked
        TS.EXCLUDED,  # unknown state, whatever its year
        TS.EXCLUDED,  # undated
        TS.TEST,  # no state declared counts as the sampler counts it: positive
    ]
    assert TS.sampler_roles() == (TS.TRAIN, TS.KNOWN)


# --------------------------------------------------------------------------- the guard


def _samples(keys: list[list[str]], labels: list[int]) -> pd.DataFrame:
    return pd.DataFrame({RECORDS_COL: keys, LABEL_COL: labels})


ROLES = {"a": TS.TRAIN, "b": TS.KNOWN, "c": TS.TEST, "d": TS.EXCLUDED, "e": TS.LATER}


def test_the_guard_passes_samples_and_distances_of_records_known_at_the_cut():
    TS.require_known_at_cut(_samples([["a"], ["b"], []], [1, 0, 0]), ROLES, ["a"])


@pytest.mark.parametrize(
    ("keys", "labels", "distance", "what"),
    [
        ([["c"]], [1], ["a"], "sampling"),  # a test record supplies a positive
        ([["d"]], [0], ["a"], "sampling"),  # an undated record keys a ring negative
        ([["e"]], [0], ["a"], "sampling"),  # a later record the sampler should not know
        ([["b"]], [1], ["a"], "positive"),  # a positive from a record that is no training positive
        ([["a"]], [1], ["a", "c"], "distance"),  # a test record in the distance
        ([["a"]], [1], ["d"], "distance"),  # an undated record in the distance
    ],
)
def test_the_guard_fails_when_a_later_or_undated_record_enters(keys, labels, distance, what):
    with pytest.raises(TS.LeakError, match=what):
        TS.require_known_at_cut(_samples(keys, labels), ROLES, distance)


# --------------------------------------------------------------------------- two synthetic regions


class _Forest:
    """The forest as the command fits it, on a plain frame: fit, then the probability of the hazard class."""

    def __init__(self, seed: int, columns: list[str]):
        self.columns = columns
        self.model = RandomForestClassifier(n_estimators=60, min_samples_leaf=2, random_state=seed)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> _Forest:
        self.model.fit(X[self.columns].to_numpy(), y)
        return self

    def positive_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.columns].to_numpy())[:, 1]


def _square(x: float, y: float, side: float) -> shapely.Polygon:
    return shapely.box(x - side / 2, y - side / 2, x + side / 2, y + side / 2)


def _scene(nx: int, ny: int, feature: np.ndarray, train: list, test: list, rng: np.random.Generator) -> TM.Scene:
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    x, y = (i.ravel() + 0.5) * STEP, (j.ravel() + 0.5) * STEP
    cells = pd.DataFrame({"f": feature, "noise_1": rng.normal(size=len(x)), "noise_2": rng.normal(size=len(x))})
    squares = shapely.box(x - STEP / 2, y - STEP / 2, x + STEP / 2, y + STEP / 2)
    inside = shapely.intersects(squares, shapely.union_all(train))
    negatives = rng.choice(np.flatnonzero(~inside), size=4 * int(inside.sum()), replace=False)
    rows = np.concatenate([np.flatnonzero(inside), negatives])
    samples = cells.iloc[rows].reset_index(drop=True).assign(**{LABEL_COL: (np.arange(len(rows)) < inside.sum())})
    return TM.Scene(
        x=x,
        y=y,
        step_m=STEP,
        features=cells,
        usable=np.ones(len(x), dtype=bool),
        population=rng.poisson(1.0, size=len(x)).astype(float),
        train=np.asarray(train, dtype=object),
        test=np.asarray(test, dtype=object),
        excluded=np.zeros(0, dtype=object),
        test_years=np.full(len(test), 2018.0),
        test_devices=np.ones(len(test)),
        samples=samples.astype({LABEL_COL: int}),
        columns=["f", "noise_1", "noise_2"],
        static_columns=None,
    )


def test_where_later_sites_lie_next_to_earlier_ones_the_baseline_does_well():
    rng = np.random.default_rng(3)
    centres = rng.uniform(1000, 5000, size=(25, 2))
    train = [_square(cx, cy, 200) for cx, cy in centres]
    test = [_square(cx + 200, cy, 200) for cx, cy in centres]  # beside each earlier site
    scene = _scene(60, 60, rng.normal(size=3600), train, test, rng)
    doc = TM.run(scene, [42, 1], _Forest, bootstrap_seed=42, draws=100)
    nearest, forest = (doc["summary"][name]["capture_mean"]["mean"] for name in (TM.NEAREST, TM.FOREST))
    assert nearest > 0.3 and nearest > forest + 0.15
    assert doc["summary"][TM.CHANCE]["capture_5"]["mean"] == pytest.approx(0.05, abs=0.002)
    assert doc["breakdowns"]["distance"][0]["label"] == "under 1 km"
    assert doc["breakdowns"]["distance"][0]["n_records"] == 25


def test_where_later_sites_follow_a_feature_far_away_the_forest_does_well_and_the_baseline_does_not():
    rng = np.random.default_rng(4)
    nx, ny = 120, 60
    j = np.meshgrid(np.arange(nx), np.arange(ny))[1]
    stripe = (j.ravel() % 10 == 0).astype(float)  # one row in ten: the feature the sites follow
    rows = np.arange(10, 60, 10) * STEP + STEP / 2  # the stripe rows
    train = [_square(x, y, 80) for x in np.arange(300, 2500, 400) for y in rows]
    test = [_square(x, y, 80) for x in np.arange(9500, 11800, 400) for y in rows]  # 7 km and more away
    scene = _scene(nx, ny, stripe + rng.normal(0, 0.05, size=nx * ny), train, test, rng)
    doc = TM.run(scene, [42, 1], _Forest, bootstrap_seed=42, draws=100)
    forest, nearest = (doc["summary"][name]["capture_mean"]["mean"] for name in (TM.FOREST, TM.NEAREST))
    assert forest > 0.25 and nearest < 0.02 and forest > nearest + 0.2
    pair = doc["pairs"][f"{TM.FOREST} - {TM.NEAREST}"]["capture_mean"]
    assert pair["mean"] > 0.2 and pair["same_sign"] == 2
    boot = doc["bootstrap"]["pairs"][f"{TM.FOREST} - {TM.NEAREST}"]["capture_mean"]
    assert boot["low"] > 0
    far = {row["label"]: row for row in doc["breakdowns"]["distance"]}["over 5 km"]
    assert far["n_records"] == len(test) and far[TM.FOREST]["capture_mean"] > far[TM.NEAREST]["capture_mean"]


def test_the_ranked_ground_leaves_out_the_cells_known_at_the_cut_and_the_excluded_ground():
    rng = np.random.default_rng(0)
    train = [_square(1000, 1000, 300)]
    test = [_square(1100, 1000, 300), _square(3000, 3000, 100)]  # the first overlaps the training record
    scene = _scene(40, 40, rng.normal(size=1600), train, test, rng)
    scene = dataclasses.replace(scene, excluded=np.asarray([_square(3000, 3000, 100)], dtype=object))
    ground = TM.ground_of(scene)
    known = shapely.intersects(TM.squares(scene), shapely.union_all(train + [_square(3000, 3000, 100)]))
    assert ground.n == int((~known).sum())
    # the test ground left: the first record's strip beyond the training record's cells (x 1200-1250), none of the
    # second's, which the excluded ground covers
    assert ground.cell_ground.sum() == pytest.approx(50.0 * 300.0)
    assert ground.records_with_ground == 1


# --------------------------------------------------------------------------- the command


def _config(root) -> object:
    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest"]
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    path = root / "configs" / "run.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(d))
    return path


@pytest.fixture(scope="module")
def scene_run(tmp_path_factory):
    logging.disable(logging.WARNING)
    try:
        root = tmp_path_factory.mktemp("time_split")
        path = _config(root)
        cfg = load_config(path)
        pipe = Pipeline(cfg)
        pipe.generate_synthetic()
        pipe.run_all()
        cell_features.build(cfg)
        hazards = TS.read_hazards(cfg)
        ids = records.record_ids(hazards)
        years = pd.array([2010, 2016, 2012, None] * (len(ids) // 4) + [2011] * (len(ids) % 4), dtype="Int64")
        devices = pd.array([0, 1] * (len(ids) // 2) + [1] * (len(ids) % 2), dtype="Int64")
        table = pd.DataFrame({"record_id": ids, "record_year": years, "record_devices": devices})
        table["record_site_share"] = 1.0
        years_path = root / "data" / "processed" / "record_years.parquet"
        table.to_parquet(years_path, index=False)
        return path, cfg, years_path
    finally:
        logging.disable(logging.NOTSET)


def _argv(path, years_path, name: str, *rest: str) -> list[str]:
    head = ["time-split", "--config", str(path), "--record-years", str(years_path), "--cut-year", "2014"]
    return [*head, "--seeds", "42,1", "--set-name", name, "--draws", "50", *rest]


def test_the_command_writes_its_own_folder_and_changes_nothing_of_the_run(scene_run, capsys):
    path, cfg, years_path = scene_run
    watched = [cfg.path(key) for key in ("samples", "features", "metrics", "oof_metrics", "hazards")]
    before = [sha256(p) for p in watched]
    assert cli.main(_argv(path, years_path, "t14")) == 0
    assert [sha256(p) for p in watched] == before
    folder = TS.output_dir(cfg, "t14")
    doc = json.loads((folder / TS.DOCUMENT).read_text())
    assert doc["cut_year"] == 2014 and doc["seeds"] == [42, 1]
    assert doc["counts"]["records"][TS.TRAIN] > 0 and doc["counts"]["records"][TS.TEST] > 0
    assert doc["counts"]["records"][TS.EXCLUDED] > 0
    assert set(doc["summary"]) >= {TM.FOREST, TM.NEAREST, TM.COMBINED, TM.POPULATION, TM.CHANCE, TM.STATIC}
    assert doc["static_dropped"] == ["dist_conflicts", "conflict_deaths"]
    out = capsys.readouterr().out
    assert "forest_static drops dist_conflicts, conflict_deaths" in out
    assert "pair random_forest - nearest_positive" in out and "bootstrap over sites, seed 42" in out
    assert str(cfg.root) not in out
    assert cli.main(_argv(path, years_path, "t14")) == 1  # never over an existing folder


def test_the_command_fails_when_a_test_record_enters_the_sampling(scene_run, monkeypatch):
    path, cfg, years_path = scene_run
    monkeypatch.setattr(TS, "sampler_roles", lambda: (TS.TRAIN, TS.KNOWN, TS.TEST))  # the sampler sees the test set
    assert cli.main(_argv(path, years_path, "leak")) == 1
    assert not TS.output_dir(cfg, "leak").exists()


def test_the_command_refuses_a_year_table_of_another_layer_and_a_bootstrap_seed_not_run(scene_run, tmp_path):
    path, cfg, years_path = scene_run
    other = tmp_path / "other.parquet"
    pd.read_parquet(years_path).iloc[1:].to_parquet(other, index=False)
    assert cli.main(_argv(path, other, "other")) == 1
    assert cli.main(_argv(path, years_path, "boot", "--bootstrap-seed", "7")) == 1
    assert not TS.output_dir(cfg, "other").exists() and not TS.output_dir(cfg, "boot").exists()


# --------------------------------------------------------------------------- zones and "zoned" (owner, 2026-12-10)


def test_a_cell_falls_in_the_zone_of_its_distance_to_the_nearest_training_record():
    distance = np.array([0.0, 999.0, 1000.0, 4999.0, 5000.0, np.inf])
    assert TZ.zone_of(distance, (1000.0, 5000.0)).tolist() == [0, 0, 1, 1, 2, 2]
    assert TZ.labels((1000.0, 5000.0)) == ["under 1 km", "1 to 5 km", "over 5 km"]
    assert TZ.labels((500.0, 2500.0, 10000.0)) == ["under 0.5 km", "0.5 to 2.5 km", "2.5 to 10 km", "over 10 km"]
    for bad in [(), (5000.0, 1000.0), (0.0, 1000.0), (1000.0, np.inf)]:
        with pytest.raises(ValueError, match="zone edges"):
            TZ.check_edges(bad)


def _far_zone(doc: dict) -> dict:
    return {row["label"]: row for row in doc["zones"]}["over 5 km"]


def test_inside_the_far_zone_the_forest_beats_chance_where_later_sites_follow_a_feature():
    rng = np.random.default_rng(4)
    nx, ny = 120, 60
    j = np.meshgrid(np.arange(nx), np.arange(ny))[1]
    stripe = (j.ravel() % 10 == 0).astype(float)
    rows = np.arange(10, 60, 10) * STEP + STEP / 2
    train = [_square(x, y, 80) for x in np.arange(300, 2500, 400) for y in rows]
    test = [_square(x, y, 80) for x in np.arange(9500, 11800, 400) for y in rows]
    scene = _scene(nx, ny, stripe + rng.normal(0, 0.05, size=nx * ny), train, test, rng)
    doc = TZ.run(scene, [42, 1], _Forest, bootstrap_seed=42, draws=200, edges=TM.EDGES_M)
    far = _far_zone(doc)
    assert far["cells"] > 0 and far["test_ground_share"] == pytest.approx(1.0)
    forest, chance = (far["summary"][s]["capture_mean"]["mean"] for s in (TM.FOREST, TM.CHANCE))
    assert forest > chance + 0.2
    assert far["bootstrap"]["capture_mean"]["low"] > 0  # forest minus chance, over sites, seed 42
    near = {row["label"]: row for row in doc["zones"]}["under 1 km"]
    assert near["test_ground_km2"] == 0 and near["summary"][TM.FOREST]["capture_mean"]["mean"] is None
    assert sum(row["cells"] for row in doc["zones"]) == doc["counts"]["ranked_cells"]
    assert sum(row["cells_share"] for row in doc["zones"]) == pytest.approx(1.0)


def test_inside_the_far_zone_the_forest_does_not_beat_chance_where_later_sites_follow_nothing():
    rng = np.random.default_rng(5)
    nx, ny = 120, 60
    train = [_square(x, y, 80) for x in np.arange(300, 2500, 400) for y in np.arange(1050, 5100, 1000)]
    later = rng.uniform([7500, 500], [11500, 5500], size=(60, 2))  # 5 km and more away, on no feature
    test = [_square(x, y, 80) for x, y in later]
    scene = _scene(nx, ny, rng.normal(size=nx * ny), train, test, rng)
    doc = TZ.run(scene, [42, 1], _Forest, bootstrap_seed=42, draws=200, edges=TM.EDGES_M)
    far = _far_zone(doc)
    forest, chance = (far["summary"][s]["capture_mean"]["mean"] for s in (TM.FOREST, TM.CHANCE))
    assert abs(forest - chance) < 0.05
    assert not far["bootstrap"]["capture_mean"]["low"] > 0


def test_zoned_equals_nearest_positive_at_every_budget_the_first_zone_fills():
    rng = np.random.default_rng(6)
    centres = rng.uniform(500, 5500, size=(12, 2))
    train = [_square(cx, cy, 200) for cx, cy in centres]
    test = [_square(cx + 300, cy, 200) for cx, cy in centres] + [_square(5800, 5800, 200)]
    scene = _scene(60, 60, rng.normal(size=3600), train, test, rng)
    ground = TM.ground_of(scene)
    values = TM.scores(scene, ground, [42, 1], _Forest, TM.EDGES_M[0])
    for seed, scored in values.items():
        distance = -scored[TM.NEAREST]
        near = int((distance < TM.EDGES_M[0]).sum())
        assert np.all(scored[TM.ZONED][distance < TM.EDGES_M[0]] > scored[TM.ZONED][distance >= TM.EDGES_M[0]].max())
        zoned, nearest = TM.flags(scored[TM.ZONED], seed), TM.flags(scored[TM.NEAREST], seed)
        filled = [i for i, b in enumerate(oof_metrics.BUDGETS) if oof_metrics.budget_count(b, ground.n) <= near]
        assert filled == [0, 1, 2, 3]  # the scene's first zone fills every budget
        for i in filled:
            assert np.array_equal(zoned[i], nearest[i])
        rest = distance >= TM.EDGES_M[0]  # beyond the first zone, the forest's order
        assert np.array_equal(rankdata(scored[TM.ZONED][rest]), rankdata(scored[TM.FOREST][rest]))


def test_the_pairs_are_zoned_against_both_and_combined_stays_in_the_table_only():
    rng = np.random.default_rng(3)
    centres = rng.uniform(1000, 5000, size=(10, 2))
    train = [_square(cx, cy, 200) for cx, cy in centres]
    test = [_square(cx + 200, cy, 200) for cx, cy in centres]
    doc = TZ.run(_scene(60, 60, rng.normal(size=3600), train, test, rng), [42, 1], _Forest, 42, 50, TM.EDGES_M)
    expected = {f"{TM.ZONED} - {TM.NEAREST}", f"{TM.ZONED} - {TM.FOREST}", f"{TM.FOREST} - {TM.NEAREST}"}
    assert set(doc["pairs"]) >= expected and set(doc["bootstrap"]["pairs"]) >= expected
    assert not any(TM.COMBINED in pair for pair in [*doc["pairs"], *doc["bootstrap"]["pairs"]])
    assert TM.COMBINED in doc["summary"] and TM.ZONED in doc["summary"]
    assert [row["label"] for row in doc["breakdowns"]["distance"]] == ["under 1 km", "1 to 5 km", "over 5 km"]


# --------------------------------------------------------------------------- the sampling variants


def _hard(samples: pd.DataFrame) -> pd.DataFrame:
    return samples[samples[SOURCE_COL].astype(str).str.startswith("hard_")]


def test_the_variants_keep_the_positives_and_the_number_of_negatives(scene_run):
    cfg = scene_run[1]
    drawn = {v: sampling.build_samples(TS.sampling_variant(cfg, v)) for v in TS.NEGATIVES}
    assert TS.sampling_variant(cfg, TS.AS_CONFIGURED) is cfg
    positives = {v: s.loc[s[LABEL_COL] == 1, ["x", "y"]].to_numpy() for v, s in drawn.items()}
    negatives = {v: int((s[LABEL_COL] == 0).sum()) for v, s in drawn.items()}
    assert all(np.array_equal(p, positives[TS.AS_CONFIGURED]) for p in positives.values())
    assert len(set(negatives.values())) == 1 and negatives[TS.AS_CONFIGURED] > 0


def test_far_rings_draw_no_hard_negative_nearer_than_the_largest_distance_and_random_none_on_a_ring(scene_run):
    cfg = scene_run[1]
    hazards = shapely.union_all(TS.read_hazards(cfg).geometry.to_numpy())
    largest = max(cfg.sampling.hard_buffers_m)

    def nearest(samples: pd.DataFrame) -> np.ndarray:
        return shapely.distance(shapely.points(samples["x"], samples["y"]), hazards)

    configured = _hard(sampling.build_samples(cfg))
    assert nearest(configured).min() < largest / 2  # as configured, the near rings are drawn
    far = sampling.build_samples(TS.sampling_variant(cfg, TS.FAR_RINGS))
    assert len(_hard(far)) == len(configured)
    assert nearest(_hard(far)).min() >= 0.99 * largest  # the offset line's arcs are drawn as chords
    assert set(_hard(far)[SOURCE_COL]) == {sampling.hard_source(largest)}
    assert int((far[SOURCE_COL] == sampling.RANDOM).sum()) > 0  # the random share as configured
    random = sampling.build_samples(TS.sampling_variant(cfg, TS.RANDOM_NEGATIVES))
    assert _hard(random).empty
    assert set(random.loc[random[LABEL_COL] == 0, SOURCE_COL]) == {sampling.RANDOM}


def test_far_rings_are_refused_in_annulus_mode_and_an_unknown_variant_anywhere(scene_run):
    cfg = scene_run[1]
    annulus = dataclasses.replace(cfg, sampling=dataclasses.replace(cfg.sampling, hard_mode="annulus"))
    with pytest.raises(ValueError, match="ring_line"):
        TS.sampling_variant(annulus, TS.FAR_RINGS)
    with pytest.raises(ValueError, match="negatives"):
        TS.sampling_variant(cfg, "near-rings")


@pytest.mark.parametrize("variant", [TS.RANDOM_NEGATIVES, TS.FAR_RINGS])
def test_each_variant_runs_end_to_end_and_records_its_choice(scene_run, capsys, variant):
    path, cfg, years_path = scene_run
    name = f"t14_{variant}"
    assert cli.main(_argv(path, years_path, name, "--negatives", variant, "--zone-edges", "1000,3000")) == 0
    doc = json.loads((TS.output_dir(cfg, name) / TS.DOCUMENT).read_text())
    assert doc["negatives"]["variant"] == variant and doc["zone_edges_m"] == [1000.0, 3000.0]
    rings = {TS.RANDOM_NEGATIVES: [], TS.FAR_RINGS: [max(cfg.sampling.hard_buffers_m)]}[variant]
    assert doc["negatives"]["hard_buffers_m"] == rings
    assert [row["label"] for row in doc["zones"]] == ["under 1 km", "1 to 3 km", "over 3 km"]
    assert sum(doc["counts"]["samples_by_source"].values()) == (
        doc["counts"]["samples_positive"] + doc["counts"]["samples_negative"]
    )
    out = capsys.readouterr().out
    assert f"negatives: {variant}" in out and "zone under 1 km:" in out and "zone over 3 km:" in out


@pytest.mark.parametrize("variant", TS.NEGATIVES)
def test_the_guard_fails_the_command_under_every_variant(scene_run, monkeypatch, variant):
    path, cfg, years_path = scene_run
    monkeypatch.setattr(TS, "sampler_roles", lambda: (TS.TRAIN, TS.KNOWN, TS.TEST))
    name = f"leak_{variant}"
    assert cli.main(_argv(path, years_path, name, "--negatives", variant)) == 1
    assert not TS.output_dir(cfg, name).exists()


def test_the_command_refuses_zone_edges_out_of_order(scene_run):
    path, cfg, years_path = scene_run
    assert cli.main(_argv(path, years_path, "edges", "--zone-edges", "5000,1000")) == 1
    assert not TS.output_dir(cfg, "edges").exists()

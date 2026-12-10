# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Two time-split sets paired seed by seed (owner, 2026-12-10, the stage of new layers for run KN), the zone figures
per seed, and a config made for one cut year. Synthetic data only.

Pinned here: ``time-split-pair`` gives B minus A per seed for the forest and ``forest_static`` (the four budgets,
their mean, the sites touched) and for the forest's capture in each zone, with the rule columns of
``repeat_summary.paired``; it refuses two sets whose cut year, seeds, negatives, test records or ranked cells differ,
naming each; a set written before the zone figures were kept per seed (schema 2) pairs its zones by the means only,
and says so. ``time_split.cut_year`` in a config refuses any other ``--cut-year``.
"""

from __future__ import annotations

import json
import logging
import shutil

import pandas as pd
import pytest
import yaml
from conftest import _small_config_dict

from landrelease import cell_features, cli, records
from landrelease import time_metrics as TM
from landrelease import time_pair as TP
from landrelease import time_split as TS
from landrelease.config import load_config
from landrelease.pipeline import Pipeline

SEEDS = "42,1,2"


def _write_config(root, name: str, data: dict) -> object:
    path = root / "configs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """A run, a config extending it with one more layer and made for cut year 2014, both cached, and the years."""
    logging.disable(logging.WARNING)
    try:
        root = tmp_path_factory.mktemp("time_pair")
        d = _small_config_dict()
        d["models"]["enabled"] = ["random_forest"]
        d["evaluation"]["permutation_importance"] = {"enabled": False}
        run = _write_config(root, "run.yaml", d)
        more = {
            "extends": "run.yaml",
            "paths": {"rasters": {"acc_2014": "data/raw/buildings.gpkg"}},
            "features": {"layers": {"acc_2014": {"base": False, "optional": False}}},
            "time_split": {"cut_year": 2014},
        }
        more_path = _write_config(root, "run_t14.yaml", more)
        cfg = load_config(run)
        Pipeline(cfg).generate_synthetic()
        Pipeline(cfg).run_all()
        cell_features.build(cfg)
        cell_features.build(load_config(more_path))
        ids = records.record_ids(TS.read_hazards(cfg))
        years = pd.array([2010, 2016, 2012, None] * (len(ids) // 4) + [2011] * (len(ids) % 4), dtype="Int64")
        devices = pd.array([0, 1] * (len(ids) // 2) + [1] * (len(ids) % 2), dtype="Int64")
        table = pd.DataFrame({"record_id": ids, "record_year": years, "record_devices": devices})
        table["record_site_share"] = 1.0
        years_path = root / "data" / "processed" / "record_years.parquet"
        table.to_parquet(years_path, index=False)
        return run, more_path, cfg, years_path
    finally:
        logging.disable(logging.NOTSET)


def _time_split(config, years_path, name: str, cut: int = 2014, *rest: str) -> int:
    argv = ["time-split", "--config", str(config), "--record-years", str(years_path), "--cut-year", str(cut)]
    return cli.main([*argv, "--seeds", SEEDS, "--set-name", name, "--draws", "50", *rest])


@pytest.fixture(scope="module")
def sets(runs):
    """The reference set on the run, and the set with one more layer, both at cut 2014, as configured."""
    run, more, cfg, years_path = runs
    logging.disable(logging.WARNING)
    try:
        assert _time_split(run, years_path, "ref_2014") == 0
        assert _time_split(more, years_path, "t14") == 0
    finally:
        logging.disable(logging.NOTSET)
    return TS.output_dir(cfg, "ref_2014"), TS.output_dir(cfg, "t14")


def _pair(runs, a, b) -> int:
    return cli.main(["time-split-pair", "--config", str(runs[0]), "--set", str(a), "--pair", str(b)])


# --------------------------------------------------------------------------- the zone figures per seed


def test_each_zone_keeps_its_figures_per_seed(sets):
    doc = json.loads((sets[0] / TS.DOCUMENT).read_text())
    assert doc["schema"] == "landrelease/time_split/3"
    for row in doc["zones"]:
        assert set(row["per_seed"]) == {"42", "1", "2"}
        forest = [row["per_seed"][s][TM.FOREST]["capture_mean"] for s in ("42", "1", "2")]
        if row["summary"][TM.FOREST]["capture_mean"]["mean"] is None:
            assert forest == [None, None, None]
        else:
            assert sum(forest) / 3 == pytest.approx(row["summary"][TM.FOREST]["capture_mean"]["mean"])


# --------------------------------------------------------------------------- a config made for one cut year


def test_a_config_made_for_one_cut_year_refuses_any_other(runs):
    _, more, cfg, years_path = runs
    assert _time_split(more, years_path, "t14_at_2012", 2012) == 1
    assert _time_split(more, years_path, "t14_at_2016", 2016) == 1
    assert not TS.output_dir(cfg, "t14_at_2012").exists() and not TS.output_dir(cfg, "t14_at_2016").exists()


@pytest.mark.parametrize("block", [{"cut_year": "2014"}, {"cut_year": 2014, "other": 1}, {"year": 2014}, [2014]])
def test_a_malformed_cut_year_block_is_refused(runs, block):
    run, _, cfg, _ = runs
    d = yaml.safe_load(run.read_text()) | {"time_split": block}
    bad = load_config(_write_config(run.parent.parent, "bad.yaml", d))
    with pytest.raises(ValueError, match="time_split"):
        TS.configured_cut_year(bad)
    assert TS.configured_cut_year(cfg) is None


# --------------------------------------------------------------------------- the pair


def test_the_pair_gives_b_minus_a_per_seed_with_the_rule_columns(runs, sets, capsys):
    ref, t14 = sets
    assert _pair(runs, ref, t14) == 0
    out = capsys.readouterr().out
    assert out.startswith("time-split pair t14 - ref_2014: cut year 2014; seeds 42, 1, 2; negatives as-configured")
    assert "same training samples: yes" in out and "forest_static drops the same columns: yes" in out
    for score in (TM.FOREST, TM.STATIC):
        assert f"score {score}, t14 - ref_2014" in out
    for key in TM.KEYS:
        assert f"  {key} " in out
    assert "zone under 1 km: random_forest" in out and "zone over 5 km: random_forest" in out
    assert "|mean|:sd" in out and str(runs[2].root) not in out
    a, b = (json.loads((s / TS.DOCUMENT).read_text()) for s in sets)
    lines = TP.pair_lines(TP.load(ref), TP.load(t14))
    expected = [
        b["per_seed"][s][TM.FOREST]["capture_mean"] - a["per_seed"][s][TM.FOREST]["capture_mean"] for s in a["per_seed"]
    ]
    row = next(line for line in lines if line.startswith("  capture_mean "))
    assert row.split()[1] == f"{sum(expected) / len(expected):.6f}"


def test_a_set_paired_with_itself_differs_by_nothing(runs, sets, capsys):
    assert _pair(runs, sets[0], sets[0]) == 0
    out = capsys.readouterr().out
    rows = [line.split() for line in out.splitlines() if line.startswith("  capture_")]
    assert rows and all(r[1] == "0.000000" for r in rows)


def _copy(src, dst_name: str):
    dst = src.parent / dst_name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


def _edit(folder, change) -> None:
    doc = json.loads((folder / TS.DOCUMENT).read_text())
    change(doc)
    (folder / TS.DOCUMENT).write_text(json.dumps(doc))


def test_the_pair_refuses_sets_of_another_cut_year_seeds_or_negatives(runs, sets):
    run, _, cfg, years_path = runs
    logging.disable(logging.WARNING)
    try:
        assert _time_split(run, years_path, "ref_2012", 2012) == 0
        assert _time_split(run, years_path, "ref_random", 2014, "--negatives", "random") == 0
    finally:
        logging.disable(logging.NOTSET)
    ref = TP.load(sets[0])
    with pytest.raises(ValueError, match="cut year"):
        TP.pair_lines(ref, TP.load(TS.output_dir(cfg, "ref_2012")))
    with pytest.raises(ValueError, match="negatives"):
        TP.pair_lines(ref, TP.load(TS.output_dir(cfg, "ref_random")))
    seeds = _copy(sets[1], "seeds_copy")
    _edit(seeds, lambda d: d.update(seeds=[42, 1, 3]))
    with pytest.raises(ValueError, match="seeds"):
        TP.pair_lines(ref, TP.load(seeds))
    assert _pair(runs, sets[0], seeds) == 1


def test_the_pair_refuses_sets_whose_test_records_or_ranked_cells_differ(sets):
    ref = TP.load(sets[0])
    cells = _copy(sets[1], "cells_copy")
    _edit(cells, lambda d: d["counts"].update(ranked_cells=d["counts"]["ranked_cells"] + 1))
    with pytest.raises(ValueError, match="ranked cells"):
        TP.pair_lines(ref, TP.load(cells))
    tested = _copy(sets[1], "records_copy")
    roles = pd.read_parquet(tested / TS.PARTS)
    first = roles.index[roles["role"] == TS.TEST][0]
    roles.loc[first, "role"] = TS.EXCLUDED
    roles.to_parquet(tested / TS.PARTS, index=False)
    with pytest.raises(ValueError, match="test records"):
        TP.pair_lines(ref, TP.load(tested))


def test_a_set_without_zone_figures_per_seed_pairs_its_zones_by_the_means_only(sets):
    old = _copy(sets[0], "schema2_copy")

    def strip(doc: dict) -> None:
        doc["schema"] = "landrelease/time_split/2"
        for row in doc["zones"]:
            del row["per_seed"]

    _edit(old, strip)
    lines = TP.pair_lines(TP.load(old), TP.load(sets[1]))
    zone = [line for line in lines if line.startswith("zone ")]
    assert zone and all("the difference of the means only" in line for line in zone)
    assert any(line.startswith("  capture_mean ") for line in lines)  # the whole ground stays paired per seed

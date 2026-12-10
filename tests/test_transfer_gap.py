# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/transfer_gap.py``: the transfer gap per region (owner, 2026-12-04), on a synthetic tuning set.

Written before the script. Pinned: per outer fold its facts (cells, the share of all hazard ground, the ground as a
share of the fold's area, groups, sites, the random expectation and the highest capture attainable at each budget);
per fold and model the capture of (a) the block CV and (b) the held-out defaults, seeds averaged, with the check of
(b) against the study record; the per-site view; the pooled capture over the folds; and no path in the output.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

from landrelease import cell_sample as CS
from landrelease import tuning as T
from landrelease import tuning_prepare as TP
from landrelease import tuning_runner as TR
from landrelease import tuning_spaces as TS

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("transfer_gap", REPO / "scripts" / "transfer_gap.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["transfer_gap"] = module
    spec.loader.exec_module(module)
    return module


G = _load()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("transfer")
    path, cfg = build_run(root)
    set_dir = root / "tuning_set"
    pairs = [(42, f) for f in range(N_OUTER)]
    TP.prepare(cfg, set_dir, pairs, TP.Settings(km=KM, n_folds=N_OUTER, outer_seed=OUTER_SEED, background=30))
    return path, set_dir, root


def test_the_facts_of_a_fold_by_hand():
    cells = pd.DataFrame(
        {
            "cell": np.arange(6),
            "group": [1, 1, 2, 3, 3, 4],
            "fold": [0, 0, 0, 1, 1, -1],
            "usable": [True, True, True, True, False, True],
            "ground": [100.0, 0.0, 300.0, 600.0, 50.0, 70.0],
        }
    )
    fold_of_group = pd.Series({1: 0, 2: 0, 3: 1})
    site_cell, site = np.array([0, 2, 3, 3]), np.array([0, 1, 1, 2])
    facts = G.fold_facts(cells, fold_of_group, 0, cell_area_m2=1000.0, sites=(site_cell, site))
    assert facts.n_cells == 3 and facts.n_groups == 2 and facts.n_groups_with_ground == 2
    assert facts.ground_share == pytest.approx(400 / 1000)  # usable cells with a fold: 100 + 300 + 600
    assert facts.ground_density == pytest.approx(400 / 3000)
    assert facts.n_sites == 2  # sites 0 and 1 have a cell in fold 0
    # 1 % of 3 cells is 0 cells, 2 % 0, 5 % 0, 10 % 0: nothing attainable at these budgets on 3 cells
    assert facts.highest == [0.0, 0.0, 0.0, 0.0]


def test_pooling_one_sample_gives_its_own_capture_and_two_samples_add_their_areas():
    a = CS.CellSample(np.arange(3), np.zeros(3, dtype=np.int64), np.array([1, 1, 98.0]), np.array([5.0, 0, 0]), 100)
    b = CS.CellSample(np.arange(2), np.ones(2, dtype=np.int64), np.array([1, 99.0]), np.array([0.0, 5]), 100)
    sa, sb = np.array([0.9, 0.2, 0.1]), np.array([0.5, 0.3])
    assert G.pooled([a], [sa]) == CS.capture(sa, a)
    # pooled area 200: 1 % -> 2 cells: a0 (0.9) and b0 (0.5): 5 of 10
    assert G.pooled([a, b], [sa, sb])[0] == pytest.approx(0.5)


def test_the_report_prints_both_scores_the_facts_and_the_sites(prepared, capsys):
    path, set_dir, root = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    assert G.main(argv) == 0
    out = capsys.readouterr().out
    assert "outer cell samples: 3 of 3 pairs stored" in out
    assert "a and b score the same cells with the same weights, ground and budgets" in out
    for fold in range(N_OUTER):
        assert f"fold {fold} | facts | cells" in out
        assert f"fold {fold} | random_forest | a block CV: capture" in out
        assert f"fold {fold} | random_forest | b held-out region: capture" in out
        assert f"fold {fold} | random_forest | sites found" in out
        assert f"fold {fold} | random_forest | sites found at random (expected share per budget)" in out
    assert "random expectation 0.0100, 0.0200, 0.0500, 0.1000" in out
    assert "equals the study record: no record" in out
    assert "pooled over 3 folds | random_forest | a" in out
    assert str(root) not in out


def test_b_is_checked_against_the_study_record(prepared, capsys):
    path, set_dir, _ = prepared
    inputs = T.load_inputs(path, set_dir, 42, 0, "random_forest")
    objective = T.outer_scores(inputs, TS.to_params("random_forest", TS.trial_zero(inputs.cfg, "random_forest")))
    results = set_dir / TR.RESULTS
    results.mkdir(exist_ok=True)
    record = results / TR.study_name(42, 0, "random_forest")
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--folds", "0"]
    try:
        record.write_text(json.dumps({"outer": {"defaults": {"objective": objective["objective"]}}}))
        G.main(argv + ["--seeds", "42"])
        assert "equals the study record: yes (1 of 1 seeds)" in capsys.readouterr().out
        record.write_text(json.dumps({"outer": {"defaults": {"objective": objective["objective"] + 0.01}}}))
        G.main(argv + ["--seeds", "42"])
        assert "equals the study record: no (0 of 1 seeds)" in capsys.readouterr().out
    finally:
        record.unlink()


def test_nearest_positive_is_scored_on_the_same_cells_as_a_model(prepared, capsys):
    """Owner, 2026-12-09: the baseline where capture is measured on held-out regions, beside block CV."""
    path, set_dir, root = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest,nearest_positive"]
    assert G.main([*argv, "--seeds", "42", "--folds", "0,1"]) == 0
    out = capsys.readouterr().out
    for fold in (0, 1):
        assert f"fold {fold} | nearest_positive | a block CV: capture" in out
        assert f"fold {fold} | nearest_positive | b held-out region: capture" in out
    assert "pooled over 2 folds | nearest_positive | b held-out regions" in out
    assert str(root) not in out

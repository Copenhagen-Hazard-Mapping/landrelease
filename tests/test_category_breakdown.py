# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/category_breakdown.py``: the diagnostics by record category (owner, 2026-12-04, item C).

Written before the script. Pinned: per categorical attribute of the scored records with at most ``--max-categories``
categories, per category index, its sites and share of the hazard ground, and per model the capture of (a) the block
CV and (b) the held-out defaults, the sites found and the sites found at random at the four budgets, the stored outer
samples of each seed pooled over the folds, seeds averaged; category labels and attribute names only with
``--show-labels``; and no path in the output.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tuning_fixtures import KM, N_OUTER, OUTER_SEED, build_run

from landrelease import cell_sample as CS
from landrelease import heldout_refit as HR
from landrelease import tuning_prepare as TP

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("category_breakdown", REPO / "scripts" / "category_breakdown.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["category_breakdown"] = module
    spec.loader.exec_module(module)
    return module


B = _load()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp("categories")
    path, cfg = build_run(root)
    set_dir = root / "tuning_set"
    pairs = [(42, f) for f in range(N_OUTER)]
    TP.prepare(cfg, set_dir, pairs, TP.Settings(km=KM, n_folds=N_OUTER, outer_seed=OUTER_SEED, background=30))
    return path, set_dir, root


def _scored(fold: int, cell, weight, ground, block, outer) -> HR.Scored:
    n = len(cell)
    sample = CS.CellSample(np.asarray(cell), np.full(n, fold), np.asarray(weight, float), np.asarray(ground, float), 0)
    sample = CS.CellSample(sample.cell, sample.group, sample.weight, sample.ground, float(sample.weight.sum()))
    return HR.Scored(42, fold, "m", sample, np.asarray(block, float), np.asarray(outer, float), None, 0.0)


def test_one_category_pooled_over_the_folds_by_hand():
    runs = [
        _scored(0, [4, 9], [1, 49], [5, 0], [0.9, 0.1], [0.2, 0.8]),
        _scored(1, [1, 6], [1, 49], [0, 3], [0.5, 0.6], [0.7, 0.3]),
    ]
    ground = pd.Series({4: 2.0, 1: 4.0})  # the category's ground: cell 4 and cell 1
    touch_cell, touch_site = np.array([4, 1]), np.array([0, 1])
    row = B.category_row([runs], ground, touch_cell, touch_site)
    # pooled area 100 (weights 1, 1, 49, 49): the budgets flag 1, 2, 5 and 10 cells' worth
    # a ranks 4 (0.9, weight 1), 6 (0.6, weight 49), ...: every budget flags cell 4 alone: 2 of 6
    assert row.a == pytest.approx([2 / 6, 2 / 6, 2 / 6, 2 / 6])
    # b ranks 9 first (0.8, weight 49): no budget up to 10 cells fits it, so none flags a cell
    assert row.b == pytest.approx([0.0, 0.0, 0.0, 0.0])
    assert row.found_a == pytest.approx([0.5, 0.5, 0.5, 0.5])
    assert row.chance == pytest.approx([0.01, 0.02, 0.05, 0.10])


def test_the_report_by_category_hides_the_labels(prepared, capsys):
    path, set_dir, root = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    assert B.main(argv) == 0
    out = capsys.readouterr().out
    assert "outer cell samples: 3 of 3 pairs stored" in out
    assert "attribute 1 | category [0] | sites " in out and ", share of hazard ground " in out
    assert "attribute 1 | category [0] | random_forest | a block CV: capture " in out
    assert "attribute 1 | category [0] | random_forest | b held-out regions: capture " in out
    assert "attribute 1 | category [0] | random_forest | sites found, share per budget: a " in out
    assert "attribute 1 | category [0] | random_forest | sites found at random (expected share per budget)" in out
    assert "(type)" not in out and "AP [0]" not in out
    assert str(root) not in out


def test_one_line_set_for_all_sites_comes_before_the_first_attribute(prepared, capsys):
    """Owner, 2026-12-07, item 4a: one per-site figure for the whole run, all sites together."""
    path, set_dir, _ = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    assert B.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    head = [i for i, line in enumerate(lines) if line.startswith("all sites | sites ")]
    assert len(head) == 1 and lines[head[0]].endswith(", share of hazard ground 1.0000")
    first_attribute = min(i for i, line in enumerate(lines) if line.startswith("attribute 1 |"))
    assert head[0] < first_attribute
    block = lines[head[0] + 1 : head[0] + 5]
    assert block[0].startswith("all sites | random_forest | a block CV: capture ")
    assert block[1].startswith("all sites | random_forest | b held-out regions: capture ")
    assert block[2].startswith("all sites | random_forest | sites found, share per budget: a ")
    assert block[3].startswith("all sites | random_forest | sites found at random (expected share per budget): ")
    n_all = int(lines[head[0]].split("| sites ")[1].split(",")[0])
    heads = [x for x in lines if x.startswith("attribute 1 | category") and ", share of hazard ground " in x]
    per_category = [int(x.split("| sites ")[1].split(",")[0]) for x in heads]
    assert n_all == sum(per_category)  # every site in exactly one category of an attribute


def test_all_sites_are_reported_even_without_a_categorical_attribute(prepared, capsys):
    path, set_dir, _ = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    assert B.main(argv + ["--max-categories", "2", "--folds", "0"]) == 0
    out = capsys.readouterr().out
    assert "all sites | random_forest | a block CV: capture " in out
    assert "no categorical attribute with at most 2 categories" in out


def test_all_sites_by_hand_take_the_sample_ground():
    runs = [
        _scored(0, [4, 9], [1, 49], [5, 0], [0.9, 0.1], [0.2, 0.8]),
        _scored(1, [1, 6], [1, 49], [0, 3], [0.5, 0.6], [0.7, 0.3]),
    ]
    row = B.category_row([runs], None, np.array([4, 6]), np.array([0, 1]))
    # a flags cell 4 alone at every budget: 5 of the 8 m² of all ground; one of the two sites
    assert row.a == pytest.approx([5 / 8] * 4)
    assert row.found_a == pytest.approx([0.5] * 4)


def test_the_labels_are_shown_only_with_the_option(prepared, capsys):
    path, set_dir, _ = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    assert B.main(argv + ["--show-labels"]) == 0
    out = capsys.readouterr().out
    assert "attribute 1 (type) | category AP [0] | sites " in out


def test_an_attribute_with_more_categories_than_the_maximum_is_left_out(prepared, capsys):
    path, set_dir, _ = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    assert B.main(argv + ["--max-categories", "2", "--folds", "0"]) == 0
    out = capsys.readouterr().out
    assert "no categorical attribute with at most 2 categories" in out


def test_progress_lines_with_elapsed_time_go_to_stderr(prepared, capsys):
    path, set_dir, root = prepared
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    assert B.main(argv + ["--folds", "0"]) == 0
    captured = capsys.readouterr()
    err = captured.err.splitlines()
    assert err and all(line.startswith("[") and " s] " in line for line in err)
    text = "\n".join(err)
    stages = ("sites and squares: start", "sites and squares: end", "record cells: start", "record cells: end")
    stages += ("attribute 1: start", "attribute 1: end", "random_forest seed 42: start", "random_forest seed 42: end")
    for stage in (*stages, "report: end"):
        assert stage in text, stage
    assert "[" not in captured.out.splitlines()[0]
    assert str(root) not in text


# --------------------------------------------------------------------------- the hazard family (owner, item 4)


def _family_map(path, rows):
    pd.DataFrame({"raw_value": list(rows), "family": list(rows.values())}).to_csv(path, index=False)
    return path


def test_the_family_is_one_more_attribute(prepared, capsys, tmp_path):
    path, set_dir, _ = prepared
    families = _family_map(tmp_path / "families.csv", {"AP": "mine", "AT": "mine", "UXO": "erw_uxo"})
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    argv += ["--folds", "0", "--family-map", str(families), "--family-column", "type"]
    assert B.main(argv) == 0
    out = capsys.readouterr().out
    assert "family | category mine [2] | sites " in out
    assert "family | category erw_uxo [3] | sites " in out
    assert "family | category mine [2] | random_forest | b held-out regions: capture " in out
    assert "attribute 1 | category [0] | sites " in out  # the attributes as before
    assert str(tmp_path) not in out


def test_an_unmapped_type_value_stops_the_run_with_its_count(prepared, capsys, tmp_path):
    path, set_dir, _ = prepared
    families = _family_map(tmp_path / "families.csv", {"AP": "mine", "AT": ""})
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--models", "random_forest", "--seeds", "42"]
    argv += ["--family-map", str(families), "--family-column", "type"]
    assert B.main(argv) == 1
    captured = capsys.readouterr()
    assert "2 type value(s) not in the family map" in captured.err
    assert "AT" not in captured.err and "UXO" not in captured.err and str(tmp_path) not in captured.err
    assert "category" not in captured.out


def test_a_family_map_with_an_unknown_family_stops_the_run(prepared, capsys, tmp_path):
    path, set_dir, _ = prepared
    families = _family_map(tmp_path / "families.csv", {"AP": "mines", "AT": "mine", "UXO": "mine"})
    argv = ["--config", str(path), "--tuning-set", str(set_dir), "--family-map", str(families)]
    argv += ["--family-column", "type"]
    assert B.main(argv) == 1
    assert "1 row(s) name a family that is not one of" in capsys.readouterr().err

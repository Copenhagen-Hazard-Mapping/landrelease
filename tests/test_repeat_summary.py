# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease repeat-summary`` on hand-made sets, every figure checked against a value computed by hand.

What is pinned (the Gate 2 plan, item 1; owner 2026-11-26): mean, sd (ddof 1), min and max per figure; the legacy
column; the model-seed-only table; cells per out-of-fold rule per repeat; paired differences, the sign count and
the more-than-noise rule; the noise band for the field map; and that nothing printed names a path or a coordinate.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd
import pytest

from landrelease import field_map, repeat_runner, repeat_summary, repeats, site_bootstrap
from landrelease.field_config import FieldCfg
from landrelease.oof_metrics import BUDGETS

FOREST = "random_forest"
#: seed -> (ROC AUC, capture at the four budgets, mixed cells) of set B; E's ROC AUC per seed below.
B = {1: (0.70, (0.1, 0.2, 0.3, 0.4), 5), 2: (0.72, (0.1, 0.2, 0.3, 0.6), 7), 3: (0.77, (0.1, 0.2, 0.3, 0.5), 6)}
E_ROC = {1: 0.75, 2: 0.74, 3: 0.80}


def _curve(scale: float) -> dict:
    """A coverage curve on the 0.5 % step over 1,000 cells: what the top share held grows as ``scale * share``."""
    shares = [0.005 * i for i in range(1, 201)]
    return {
        "n_flagged": [round(s * 1000) for s in shares],
        "hazard_area_covered": {"targets": [min(1.0, scale * s) for s in shares]},
    }


def _doc(roc: float, captures: tuple[float, ...], mixed: int, scale: float = 4.0) -> dict:
    budget_rows = [
        {
            "row": "budget",
            "area_budget": b,
            "positive_area_covered_share": c,
            "polygon_pod": {"value": 0.5, "n_polygons": 40},
            "n_flagged": round(b * 1000),
            "flagged_area_km2": b * 1000 * 0.25,
        }
        for b, c in zip(BUDGETS, captures, strict=True)
    ]
    threshold_row = {
        "row": "threshold",
        "area_budget": None,
        "positive_area_covered_share": 0.45,
        "polygon_pod": {"value": 0.8},
        "far_per_km2": 2.5,
        "far_rate": 0.1,
    }
    rules = {"record": 100, "mixed": mixed, "block": 50, "nearest": 10}
    return {
        "run_id": f"run-{roc}",
        "threshold": 0.4,
        "rule_counts": {r: {"cells": n, "unassessed": 1 if r == "nearest" else 0} for r, n in rules.items()},
        "models": {
            FOREST: {
                "threshold_free": {"roc_auc": roc, "pr_auc": roc - 0.2},
                "table": [*budget_rows, threshold_row],
                "curve": _curve(scale),
            }
        },
    }


def _balance() -> dict:
    folds = [
        {"rows_share": 0.5, "positives_share": 0.25, "sites_share": 0.5, "hazard_ground_share": 0.4},
        {"rows_share": 0.5, "positives_share": 0.75, "sites_share": 0.5, "hazard_ground_share": 0.6},
    ]
    return {"folds": folds, "unsampled_hazard_ground_km2": 1.5}


def _write_set(root: Path, name: str, mode: str, docs: dict, folds: dict | None = None, complete: bool = True) -> Path:
    folder = root / name
    entries = []
    for seed, doc in docs.items():
        repeat_dir = folder / repeats.repeat_dir_name(seed)
        repeat_dir.mkdir(parents=True)
        (repeat_dir / "oof_metrics.json").write_text(json.dumps(doc))
        (repeat_dir / "fold_balance.json").write_text(json.dumps(_balance()))
        fold = (folds or {}).get(seed, [0, 1, 0, 1])
        pd.DataFrame({"sample_id": [10, 11, 12, 13], "fold": fold}).to_parquet(repeat_dir / "folds.parquet")
        entries.append({"seed": seed, "dir": repeat_dir.name})
    record = {"schema": repeat_runner.SET_SCHEMA, "mode": mode, "complete": complete, "models": [FOREST]}
    (folder / repeat_runner.SET_NAME).write_text(json.dumps(record | {"repeats": entries}))
    return folder


@pytest.fixture
def sets(tmp_path):
    b = _write_set(tmp_path, "b", repeats.SEEDED, {s: _doc(*v) for s, v in B.items()})
    e_docs = {s: _doc(E_ROC[s], B[s][1], B[s][2]) for s in B}
    e = _write_set(tmp_path, "e", repeats.SEEDED, e_docs, folds={2: [1, 1, 0, 0]})
    legacy = _write_set(tmp_path, "legacy", repeats.LEGACY, {None: _doc(0.71, (0.1, 0.2, 0.3, 0.45), 4)})
    only = _write_set(tmp_path, "rf", repeats.MODEL_SEED_ONLY, {5: _doc(0.70, B[1][1], 5), 6: _doc(0.74, B[1][1], 5)})
    return {"b": b, "e": e, "legacy": legacy, "rf": only}


def _line(lines: list[str], start: str) -> list[str]:
    """The cells of the first line beginning with ``start`` (after its indent)."""
    found = next(line for line in lines if line.strip().startswith(start))
    return found.strip()[len(start) :].split()


def test_the_band_holds_mean_sd_min_and_max_computed_by_hand(sets):
    lines = repeat_summary.summary(repeat_summary.Request(sets["b"], legacy=sets["legacy"]))
    # ROC AUC 0.70, 0.72, 0.77: mean 0.73, sd sqrt((0.03^2 + 0.01^2 + 0.04^2) / 2) = sqrt(0.0013)
    assert _line(lines, "ROC AUC, pooled out of fold") == ["0.730000", "0.036056", "0.700000", "0.770000", "0.710000"]
    # capture at 10 %: 0.4, 0.6, 0.5 -> mean 0.5, sd 0.1; the mean of the four budgets per seed 0.25, 0.3, 0.275
    assert _line(lines, "capture at 10 % of the area") == ["0.500000", "0.100000", "0.400000", "0.600000", "0.450000"]
    assert _line(lines, "capture, mean of the four budgets")[:2] == ["0.275000", "0.025000"]
    assert _line(lines, "FAR per km2 at the threshold") == ["2.500000", "0.000000", "2.500000", "2.500000", "2.500000"]
    assert repeat_summary.NOTE in lines


def test_cells_per_rule_are_shown_per_repeat_with_the_spread_of_mixed_cells(sets):
    lines = repeat_summary.summary(repeat_summary.Request(sets["b"], legacy=sets["legacy"]))
    assert "cells by out-of-fold rule, b seed_2: record 100, mixed 7, block 50, nearest 10; unassessed 1" in lines
    assert "cells by out-of-fold rule, legacy legacy: record 100, mixed 4, block 50, nearest 10; unassessed 1" in lines
    assert any(line.startswith("mixed cells (left out of the mixed-excluded rows) over b: 5-7") for line in lines)
    balance = next(line for line in lines if line.startswith("fold balance b seed_1"))
    assert "sites 0.500000, 0.500000; hazard ground 0.400000, 0.600000" in balance


def test_the_model_seed_only_set_gets_its_own_table(sets):
    lines = repeat_summary.summary(repeat_summary.Request(sets["b"], model_seed_only=sets["rf"]))
    start = lines.index(next(line for line in lines if line.startswith("model-seed-only set rf")))
    roc = next(line for line in lines[start:] if line.strip().startswith("ROC AUC"))
    assert roc.split()[-4:] == ["0.720000", "0.028284", "0.700000", "0.740000"]  # sd of 0.70, 0.74: 0.02 * sqrt(2)


def test_paired_differences_follow_the_plan_rule_by_hand(sets):
    lines = repeat_summary.summary(repeat_summary.Request(sets["b"], pairs=(sets["e"],)))
    assert "pair e - b: 3 seed(s) in both, 0 in one only; same folds on every seed: no" in lines
    pair = lines.index("pair e - b: 3 seed(s) in both, 0 in one only; same folds on every seed: no")
    roc = next(line for line in lines[pair:] if line.strip().startswith("ROC AUC"))
    # d = 0.05, 0.02, 0.03: mean 0.033333, sd 0.015275, 2 sd 0.030551 < 0.033333, every seed positive;
    # |mean| / sd = 2.18 (owner, 2026-11-26: the ratio as a column, the rule unchanged)
    assert roc.split()[-9:] == ["0.033333", "0.015275", "0.020000", "0.050000", "3", "of", "3", "2.18", "yes"]
    capture = next(line for line in lines[pair:] if line.strip().startswith("capture at 1 %"))
    assert capture.split()[-9:] == ["0.000000", "0.000000", "0.000000", "0.000000", "0", "of", "3", "n.a.", "no"]
    assert "|mean|:sd" in lines[pair + 2]


@pytest.mark.parametrize(
    ("differences", "same", "beyond"),
    [
        ([0.05, 0.02, 0.03], 3, True),
        ([0.05, -0.01, 0.03], 2, False),  # mean 0.023333 < 2 sd 0.061101
        ([0.04] * 9 + [-0.001], 9, True),  # one of 10 against: mean 0.0359 > 2 sd 0.025931, 9 = N - 1 share the sign
        ([0.04] * 8 + [-0.001, -0.002], 8, False),  # two against: fails the sign count
        ([0.0, 0.0, 0.0], 0, False),
        ([0.03], 1, None),  # one seed: no sd
    ],
)
def test_the_more_than_noise_rule(differences, same, beyond):
    found = repeat_summary.paired(differences)
    assert (found["same_sign"], found["beyond_noise"]) == (same, beyond)


@pytest.mark.parametrize(
    ("differences", "ratio"),
    [
        ([0.05, 0.02, 0.03], 0.0333333333 / 0.0152752523),
        ([-0.05, -0.02, -0.03], 0.0333333333 / 0.0152752523),  # the absolute mean
        ([0.02, 0.02], math.inf),  # no spread, a difference all the same
        ([0.0, 0.0, 0.0], None),
        ([0.03], None),  # one seed: no sd
    ],
)
def test_the_ratio_of_the_mean_to_the_sd(differences, ratio):
    found = repeat_summary.paired(differences)["ratio"]
    assert found == ratio if ratio is None or math.isinf(ratio) else found == pytest.approx(ratio, rel=1e-8)


def test_the_summary_prints_no_path_and_no_coordinate(sets, tmp_path):
    request = repeat_summary.Request(sets["b"], sets["legacy"], sets["rf"], (sets["e"],), field=FieldCfg())
    text = "\n".join(repeat_summary.summary(request))
    assert str(tmp_path) not in text and "/" not in text.replace("2.5-97.5", "") and "\\" not in text
    assert not re.search(r"\d{5,}\.\d", text)  # no projected coordinate


def test_the_noise_band_is_the_sd_of_what_each_class_held(sets):
    lines = repeat_summary.summary(repeat_summary.Request(sets["b"], field=FieldCfg()))
    assert lines[-2].startswith("noise band for the field map: 1 model(s)")
    # every repeat's curve is the same here, so every class held the same: a band of 0
    assert field_map.read_band(sets["b"] / repeat_summary.BAND_NAME, FOREST) == (0.0, 0.0, 0.0, 0.0)


def test_the_noise_band_follows_the_curves_of_the_repeats(tmp_path):
    docs = {1: _doc(0.7, B[1][1], 5, scale=4.0), 2: _doc(0.7, B[1][1], 5, scale=6.0)}
    folder = _write_set(tmp_path, "s", repeats.SEEDED, docs)
    band = repeat_summary.noise_band(repeat_summary.load_set(folder, repeats.SEEDED), FieldCfg())
    # limits 2 / 5 / 10 %: held 0.08 / 0.12 / 0.20 / 0.60 at scale 4 and 0.12 / 0.18 / 0.30 / 0.40 at scale 6
    expected = [abs(a - b) / 2**0.5 for a, b in ((0.08, 0.12), (0.12, 0.18), (0.20, 0.30), (0.60, 0.40))]
    assert band["models"][FOREST]["class_held_sd"] == pytest.approx(expected, abs=1e-12)
    assert band["schema"] == field_map.NOISE_SCHEMA and band["limits"] == [0.02, 0.05, 0.10]


def _band_set(tmp_path: Path) -> Path:
    """The two curves above; seed 1's repeat holds two sites, one all in class 1, one in classes 2 and 4."""
    docs = {1: _doc(0.7, B[1][1], 5, scale=4.0), 2: _doc(0.7, B[1][1], 5, scale=6.0)}
    folder = _write_set(tmp_path, "s", repeats.SEEDED, docs)
    sites = pd.DataFrame(
        {
            "model": FOREST,
            "targets_ground_m2": [1.0, 3.0],
            site_bootstrap.class_column(0.02): [1.0, 0.0],
            site_bootstrap.class_column(0.05): [1.0, 1.5],
            site_bootstrap.class_column(0.10): [1.0, 1.5],
        }
    )
    sites.to_parquet(folder / repeats.repeat_dir_name(1) / repeats.SITES, index=False)
    return folder


def test_each_class_takes_the_wider_of_the_seed_band_and_the_site_bootstrap(tmp_path):
    """Owner, 2026-11-26: the band is the wider of 2 sd over the seeds and the bootstrap interval's half-width."""
    chosen = repeat_summary.load_set(_band_set(tmp_path), repeats.SEEDED)
    band = repeat_summary.noise_band(chosen, FieldCfg(), bootstrap=1)
    entry = band["models"][FOREST]
    assert band["schema"] == field_map.NOISE_SCHEMA_2 and band["bootstrap_seed"] == 1
    seeds = [2 * sd for sd in entry["class_held_sd"]]  # 0.057, 0.085, 0.141, 0.283
    # the draws hold 2, 1 or 0 of the first site: class 1 held 1, 0.25 or 0; classes 2 and 4 0, 0.375 or 0.5; class 3 0
    flat = [v for interval in entry["class_held_interval"] for v in interval]
    assert flat == pytest.approx([0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5])
    half = [0.5, 0.25, 0.0, 0.25]
    assert entry["class_band"] == pytest.approx([max(a, b) for a, b in zip(seeds, half, strict=True)])
    assert entry["band_source"] == ["sites", "sites", "seeds", "seeds"]
    lines = repeat_summary.band_file_lines(chosen, FieldCfg(), bootstrap=1)
    printed = next(line for line in lines if line.startswith(f"  {FOREST}: band per class "))
    assert printed.endswith("; from sites, sites, seeds, seeds")
    assert field_map.read_noise(chosen.folder / repeat_summary.BAND_NAME, FOREST) == (
        pytest.approx(tuple(entry["class_band"]), abs=1e-6),  # the file holds 6 decimals
        ("sites", "sites", "seeds", "seeds"),
    )


def test_without_the_bootstrap_the_band_is_the_seeds_alone(tmp_path):
    chosen = repeat_summary.load_set(_band_set(tmp_path), repeats.SEEDED)
    band = repeat_summary.noise_band(chosen, FieldCfg())
    assert band["schema"] == field_map.NOISE_SCHEMA and "class_band" not in band["models"][FOREST]


def test_a_bootstrap_repeat_without_the_class_columns_is_refused(tmp_path, sets):
    with pytest.raises(ValueError, match="class columns"):
        chosen = repeat_summary.load_set(_band_set(tmp_path), repeats.SEEDED)
        repeat_summary.noise_band(chosen, FieldCfg(limits=[0.03, 0.05, 0.1]), bootstrap=1)
    with pytest.raises(ValueError, match="no repeat for seed 9"):
        repeat_summary.noise_band(repeat_summary.load_set(sets["b"], repeats.SEEDED), FieldCfg(), bootstrap=9)


@pytest.mark.parametrize("rule", ["hazard_share"])
def test_the_noise_band_is_refused_for_another_field_rule(sets, rule):
    with pytest.raises(ValueError, match="area_share"):
        repeat_summary.summary(repeat_summary.Request(sets["b"], field=FieldCfg(rule=rule)))


def test_a_set_of_another_mode_or_an_incomplete_set_is_refused(sets, tmp_path):
    with pytest.raises(ValueError, match="legacy set, not seeded"):
        repeat_summary.summary(repeat_summary.Request(sets["legacy"]))
    with pytest.raises(ValueError, match="not legacy"):
        repeat_summary.summary(repeat_summary.Request(sets["b"], legacy=sets["e"]))
    broken = _write_set(tmp_path, "broken", repeats.SEEDED, {1: _doc(*B[1])}, complete=False)
    with pytest.raises(ValueError, match="incomplete"):
        repeat_summary.summary(repeat_summary.Request(broken))


def test_a_set_is_found_by_its_folder_or_its_record(sets):
    by_folder = repeat_summary.load_set(sets["b"], repeats.SEEDED)
    by_record = repeat_summary.load_set(sets["b"] / repeat_runner.SET_NAME, repeats.SEEDED)
    assert by_folder == by_record and list(by_folder.repeats) == [1, 2, 3]

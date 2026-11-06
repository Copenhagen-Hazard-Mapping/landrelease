# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease.describe`` and ``scripts/describe_run.py``: descriptive statistics of a run's training data.

Unit tests use hand-made frames with expected values written as literals; the end-to-end tests use the
synthetic scene. No test reads real data.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.stats import pearsonr, spearmanr
from shapely.geometry import Polygon, box

from landrelease import describe as D
from landrelease.config import load_config
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "describe_run.py"
RUN_ID = "0123456789abcdef-20260101T000000Z"
IDENTIFIERS = {"sample_id", "source_id", "geoKey", "hazard_id", "x", "y", "geometry"}
TABLES = [
    "summary_by_label",
    "single_feature_auc",
    "spearman",
    "spearman_positive",
    "spearman_negative",
    "strong_pairs_spearman",
    "nominal_shares",
    "cramers_v",
    "hazards_by_state_org",
    "hazards_by_layer",
    "hazard_areas_m2",
    "appendix_pearson",
    "appendix_strong_pairs_pearson",
]


@pytest.fixture(scope="module")
def describe_run():
    if not SCRIPT.exists():
        raise ModuleNotFoundError(f"No module named 'describe_run': {SCRIPT} does not exist yet")
    spec = importlib.util.spec_from_file_location("describe_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["describe_run"] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def on_disk(cfg):
    """A synthetic scene with its config as YAML, saved features and a run record: ``(config path, cfg)``."""
    config = cfg.root / "configs" / "run.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(cfg.raw))
    cfg = load_config(config)
    pipe = Pipeline(cfg)
    pipe.generate_synthetic()
    pipe.run_features(pipe.run_sampling())
    record = {
        "run_id": RUN_ID,
        "feature_set": "expanded",
        "input_digests": {"hazards": {"sha256": _sha256(cfg.path("hazards"))}},
    }
    cfg.path("metrics").parent.mkdir(parents=True, exist_ok=True)
    cfg.path("metrics").write_text(json.dumps(record))
    return config, cfg


def _outputs(cfg) -> Path:
    return cfg.path("metrics").parent / "describe"


# --------------------------------------------------------------------------- which features, described how


def test_cat_and_text_columns_are_nominal_and_constant_columns_carry_no_information():
    frame = pd.DataFrame(
        {
            "label": [1, 0, 1, 0],
            "a": [0.5, 1.5, 2.5, 3.5],
            "cat_coded": [1, 2, 1, 3],
            "b": [1, 2, 3, 4],
            "kind_text": ["p", "q", "p", "q"],
            "const_nan": [np.nan] * 4,
            "const_but_missing": [0.0, 0.0, np.nan, 0.0],
            "cat_const": ["only"] * 4,
            "cat_present_or_missing": ["here", None, "here", None],
        }
    )
    columns = list(frame.columns.drop("label"))
    kinds = D.split_features(frame, columns)
    assert kinds.numeric == ["a", "b"]
    assert kinds.nominal == ["cat_coded", "kind_text", "cat_present_or_missing"]
    assert kinds.no_information == ["const_nan", "const_but_missing", "cat_const"]


def test_varying_keeps_numeric_features_that_change_within_the_frame():
    frame = pd.DataFrame({"label": [1, 1, 0], "moves": [1.0, 2.0, 2.0], "flat_in_positives": [3.0, 3.0, 5.0]})
    positives = frame[frame["label"] == 1]
    assert D.varying(positives, ["moves", "flat_in_positives"]) == ["moves"]
    assert D.varying(frame, ["moves", "flat_in_positives"]) == ["moves", "flat_in_positives"]


def test_a_feature_absent_from_the_frame_is_named():
    with pytest.raises(KeyError, match="dist_nowhere"):
        D.split_features(pd.DataFrame({"label": [0, 1]}), ["dist_nowhere"])


# --------------------------------------------------------------------------- numeric features


def test_summary_by_label_equals_values_computed_by_hand():
    frame = pd.DataFrame({"label": [1, 1, 1, 0, 0, 0], "f": [1.0, 2.0, np.nan, 4.0, 6.0, 8.0]})
    summary = D.summary_by_label(frame, ["f"]).set_index("class")
    assert summary.loc["positive", ["n", "missing_share", "mean", "min", "p25", "p50", "p75", "max"]].tolist() == [
        3.0, pytest.approx(1 / 3), 1.5, 1.0, 1.25, 1.5, 1.75, 2.0,
    ]  # fmt: skip
    assert summary.loc["positive", "std"] == pytest.approx(0.7071067811865476)
    assert summary.loc["negative", ["mean", "std", "p25", "p50", "p75"]].tolist() == [6.0, 2.0, 5.0, 6.0, 7.0]
    assert summary.loc["all", ["n", "missing_share", "mean"]].tolist() == [6.0, pytest.approx(1 / 6), 4.2]


def test_a_separating_feature_has_auc_one_and_its_negation_auc_zero():
    frame = pd.DataFrame({"label": [0, 0, 1, 1], "up": [1.0, 2.0, 3.0, 4.0], "down": [-1.0, -2.0, -3.0, -4.0]})
    auc = D.single_feature_auc(frame, ["up", "down"]).set_index("feature")
    assert auc.loc["up", ["roc_auc", "separation", "direction"]].tolist() == [1.0, 1.0, "higher_is_positive"]
    assert auc.loc["down", ["roc_auc", "separation", "direction"]].tolist() == [0.0, 1.0, "lower_is_positive"]


def test_missing_values_are_left_out_of_the_auc_and_one_class_gives_none():
    frame = pd.DataFrame({"label": [0, 0, 1, 1], "f": [1.0, np.nan, 3.0, 4.0], "g": [np.nan, np.nan, 1.0, 2.0]})
    auc = D.single_feature_auc(frame, ["f", "g"]).set_index("feature")
    assert auc.loc["f", ["roc_auc", "n_used"]].tolist() == [1.0, 3]
    assert np.isnan(auc.loc["g", "roc_auc"])
    assert auc.loc["g", ["direction", "n_used"]].tolist() == ["", 2]


def test_correlations_equal_scipy_and_are_symmetric_with_unit_diagonal():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.lognormal(size=(40, 3)), columns=["p", "q", "r"])
    for method, reference in (("spearman", spearmanr), ("pearson", pearsonr)):
        corr = D.correlation(frame, ["p", "q", "r"], method)
        assert corr.loc["p", "q"] == pytest.approx(reference(frame["p"], frame["q"]).statistic)
        assert np.allclose(corr.to_numpy(), corr.to_numpy().T)
        assert np.allclose(np.diag(corr.to_numpy()), 1.0)


def test_a_monotone_curved_pair_has_spearman_one_and_pearson_below_one():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    frame = pd.DataFrame({"x": x, "cube": x**3})
    assert D.correlation(frame, ["x", "cube"], "spearman").loc["x", "cube"] == pytest.approx(1.0)
    assert D.correlation(frame, ["x", "cube"], "pearson").loc["x", "cube"] < 0.95


def test_an_unknown_correlation_method_is_refused_by_name():
    with pytest.raises(ValueError, match="kendall"):
        D.correlation(pd.DataFrame({"a": [1.0, 2.0]}), ["a"], "kendall")


def test_strong_pairs_are_inclusive_listed_once_and_sorted_by_magnitude():
    corr = pd.DataFrame([[1.0, 0.8, -0.95], [0.8, 1.0, 0.5], [-0.95, 0.5, 1.0]], index=list("abc"), columns=list("abc"))
    pairs = D.strong_pairs(corr, 0.8)
    assert pairs.to_dict(orient="records") == [
        {"feature_a": "a", "feature_b": "c", "rho": -0.95},
        {"feature_a": "a", "feature_b": "b", "rho": 0.8},
    ]


# --------------------------------------------------------------------------- nominal features


def test_nominal_shares_count_missing_as_a_category_per_class():
    frame = pd.DataFrame({"label": [1, 0, 1, 0], "cat_k": ["x", "x", None, "y"]})
    shares = D.nominal_shares(frame, ["cat_k"]).set_index("category")
    assert shares.loc["x", ["count_positive", "count_negative", "share_positive", "share_negative"]].tolist() == [
        1, 1, 0.5, 0.5,
    ]  # fmt: skip
    assert shares.loc["<missing>", ["count_positive", "count_negative", "share_positive"]].tolist() == [1, 0, 0.5]
    assert shares.loc["y", ["count_positive", "share_negative"]].tolist() == [0, 0.5]


def test_cramers_v_is_one_for_perfect_association_and_zero_for_none():
    frame = pd.DataFrame({"label": [1, 1, 0, 0], "cat_same": ["x", "x", "y", "y"], "cat_none": ["x", "y", "x", "y"]})
    v = D.cramers_v(frame, ["cat_same", "cat_none"]).set_index("feature")
    assert v.loc["cat_same", ["categories", "chi2_statistic", "cramers_v"]].tolist() == [2, 4.0, 1.0]
    assert v.loc["cat_none", ["chi2_statistic", "cramers_v"]].tolist() == [0.0, 0.0]


# --------------------------------------------------------------------------- samples and hazards


def test_sample_counts_hold_counts_and_no_identifier():
    frame = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3"],
            "label": [1, 0, 0],
            "kind": ["positive", "random", "hard_100"],
            "label_state": ["positive", "zero", None],
            "fold": [0, 1, 1],
            "group": [7, 8, 8],
            "x": [10.0, 20.0, 30.0],
            "y": [1.0, 2.0, 3.0],
        }
    )
    assert D.sample_counts(frame) == {
        "label": {"0": 2, "1": 1},
        "kind": {"hard_100": 1, "positive": 1, "random": 1},
        "label_state": {"<missing>": 1, "positive": 1, "zero": 1},
        "fold": {"0": 1, "1": 2},
        "samples": 3,
        "groups": 2,
    }


def test_hazard_areas_are_taken_in_the_metric_crs_and_repairs_are_counted():
    bow_tie = Polygon([(500_000, 4_000_000), (500_010, 4_000_010), (500_010, 4_000_000), (500_000, 4_000_010)])
    metric = gpd.GeoDataFrame(
        {"label_state": ["positive", "zero", "positive", "zero"], "source_org": ["A", "B", None, "B"]},
        geometry=[
            box(500_000, 4_000_000, 500_100, 4_000_100),
            box(501_000, 4_000_000, 501_200, 4_000_200),
            bow_tie,
            Polygon(),
        ],
        crs="EPSG:32638",
    )
    geographic = metric.copy()
    geographic.geometry = metric.geometry.to_crs("EPSG:4326")
    summary = D.hazard_summary(geographic, "EPSG:32638")
    assert summary.repair == {"n_hazard_input": 4, "n_hazard_empty_dropped": 1, "n_hazard_made_valid": 1}
    assert summary.areas.loc["positive", "count"] == 2
    assert summary.areas.loc["positive", "sum"] == pytest.approx(10_050.0, rel=1e-4)
    assert summary.areas.loc["zero", ["count", "sum"]].tolist() == [1, pytest.approx(40_000.0, rel=1e-4)]
    assert summary.by_state_org.loc["positive", "A"] == 1
    assert summary.by_state_org.loc["positive", "<missing>"] == 1
    assert summary.by_state_org.loc["zero", "B"] == 2
    assert summary.by_layer["records"].to_dict() == {"<absent>": 4}


def test_markdown_table_rounds_floats_and_keeps_the_index():
    frame = pd.DataFrame({"rho": [0.123456, float("nan")], "n": [3, 4]}, index=pd.Index(["a", "b"], name="feature"))
    assert D.markdown_table(frame, digits=2) == (
        "| feature | rho | n |\n|---|---|---|\n| a | 0.12 | 3 |\n| b |  | 4 |\n"
    )


# --------------------------------------------------------------------------- the script, end to end


def test_the_script_writes_every_table_the_json_and_the_figure(describe_run, on_disk):
    config, cfg = on_disk
    assert describe_run.main(["--config", str(config), "--revision", "abc1234"]) == 0
    names = sorted(p.name for p in _outputs(cfg).iterdir())
    expected = [f"describe_{RUN_ID}.json", f"describe_{RUN_ID}_spearman.png"]
    expected += [f"describe_{RUN_ID}_{table}.{ext}" for table in TABLES for ext in ("csv", "md")]
    assert names == sorted(expected)


def test_a_feature_set_without_nominal_features_writes_every_other_table(describe_run, on_disk, caplog):
    """`base` holds no `cat_*` feature: the nominal tables are left out, everything else is written."""
    config, cfg = on_disk
    record = json.loads(cfg.path("metrics").read_text())
    record["feature_set"] = "base"
    cfg.path("metrics").write_text(json.dumps(record))

    assert describe_run.main(["--config", str(config)]) == 0, caplog.text
    names = sorted(p.name for p in _outputs(cfg).iterdir())
    kept = [table for table in TABLES if table not in ("nominal_shares", "cramers_v")]
    expected = [f"describe_{RUN_ID}.json", f"describe_{RUN_ID}_spearman.png"]
    expected += [f"describe_{RUN_ID}_{table}.{ext}" for table in kept for ext in ("csv", "md")]
    assert names == sorted(expected)
    written = json.loads((_outputs(cfg) / f"describe_{RUN_ID}.json").read_text())
    assert written["feature_set"] == "base"
    assert written["features"]["nominal"] == []


def _keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_keys(v) for v in value)) if value else set()
    return set()


def test_no_output_holds_an_identifier_or_a_coordinate(describe_run, on_disk):
    config, cfg = on_disk
    assert describe_run.main(["--config", str(config)]) == 0
    coordinates = set(pd.read_parquet(cfg.path("features"))[["x", "y"]].to_numpy().ravel().tolist())
    for csv in _outputs(cfg).glob("*.csv"):
        frame = pd.read_csv(csv)
        assert not IDENTIFIERS & set(frame.columns), csv.name
        values = set(frame.select_dtypes("number").to_numpy().ravel().tolist())
        assert not values & coordinates, csv.name
    record = json.loads(next(_outputs(cfg).glob("*.json")).read_text())
    assert not IDENTIFIERS & _keys(record)


def test_the_record_names_inputs_limits_and_features_without_information(describe_run, on_disk):
    config, cfg = on_disk
    assert describe_run.main(["--config", str(config), "--revision", "abc1234"]) == 0
    record = json.loads((_outputs(cfg) / f"describe_{RUN_ID}.json").read_text())
    assert record["run_id"] == RUN_ID
    assert record["revision"] == "abc1234"
    assert record["inputs"] == {
        "features_sha256": _sha256(cfg.path("features")),
        "hazards_sha256": _sha256(cfg.path("hazards")),
    }
    assert record["feature_set"] == "expanded"
    assert record["limits"].startswith("The samples are a design, not a population")
    assert "No p-values are given." in record["limits"]
    assert "chi-square statistic" in record["cramers_v_note"]
    assert set(record["features"]) == {"numeric", "nominal", "no_information"}
    assert set(record["constant_within_class"]) == {"positive", "negative"}
    assert all(name.startswith("cat_") for name in record["features"]["nominal"])
    assert record["hazards"]["absent_fields"] == ["source_org", "source_layer"]
    assert set(record["hazards"]) == {
        "n_hazard_input",
        "n_hazard_empty_dropped",
        "n_hazard_made_valid",
        "absent_fields",
    }


def test_a_hazard_layer_the_run_did_not_use_stops_the_script(describe_run, on_disk):
    config, cfg = on_disk
    record = json.loads(cfg.path("metrics").read_text())
    record["input_digests"]["hazards"]["sha256"] = "0" * 64
    cfg.path("metrics").write_text(json.dumps(record))
    assert describe_run.main(["--config", str(config)]) == 1
    assert not _outputs(cfg).exists()


def test_a_missing_features_file_exits_1_and_writes_nothing(describe_run, on_disk):
    config, cfg = on_disk
    cfg.path("features").unlink()
    assert describe_run.main(["--config", str(config)]) == 1
    assert not _outputs(cfg).exists()


def test_two_runs_write_byte_identical_tables(describe_run, on_disk):
    config, cfg = on_disk
    assert describe_run.main(["--config", str(config)]) == 0
    first = {p.name: p.read_bytes() for p in _outputs(cfg).glob("*") if p.suffix in (".csv", ".md")}
    assert describe_run.main(["--config", str(config)]) == 0
    second = {p.name: p.read_bytes() for p in _outputs(cfg).glob("*") if p.suffix in (".csv", ".md")}
    assert first == second
    assert len(first) == 2 * len(TABLES)
    assert not list(_outputs(cfg).glob("*.partial"))


# --------------------------------------------------------------------------- text from the data (L-08)


def _csv_rows(path: Path) -> list[list[str]]:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def test_text_from_the_data_is_written_to_csv_as_text_in_cells_and_header(describe_run, on_disk):
    """A category and a `source_org` value that a spreadsheet would run as formulas reach the CSV defused."""
    from landrelease import io

    config, cfg = on_disk
    formula = '=HYPERLINK("http://x","y")'
    features = pd.read_parquet(cfg.path("features"))
    column = next(c for c in features.columns if c.startswith(D.NOMINAL_PREFIX))
    features[column] = features[column].astype(object)
    features.loc[features.index[0], column] = formula
    features.to_parquet(cfg.path("features"), index=False)
    hazards = io.read_vec(cfg.path("hazards"), repair=False)
    io.write_vec(hazards.assign(source_org="=1+1"), cfg.path("hazards"))
    record = json.loads(cfg.path("metrics").read_text())
    record["input_digests"]["hazards"]["sha256"] = _sha256(cfg.path("hazards"))
    cfg.path("metrics").write_text(json.dumps(record))

    assert describe_run.main(["--config", str(config)]) == 0
    shares = [cell for row in _csv_rows(_outputs(cfg) / f"describe_{RUN_ID}_nominal_shares.csv") for cell in row]
    assert "'" + formula in shares and formula not in shares
    header = _csv_rows(_outputs(cfg) / f"describe_{RUN_ID}_hazards_by_state_org.csv")[0]
    assert "'=1+1" in header and "=1+1" not in header


def test_a_negative_number_stays_a_number_and_an_index_level_is_defused(describe_run, tmp_path):
    frame = pd.DataFrame(
        {"rho": [-0.25, 0.5], "note": ["-x", "plain"]},
        index=pd.MultiIndex.from_tuples([("a", "+b"), ("@c", "d")], names=["feature", "category"]),
    )
    describe_run.write_tables(tmp_path, "t", {"table": frame})
    assert _csv_rows(tmp_path / "t_table.csv") == [
        ["feature", "category", "rho", "note"],
        ["a", "'+b", "-0.25", "'-x"],
        ["'@c", "d", "0.5", "plain"],
    ]


def test_a_pipe_or_a_line_break_does_not_break_the_markdown_table():
    frame = pd.DataFrame({"x|y": ["a|b", "c" + chr(0x0A) + "d"]}, index=pd.Index(["r|1", "r2"], name="k|ey"))
    assert D.markdown_table(frame).splitlines() == [
        "| k\\|ey | x\\|y |",
        "|---|---|",
        "| r\\|1 | a\\|b |",
        "| r2 | c d |",
    ]


def test_a_run_id_that_is_no_safe_file_name_exits_1_and_writes_nothing(describe_run, on_disk):
    config, cfg = on_disk
    record = json.loads(cfg.path("metrics").read_text())
    record["run_id"] = "../x"
    cfg.path("metrics").write_text(json.dumps(record))
    before = sorted(p.relative_to(cfg.root) for p in cfg.root.rglob("*"))
    assert describe_run.main(["--config", str(config)]) == 1
    assert sorted(p.relative_to(cfg.root) for p in cfg.root.rglob("*")) == before


# --------------------------------------------------------------------------- stale run data, write order (0.7, 0.8)


def test_a_feature_table_without_fold_exits_1_names_it_says_to_re_run_and_writes_nothing(describe_run, on_disk, caplog):
    config, cfg = on_disk
    features = pd.read_parquet(cfg.path("features"))
    features.drop(columns=["fold"]).to_parquet(cfg.path("features"))
    assert describe_run.main(["--config", str(config)]) == 1
    assert "'fold'" in caplog.text and "re-run" in caplog.text, caplog.text
    assert not _outputs(cfg).exists()


def test_a_failure_while_building_the_record_writes_no_table_and_no_figure(describe_run, on_disk, monkeypatch):
    config, cfg = on_disk

    def fails(frame):
        raise ValueError("stub: the record cannot be built")

    monkeypatch.setattr(describe_run.D, "sample_counts", fails)
    assert describe_run.main(["--config", str(config)]) == 1
    assert not _outputs(cfg).exists() or not any(_outputs(cfg).iterdir())

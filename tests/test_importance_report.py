# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/importance_report.py``: both importances per input feature, the groups, and the chart.

The metrics file is written here with literal, invented values in the shape ``train`` records.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "importance_report.py"

PERMUTATION = {
    "units": "mean drop in roc_auc when the column is shuffled",
    "computed_on": "the held-out half of each spatial cross-validation fold, averaged over folds",
    "n_repeats": 5,
    "seed": 42,
}
RANKING = [
    {"feature": "dist_roads", "value": 0.02},
    {"feature": "ndvi2020_p10", "value": 0.005},
    {"feature": "cat_health", "value": 0.0035},
    {"feature": "ndvi2020_p50", "value": 0.0028},
    {"feature": "dist_education", "value": 0.0039},
    {"feature": "dist_health", "value": 0.0018},
    {"feature": "dist_control_areas", "value": -0.0},
]
IMPURITY = [
    {"feature": "dist_roads", "value": 0.30},
    {"feature": "ndvi2020_p10", "value": 0.10},
    {"feature": "ndvi2020_p50", "value": 0.15},
    {"feature": "cat_health_clinic", "value": 0.05},
    {"feature": "cat_health_hospital", "value": 0.02},
    {"feature": "cat_health_", "value": 0.01},
    {"feature": "dist_education", "value": 0.20},
    {"feature": "dist_health", "value": 0.17},
]


def _metrics() -> dict:
    forest = {"cv": {"importance": {**PERMUTATION, "ranking": RANKING}}, "impurity_importance": IMPURITY}
    linear = {"cv": {"importance": {**PERMUTATION, "ranking": RANKING}}, "impurity_importance": None}
    return {"run_id": "abc-20260101T000000Z", "models": {"random_forest": forest, "logistic_regression": linear}}


@pytest.fixture(scope="module")
def report():
    if not SCRIPT.exists():
        raise ModuleNotFoundError(f"No module named 'importance_report': {SCRIPT} does not exist yet")
    spec = importlib.util.spec_from_file_location("importance_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["importance_report"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def written(report, tmp_path) -> Path:
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(_metrics()))
    assert report.main(["--metrics", str(metrics), "--out", str(tmp_path / "report")]) == 0
    return tmp_path / "report"


def test_one_hot_impurity_is_summed_to_its_categorical(report):
    totals = report.impurity_by_feature(IMPURITY, [r["feature"] for r in RANKING])
    assert totals["cat_health"] == pytest.approx(0.08, abs=1e-15)
    assert totals["dist_roads"] == 0.30
    assert totals["dist_control_areas"] is None


def test_a_column_no_feature_owns_is_refused(report):
    with pytest.raises(report.Refused, match="cat_airports_gate"):
        report.impurity_by_feature([{"feature": "cat_airports_gate", "value": 0.1}], ["dist_roads"])


def test_a_model_without_impurity_reports_none(report):
    assert report.impurity_by_feature(None, ["dist_roads"]) is None


def test_every_feature_appears_once_in_permutation_order(written):
    text = (written / "importance_random_forest.md").read_text()
    rows = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert [row.split("`")[1] for row in rows] == [r["feature"] for r in RANKING]
    assert "| 3 | `cat_health` | type of the nearest health facility | 0.003500 | 0.080000 |  |" in rows


def test_the_table_states_where_each_measure_comes_from(written):
    text = (written / "importance_random_forest.md").read_text()
    assert "Run `abc-20260101T000000Z`." in text
    assert "held-out half of each spatial cross-validation fold" in text
    assert "in-sample" in text
    assert "— (no encoded column: all missing at fit)" in text


def test_logistic_regression_is_marked_permutation_only(written):
    text = (written / "importance_logistic_regression.md").read_text()
    assert text.count("— (not recorded for this model)") == len(RANKING)


def test_groups_sum_impurity_and_never_permutation(written):
    text = (written / "importance_groups_random_forest.md").read_text()
    ndvi = next(line for line in text.splitlines() if line.startswith("| vegetation (NDVI 2020) |"))
    services = next(line for line in text.splitlines() if line.startswith("| distance to services"))
    assert ndvi.endswith("| 0.250000 |")
    assert "`ndvi2020_p10` 0.005000 / `ndvi2020_p50` 0.002800" in ndvi
    assert "0.007800" not in ndvi
    assert services.endswith("| 0.370000 |")


def test_the_chart_is_a_png(written):
    png = written / "importance_random_forest.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png.stat().st_size > 10_000


def test_a_model_not_in_the_file_is_refused(report, tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(_metrics()))
    out = tmp_path / "report"
    assert report.main(["--metrics", str(metrics), "--out", str(out), "--model", "xgboost"]) == 1
    assert not out.exists()


# --------------------------------------------------------------------------- names from the file (L-09)


@pytest.mark.parametrize("chart", ["random_forest", "../x"])
def test_a_model_named_like_a_path_is_refused_before_any_write(report, tmp_path, chart):
    """The model names are keys of the metrics file and go into file names; `--model` names the chart's files."""
    metrics = _metrics()
    metrics["models"]["../x"] = metrics["models"]["random_forest"]
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(metrics))
    out = tmp_path / "report"
    assert report.main(["--metrics", str(path), "--out", str(out), "--model", chart]) == 1
    assert not out.exists()
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["metrics.json"]


def _cells(line: str) -> list[str]:
    """The cells of a Markdown table row, split on the pipes that are not escaped."""
    import re

    return re.split(r"(?<!\\)\|", line.strip())[1:-1]


def test_a_feature_name_with_a_pipe_or_a_line_break_keeps_the_table_intact(report, tmp_path, monkeypatch):
    """A name needs a label to be reported (`explain.label` refuses one without), so the test gives it one."""
    metrics = _metrics()
    odd = "dist|roads" + chr(0x0A) + "x"
    monkeypatch.setitem(report.explain.LABELS, odd, "a label | with a pipe")
    for model in metrics["models"].values():
        model["cv"]["importance"] = {**PERMUTATION, "ranking": [{"feature": odd, "value": 0.02}, *RANKING[1:]]}
        model["impurity_importance"] = None
    metrics["run_id"] = "abc" + chr(0x0A) + "# forged heading"
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(metrics))
    out = tmp_path / "report"
    assert report.main(["--metrics", str(path), "--out", str(out)]) == 0

    lines = (out / "importance_random_forest.md").read_text(encoding="utf-8").splitlines()
    header = next(line for line in lines if line.startswith("| # |"))
    row = next(line for line in lines if "dist" in line and "roads" in line)
    assert len(_cells(row)) == len(_cells(header)) == 6
    assert "`dist\\|roads x`" in row and "a label \\| with a pipe" in row
    assert not any(line.startswith("# forged") for line in lines)


# --------------------------------------------------------------------------- wrong shapes, partial writes (0.3, L-09)


@pytest.mark.parametrize("models", [[{"random_forest": {}}], ["random_forest"]], ids=["list-of-dicts", "list-of-names"])
def test_a_models_list_exits_1_without_a_traceback_or_a_file(report, tmp_path, models):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"run_id": "abc-20260101T000000Z", "models": models}))
    out = tmp_path / "report"
    assert report.main(["--metrics", str(path), "--out", str(out)]) == 1
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["metrics.json"]


def test_a_ranking_that_is_not_a_list_exits_1(report, tmp_path):
    metrics = _metrics()
    metrics["models"]["random_forest"]["cv"]["importance"]["ranking"] = 5
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(metrics))
    assert report.main(["--metrics", str(path), "--out", str(tmp_path / "report")]) == 1


def test_a_write_interrupted_on_the_second_file_leaves_no_partial_table(report, tmp_path, monkeypatch):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(_metrics()))
    out = tmp_path / "report"
    real = Path.write_text
    calls = []

    def interrupted(self, text, *args, **kwargs):
        calls.append(self.name)
        if len(calls) == 2:
            real(self, text[: len(text) // 2], *args, **kwargs)
            raise OSError("no space left on device")
        return real(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", interrupted)
    assert report.main(["--metrics", str(path), "--out", str(out)]) == 1
    names = sorted(p.name for p in out.iterdir())
    assert names == ["importance_random_forest.md"], names
    assert (out / "importance_random_forest.md").read_text(encoding="utf-8").rstrip().endswith("|")

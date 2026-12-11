# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Plain-language labels for layers a config adds (owner, 2026-12-11). Synthetic data only.

Pinned here: a layer declared only in a config takes the label set under ``feature_labels`` for its column
``dist_<name>``, or a fallback naming the layer; the labels of the columns code knows (``explain.LABELS``) do not
change and cannot be overridden; ``check`` warns once about unlabelled layers and refuses a malformed section; the
importance report and the cell explanations use the labels; and a label is text only - the feature spec, the samples,
the folds, the cell-feature cache key and the features file are the same with and without labels.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from conftest import _small_config_dict

from landrelease import cell_features as CF
from landrelease import explain, synthetic
from landrelease import features as F
from landrelease import layer_labels as LL
from landrelease.check import ERROR, WARN, check_config
from landrelease.config import load_config
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
ADDED = ("extra_a", "extra_b")
LABEL_A = "distance to the nearest mapped example feature"


def _configs(root: Path, labels: dict | None = None, *, child_paths: bool = True) -> tuple[object, object]:
    """``run.yaml`` (the small run plus two config layers) and ``labelled.yaml`` extending it with ``labels`` only.

    The child has its own samples and features files when ``child_paths``, so both can be written and compared.
    """
    base = _small_config_dict()
    base["paths"]["rasters"] = {**(base["paths"].get("rasters") or {}), **dict.fromkeys(ADDED, "data/raw/roads.gpkg")}
    base["features"]["layers"] = {
        **base["features"]["layers"],
        **{n: {"base": False, "optional": False} for n in ADDED},
    }
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "run.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    child: dict = {"extends": "run.yaml"}
    if child_paths:
        child["paths"] = {
            "samples": "data/processed/samples_labelled.parquet",
            "features": "data/processed/features_labelled.parquet",
        }
    if labels is not None:
        child[LL.CONFIG_KEY] = labels
    (root / "configs" / "labelled.yaml").write_text(yaml.safe_dump(child, sort_keys=False))
    return load_config(root / "configs" / "run.yaml"), load_config(root / "configs" / "labelled.yaml")


def test_the_small_run_declares_the_long_form_layers_this_file_adds_to():
    """A guard on the fixture: the layers are a mapping and the two added names are not code-labelled."""
    base = _small_config_dict()
    assert isinstance(base["features"]["layers"], dict)
    assert not any(f"dist_{n}" in explain.LABELS for n in ADDED)


# --------------------------------------------------------------------------- the labels


def test_a_labelled_layer_takes_its_label_and_an_unlabelled_one_the_fallback(tmp_path):
    _, cfg = _configs(tmp_path, {"extra_a": LABEL_A})
    labels = LL.labels(cfg)
    assert labels["dist_extra_a"] == LABEL_A
    assert labels["dist_extra_b"] == "distance to the nearest feature of layer extra_b"
    assert LL.config_layers(cfg) == list(ADDED)
    assert LL.unlabelled(cfg) == ["extra_b"]


def test_the_labels_of_the_columns_code_knows_do_not_change(tmp_path):
    _, cfg = _configs(tmp_path, {"extra_a": LABEL_A, "extra_b": "b"})
    labels = LL.labels(cfg)
    assert {k: labels[k] for k in explain.LABELS} == explain.LABELS
    assert set(labels) - set(explain.LABELS) == {"dist_extra_a", "dist_extra_b"}


def test_without_a_section_every_config_layer_has_the_fallback(tmp_path):
    run, _ = _configs(tmp_path)
    assert LL.configured(run) == {}
    assert LL.unlabelled(run) == list(ADDED)
    assert LL.labels(run)["dist_extra_a"] == LL.FALLBACK.format(name="extra_a")


def test_a_label_set_in_the_run_reaches_a_config_that_extends_it(tmp_path):
    run, child = _configs(tmp_path, {"extra_b": "b in the child"})
    assert LL.configured(child) == {"extra_b": "b in the child"}
    assert LL.configured(run) == {}


@pytest.mark.parametrize(
    ("section", "words"),
    [
        (["extra_a"], "must map a layer name"),
        ({"no_such_layer": "x"}, "declares no layer"),
        ({"roads": "a new label for roads"}, "labelled in code"),
        ({"extra_a": ""}, "non-empty"),
        ({"extra_a": 5}, "non-empty"),
        ({"extra_a": "two" + chr(10) + "lines"}, "one line"),
        ({"extra_a": "x" * (LL.MAX_CHARS + 1)}, "at most"),
    ],
    ids=["not-a-mapping", "unknown-layer", "code-labelled", "empty", "not-text", "two-lines", "too-long"],
)
def test_a_malformed_section_is_refused_naming_why(tmp_path, section, words):
    _, cfg = _configs(tmp_path, section)
    with pytest.raises(TypeError if isinstance(section, list) else ValueError, match=words):
        LL.labels(cfg)


# --------------------------------------------------------------------------- text only


def test_a_label_enters_neither_the_feature_spec_nor_the_cache_key(tmp_path):
    run, cfg = _configs(tmp_path, {"extra_a": LABEL_A, "extra_b": "b"}, child_paths=False)
    synthetic.generate(run)  # the key reads the inputs' sizes and the boundary's digest
    assert cfg.features == run.features
    assert F.feature_spec(cfg).columns == F.feature_spec(run).columns
    assert CF.cache_key(cfg) == CF.cache_key(run)
    assert CF.cache_dir(cfg) == CF.cache_dir(run)


def test_samples_folds_and_the_features_file_are_identical_with_and_without_labels(tmp_path):
    run, cfg = _configs(tmp_path, {"extra_a": LABEL_A, "extra_b": "b"})
    synthetic.generate(run)
    frames = []
    for c in (run, cfg):
        pipe = Pipeline(c)
        pipe.run_sampling()
        frames.append(pipe.run_features())
    assert run.path("features") != cfg.path("features")  # two files written
    pd.testing.assert_frame_equal(frames[0], frames[1])
    pd.testing.assert_frame_equal(pd.read_parquet(run.path("features")), pd.read_parquet(cfg.path("features")))
    pd.testing.assert_frame_equal(pd.read_parquet(run.path("samples")), pd.read_parquet(cfg.path("samples")))
    assert run.path("features").read_bytes() == cfg.path("features").read_bytes()  # the very same file
    assert run.path("samples").read_bytes() == cfg.path("samples").read_bytes()


# --------------------------------------------------------------------------- check


def _label_findings(report) -> list:
    return [f for f in report.findings if f.scope == "config" and LL.CONFIG_KEY in f.message]


def test_check_warns_once_naming_the_unlabelled_layers(tmp_path):
    run, _ = _configs(tmp_path, {"extra_a": LABEL_A})
    synthetic.generate(run)
    _, cfg = _configs(tmp_path, {"extra_a": LABEL_A})
    found = _label_findings(check_config(cfg))
    assert [f.level for f in found] == [WARN]
    assert "extra_b" in found[0].message and "extra_a" not in found[0].message
    assert "distance to the nearest feature of layer" in found[0].message


def test_check_is_silent_on_labels_when_every_config_layer_has_one(tmp_path):
    run, _ = _configs(tmp_path)
    synthetic.generate(run)
    _, cfg = _configs(tmp_path, {"extra_a": LABEL_A, "extra_b": "b"})
    assert _label_findings(check_config(cfg)) == []


def test_check_refuses_a_malformed_section_as_an_error(tmp_path):
    run, _ = _configs(tmp_path)
    synthetic.generate(run)
    _, cfg = _configs(tmp_path, {"roads": "x"})
    found = _label_findings(check_config(cfg))
    assert [f.level for f in found] == [ERROR]


# --------------------------------------------------------------------------- where the labels are read


def test_explain_label_and_sentence_take_the_given_labels_and_default_to_the_code_s():
    labels = {**explain.LABELS, "dist_extra_a": LABEL_A}
    assert explain.label("dist_extra_a", labels) == LABEL_A
    assert explain.label("dist_roads") == explain.LABELS["dist_roads"]
    with pytest.raises(KeyError, match="dist_extra_a"):
        explain.label("dist_extra_a")
    text = explain.sentence(1, 10, 0.1, 1, 0.2, [("dist_extra_a", 0.1)], [("dist_roads", -0.01)], labels=labels)
    assert LABEL_A in text and explain.LABELS["dist_roads"] in text


def _script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_the_cell_explanations_rank_a_config_layer_under_its_label():
    explain_cells = _script("explain_cells")
    grouped = pd.DataFrame({"dist_extra_a": [0.2, -0.1], "dist_roads": [0.01, 0.0]})
    labels = {**explain.LABELS, "dist_extra_a": LABEL_A}
    rows = explain_cells.ranking(grouped, labels)
    assert rows[0] == {"name": "dist_extra_a", "label": LABEL_A, "mean_abs_contribution": pytest.approx(0.15)}


def _metrics_with(features: list[str]) -> dict:
    ranking = [{"feature": f, "value": 0.01 * (len(features) - i)} for i, f in enumerate(features)]
    importance = {
        "units": "mean drop in roc_auc when the column is shuffled",
        "computed_on": "the held-out half of each fold",
        "n_repeats": 5,
        "seed": 42,
        "ranking": ranking,
    }
    return {"run_id": "abc-20260101T000000Z", "models": {"random_forest": {"cv": {"importance": importance}}}}


def test_the_importance_report_labels_config_layers_from_the_config(tmp_path):
    report = _script("importance_report")
    _, cfg_path = _configs(tmp_path, {"extra_a": LABEL_A}), tmp_path / "configs" / "labelled.yaml"
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(_metrics_with(["dist_extra_a", "dist_roads", "dist_extra_b"])))
    out = tmp_path / "report"
    assert report.main(["--metrics", str(metrics), "--out", str(out), "--config", str(cfg_path)]) == 0
    table = (out / "importance_random_forest.md").read_text(encoding="utf-8")
    assert LABEL_A in table
    assert "distance to the nearest feature of layer extra_b" in table
    assert explain.LABELS["dist_roads"] in table


def test_the_importance_report_without_a_config_still_refuses_an_unknown_column(tmp_path):
    report = _script("importance_report")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(_metrics_with(["dist_extra_a", "dist_roads"])))
    assert report.main(["--metrics", str(metrics), "--out", str(tmp_path / "report")]) == 1
    assert not (tmp_path / "report" / "importance_random_forest.md").exists()


def test_the_importance_report_refuses_a_malformed_label_section_and_writes_nothing(tmp_path):
    report = _script("importance_report")
    _configs(tmp_path, {"roads": "x"})
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps(_metrics_with(["dist_roads"])))
    args = ["--metrics", str(metrics), "--out", str(tmp_path / "report"), "--config"]
    assert report.main([*args, str(tmp_path / "configs" / "labelled.yaml")]) == 1
    assert not (tmp_path / "report").exists()

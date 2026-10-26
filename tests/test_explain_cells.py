# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/explain_cells.py``: path contributions for the cells inside an area budget.

Every test runs on the synthetic scene after a full ``train`` and ``predict`` of the random forest. The
expected cells, ranks and classes are computed here, not taken from the code under test: assessed cells
by score, highest first, ties by cell id, cut at ``floor(share * n + 0.5)`` cells.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
import yaml

from landrelease import io
from landrelease.config import Config
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "explain_cells.py"
BUDGETS = (0.01, 0.02, 0.05, 0.10)
#: Built from two halves so that this file does not trip the scan it defines.
FORBIDDEN_WORD = re.compile(r"\b" + "SH" + "AP" + r"\b")
COLUMNS = [
    "cell_id",
    "risk",
    "budget_rank",
    "budget_class",
    "bias",
    "top1",
    "top2",
    "top3",
    "top1_contribution",
    "top2_contribution",
    "top3_contribution",
    "sentence",
    "geometry",
]
SHIPPED = ["src", "scripts", "tests", "docs", "configs", "parser", "reports", "notebooks", "workspaces/_template"]
SHIPPED_FILES = ["README.md", "THIRD_PARTY_DATA.md", "PROVENANCE.md", "CITATION.cff", "pyproject.toml"]
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".cff", ".txt", ".json", ".ipynb"}


@pytest.fixture(scope="module")
def explain_cells():
    if not SCRIPT.exists():
        raise ModuleNotFoundError(f"No module named 'explain_cells': {SCRIPT} does not exist yet")
    spec = importlib.util.spec_from_file_location("explain_cells", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["explain_cells"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def predicted(tmp_path_factory) -> tuple[Path, Config]:
    """The synthetic scene trained and predicted once for the module, with its config as YAML."""
    from conftest import _small_config_dict

    root = tmp_path_factory.mktemp("explain")
    raw = _small_config_dict()
    config = root / "configs" / "run.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(raw))
    cfg = Config.from_dict(raw, root=root)
    pipe = Pipeline(cfg)
    pipe.generate_synthetic()
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    pipe.run_predict()
    return config, cfg


@pytest.fixture
def workspace(predicted, tmp_path) -> tuple[Path, Config]:
    """A private copy of the predicted scene, for tests that change or write files."""
    _, cfg = predicted
    root = tmp_path / "copy"
    shutil.copytree(cfg.root, root)
    return root / "configs" / "run.yaml", Config.from_dict(cfg.raw, root=root)


def _outputs(cfg: Config) -> tuple[Path, Path]:
    out = cfg.path("predictions").parent
    return out / "explanations_run.gpkg", out / "explanations_run.json"


def _mapped(cfg: Config) -> gpd.GeoDataFrame:
    return gpd.read_file(cfg.path("predictions")).sort_values("cell_id").reset_index(drop=True)


def _expected_budget(cfg: Config, share: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell ids of the budget, best first, and every assessed cell's class 1-5 by cell id."""
    mapped = _mapped(cfg).dropna(subset=["risk"])
    order = np.lexsort((mapped["cell_id"].to_numpy(), -mapped["risk"].to_numpy()))
    ids = mapped["cell_id"].to_numpy()[order]
    cuts = [int(np.floor(b * len(ids) + 0.5)) for b in BUDGETS]
    classes = np.searchsorted(cuts, np.arange(len(ids)), side="right") + 1
    k = int(np.floor(share * len(ids) + 0.5))
    return ids[:k], dict(zip(ids.tolist(), classes.tolist(), strict=True))


def _run(module, config: Path, *extra: str) -> int:
    return module.main(["--config", str(config), *extra])


# --------------------------------------------------------------- the cells


def test_the_ten_percent_budget_is_explained_best_first_with_ranks_one_to_n(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    layer = gpd.read_file(_outputs(cfg)[0])
    ids, _ = _expected_budget(cfg, 0.10)
    assert len(ids) > 0
    assert layer["cell_id"].tolist() == ids.tolist()
    assert layer["budget_rank"].tolist() == list(range(1, len(ids) + 1))


def test_budget_class_equals_the_heat_map_class(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    layer = gpd.read_file(_outputs(cfg)[0])
    _, classes = _expected_budget(cfg, 0.10)
    assert layer["budget_class"].tolist() == [classes[c] for c in layer["cell_id"]]
    assert set(layer["budget_class"]) <= {1, 2, 3, 4}


def test_the_risk_and_geometry_are_those_of_the_mapped_cells(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    layer = gpd.read_file(_outputs(cfg)[0]).set_index("cell_id")
    mapped = _mapped(cfg).set_index("cell_id").loc[layer.index]
    assert np.array_equal(layer["risk"].to_numpy(), mapped["risk"].to_numpy())
    assert layer.geometry.geom_equals(mapped.geometry).all()


def test_sample_writes_exactly_the_n_best_cells(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config, "--sample", "3") == 0
    layer = gpd.read_file(_outputs(cfg)[0])
    ids, _ = _expected_budget(cfg, 0.10)
    assert layer["cell_id"].tolist() == ids[:3].tolist()
    assert layer["budget_rank"].tolist() == [1, 2, 3]


def test_a_smaller_budget_explains_fewer_cells(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config, "--budget", "0.05") == 0
    ids, _ = _expected_budget(cfg, 0.05)
    assert gpd.read_file(_outputs(cfg)[0])["cell_id"].tolist() == ids.tolist()


# --------------------------------------------------------------- what the outputs hold


def test_the_layer_holds_no_feature_value_only_names_and_contributions(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    assert list(gpd.read_file(_outputs(cfg)[0]).columns) == COLUMNS


def test_the_sentence_states_rank_budget_and_class(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    layer = gpd.read_file(_outputs(cfg)[0])
    k = len(layer)
    first = layer.iloc[0]
    assert first["sentence"].startswith(f"Ranked 1 of {k:,} in the 10 % budget (")
    assert "Path contributions: " in first["sentence"]
    assert all(s.count("the score") == 3 for s in layer["sentence"])


def test_metadata_and_summary_name_the_method_the_run_and_the_limits(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    gpkg, summary_path = _outputs(cfg)
    meta = pyogrio.read_info(gpkg)["layer_metadata"]
    run_id = pyogrio.read_info(cfg.path("predictions"))["layer_metadata"]["run_id"]
    summary = json.loads(summary_path.read_text())
    for record in (meta, summary):
        assert record["method"] == "path contributions"
        assert record["run_id"] == run_id
        assert record["model"] == "random_forest"
        assert float(record["budget"]) == 0.10
        assert "not Shapley values" in str(record["limits"])
    assert summary["n_explained"] == len(gpd.read_file(gpkg))


def test_the_summary_ranks_features_and_groups_by_mean_absolute_contribution(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    ranking = json.loads(_outputs(cfg)[1].read_text())["ranking"]
    values = [row["mean_abs_contribution"] for row in ranking]
    names = [row["name"] for row in ranking]
    assert values == sorted(values, reverse=True)
    assert "group_services" in names
    assert not {"dist_education", "dist_health", "dist_financial"} & set(names)
    assert all(row["label"] for row in ranking)


def test_no_output_uses_the_forbidden_word(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    gpkg, summary = _outputs(cfg)
    texts = [summary.read_text(), json.dumps(pyogrio.read_info(gpkg)["layer_metadata"])]
    texts += gpd.read_file(gpkg)["sentence"].tolist()
    assert [t for t in texts if FORBIDDEN_WORD.search(t)] == []


# --------------------------------------------------------------- refusals


def test_a_model_of_another_run_is_refused_and_nothing_written(explain_cells, workspace):
    config, cfg = workspace
    io.write_vec(_mapped(cfg), cfg.path("predictions"), layer_metadata={"run_id": "another-run"})
    assert _run(explain_cells, config) == 1
    assert [p.exists() for p in _outputs(cfg)] == [False, False]


def test_a_score_that_differs_from_the_mapped_risk_is_refused(explain_cells, workspace):
    config, cfg = workspace
    mapped = _mapped(cfg)
    run_id = pyogrio.read_info(cfg.path("predictions"))["layer_metadata"]["run_id"]
    mapped["risk"] = mapped["risk"] + 1e-9
    io.write_vec(mapped, cfg.path("predictions"), layer_metadata={"run_id": run_id})
    assert _run(explain_cells, config) == 1
    assert [p.exists() for p in _outputs(cfg)] == [False, False]


@pytest.mark.parametrize("extra", [["--budget", "0.2"], ["--sample", "0"], ["--model", "xgboost"]])
def test_an_unusable_request_is_refused(explain_cells, workspace, extra):
    config, cfg = workspace
    assert _run(explain_cells, config, *extra) == 1
    assert [p.exists() for p in _outputs(cfg)] == [False, False]


# --------------------------------------------------------------- shipped words


def test_no_shipped_text_uses_the_forbidden_word():
    files = [REPO / f for f in SHIPPED_FILES]
    for directory in SHIPPED:
        files += [p for p in (REPO / directory).rglob("*") if p.suffix in TEXT_SUFFIXES and p.is_file()]
    hits = [str(p.relative_to(REPO)) for p in files if FORBIDDEN_WORD.search(p.read_text(encoding="utf-8"))]
    assert hits == []


def test_readme_and_metrics_doc_describe_path_contributions():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    metrics = (REPO / "docs" / "metrics.md").read_text(encoding="utf-8")
    assert "scripts/explain_cells.py" in readme
    assert "explanations_<config>.gpkg" in readme
    assert "## Per-cell path contributions" in metrics
    assert "not Shapley values" in " ".join(metrics.split())

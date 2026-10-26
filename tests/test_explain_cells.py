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
SLOTS = ["raise1", "raise2", "raise3", "lower1"]
COLUMNS = [
    "cell_id",
    "risk",
    "budget_rank",
    "budget_class",
    "bias",
    "reference_score",
    *[f"{slot}{suffix}" for slot in SLOTS for suffix in ("", "_contribution", "_contribution_vs_bias")],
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


def test_the_sentence_states_rank_budget_class_and_the_reference(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    layer = gpd.read_file(_outputs(cfg)[0])
    reference = json.loads(_outputs(cfg)[1].read_text())["reference"]
    k = len(layer)
    first = layer.iloc[0]
    assert first["sentence"].startswith(
        f"Ranked 1 of {k:,} in the 10 % budget; heat-map class top 1 % of area by model rank. "
        f"Compared with the country average (score {reference['score']:.3f}): "
    )
    lowered = [s for s in layer["sentence"] if " lowered most by " in s]
    assert all(s.index(" raised ") < s.index(" lowered ") for s in lowered)
    unlowered = [s for s in layer["sentence"] if " lowered most by " not in s]
    assert all(s.endswith("; no factor lowers it notably.") for s in unlowered)
    assert not any("the score" in s for s in layer["sentence"])


def test_the_reference_is_the_mean_mapped_score_of_the_reference_cells(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    reference = json.loads(_outputs(cfg)[1].read_text())["reference"]
    assessed = _mapped(cfg)["risk"].dropna()
    # The synthetic grid holds fewer cells than the sample, so every assessed cell is a reference cell.
    assert len(assessed) < explain_cells.REFERENCE_CELLS
    assert reference["n_cells"] == len(assessed)
    assert abs(reference["score"] - assessed.mean()) < 1e-12
    assert reference["seed"] == cfg.project.seed
    assert reference["name"] == "the country average"
    layer = gpd.read_file(_outputs(cfg)[0])
    assert np.allclose(layer["reference_score"], reference["score"], rtol=0, atol=0)


def test_the_named_factors_sit_on_their_side_of_the_reference(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    layer = gpd.read_file(_outputs(cfg)[0])
    for slot in ("raise1", "raise2", "raise3"):
        named = layer[slot].notna()
        assert (layer.loc[named, f"{slot}_contribution"] > 0).all()
        assert layer.loc[~named, f"{slot}_contribution"].isna().all()
    named = layer["lower1"].notna()
    assert (layer.loc[named, "lower1_contribution"] <= -0.001).all()
    assert layer.loc[~named, "lower1_contribution"].isna().all()
    raised = layer.loc[layer["raise2"].notna()]
    assert (raised["raise1_contribution"] >= raised["raise2_contribution"]).all()


def test_each_factor_keeps_its_value_against_the_bias(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    layer = gpd.read_file(_outputs(cfg)[0])
    means = json.loads(_outputs(cfg)[1].read_text())["reference"]["feature_means"]
    for slot in SLOTS:
        named = layer.loc[layer[slot].notna()]
        expected = named[f"{slot}_contribution"] + named[slot].map(means)
        assert np.max(np.abs((named[f"{slot}_contribution_vs_bias"] - expected).to_numpy()), initial=0.0) < 1e-12


def test_a_reference_sample_is_seeded_distinct_and_assessed_only(explain_cells):
    mapped = gpd.GeoDataFrame(
        {"cell_id": np.arange(10), "risk": [0.1, np.nan, 0.3, 0.4, np.nan, 0.6, 0.7, 0.8, 0.9, 1.0]},
        geometry=gpd.points_from_xy(np.arange(10), np.zeros(10)),
    )
    first = explain_cells.reference_cells(mapped, 5, 42)
    assert first["cell_id"].tolist() == explain_cells.reference_cells(mapped, 5, 42)["cell_id"].tolist()
    assert first["cell_id"].is_unique and first["risk"].notna().all() and len(first) == 5
    assert len(explain_cells.reference_cells(mapped, 50, 42)) == 8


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
        assert "the country average" in str(record["reference"])
        assert float(record["reference_score"]) == pytest.approx(summary["reference"]["score"], abs=1e-12)
    assert summary["n_explained"] == len(gpd.read_file(gpkg))


def test_the_summary_ranks_features_and_groups_by_mean_absolute_contribution(explain_cells, workspace):
    config, cfg = workspace
    assert _run(explain_cells, config) == 0
    summary = json.loads(_outputs(cfg)[1].read_text())
    for key in ("ranking", "ranking_vs_bias"):
        values = [row["mean_abs_contribution"] for row in summary[key]]
        names = [row["name"] for row in summary[key]]
        assert values == sorted(values, reverse=True)
        assert "group_services" in names
        assert not {"dist_education", "dist_health", "dist_financial"} & set(names)
        assert all(row["label"] for row in summary[key])
    assert summary["ranking_reference"] == "the country average"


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
    assert "the country average" in metrics
    assert "_contribution_vs_bias" in metrics
    assert "at least 0.001" in metrics

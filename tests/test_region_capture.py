# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/region_capture.py``: K1, the run's stored out-of-fold surface inside a study region (owner, 2026-12-07,
item 4b).

Written before the script. Pinned: only the cells whose centre lies inside the boundary count, and only their
positive hazard ground and sites; the budgets are shares of the region's scored cells; per stored surface the capture
at the four budgets and their mean, the sites found and the sites found at random; over several surfaces their mean
and sd; no refit. A set none of whose repeats holds a surface is refused with the count (a seeded repeat keeps no
cell scores). No path, coordinate or record value in the output.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box
from tuning_fixtures import build_run

from landrelease import cell_sample as CS

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("region_capture", REPO / "scripts" / "region_capture.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["region_capture"] = module
    spec.loader.exec_module(module)
    return module


R = _load()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("region_capture")
    path, cfg = build_run(root)
    return path, cfg, root


def _boundary(path: Path, bounds, crs) -> Path:
    gpd.GeoDataFrame({"name": ["k"]}, geometry=[box(*bounds)], crs=crs).to_file(path, driver="GPKG")
    return path


def _repeat(set_dir: Path, name: str, surface: Path) -> None:
    folder = set_dir / name
    folder.mkdir(parents=True)
    shutil.copy(surface, folder / "oof_surface.parquet")


def test_the_figures_of_a_region_by_hand():
    # 100 scored cells of weight 1, ground on cells 3 and 50: the budgets flag 1, 2, 5 and 10 cells
    sample = CS.CellSample(np.arange(100), np.zeros(100, int), np.ones(100), np.zeros(100), 100.0)
    ground = np.zeros(100)
    ground[[3, 50]] = [6.0, 2.0]
    sample = CS.CellSample(sample.cell, sample.group, sample.weight, ground, 100.0)
    score = np.linspace(0.0, 1.0, 100)
    score[3] = 2.0  # the top cell
    figures = R.figures(sample, score, np.array([3, 50, 50]), np.array([0, 1, 1]))
    # every budget (1, 2, 5, 10 cells) flags cell 3 and not cell 50 (rank 50 of 100)
    assert figures.capture == pytest.approx([0.75, 0.75, 0.75, 0.75])
    assert figures.found == pytest.approx([0.5, 0.5, 0.5, 0.5])
    # site 0 has one cell, site 1 one cell (listed twice): each found with the budget's chance
    assert figures.chance == pytest.approx([0.01, 0.02, 0.05, 0.10])


def test_mean_and_sd_over_surfaces():
    assert R.mean_sd([[0.2, None], [0.4, None]]) == ([pytest.approx(0.3), None], [pytest.approx(0.1414213562), None])
    assert R.mean_sd([[0.2, 0.1]]) == ([0.2, 0.1], [None, None])


def test_the_region_keeps_only_the_cells_whose_centre_lies_inside(run, tmp_path):
    _, cfg, _ = run
    grid = R.load_grid(cfg)
    boundary = _boundary(tmp_path / "half.gpkg", (400000, 3700000, 410000, 3720000), grid.crs)
    inside = R.region_cells(grid, R.read_boundary(boundary, grid.crs))
    assert 0 < len(inside) < len(grid)
    assert (grid["x"].to_numpy()[inside] < 410000).all()
    assert (grid["x"].to_numpy()[np.setdiff1d(np.arange(len(grid)), inside)] > 410000).all()


def test_the_report_for_one_surface(run, tmp_path, capsys):
    path, cfg, root = run
    grid = R.load_grid(cfg)
    boundary = _boundary(tmp_path / "k.gpkg", (400000, 3700000, 412000, 3720000), grid.crs)
    argv = ["--config", str(path), "--boundary", str(boundary), "--surface", str(cfg.path("oof_surface"))]
    assert R.main(argv) == 0
    out = capsys.readouterr().out
    assert out.startswith("region: cells ")
    assert "not comparable with the figures of the whole run" in out
    assert "surface 1 | random_forest | capture " in out and ", mean " in out
    assert "surface 1 | random_forest | sites found, share per budget: " in out
    assert "surface 1 | random_forest | sites found at random (expected share per budget): " in out
    assert "surface 1 | lightgbm | capture " in out
    assert "over 1 surface(s) | random_forest | capture mean " in out and "sd none" in out
    assert str(root) not in out and str(tmp_path) not in out


def test_high_scores_outside_the_region_change_nothing(run, tmp_path, capsys):
    path, cfg, _ = run
    grid = R.load_grid(cfg)
    boundary = _boundary(tmp_path / "k.gpkg", (400000, 3700000, 412000, 3720000), grid.crs)
    surface = pd.read_parquet(cfg.path("oof_surface"))
    outside = set(np.flatnonzero(grid["x"].to_numpy() > 412000).tolist())
    changed = surface.assign(score=np.where(surface["cell_id"].isin(outside), 5.0, surface["score"]))
    changed.to_parquet(tmp_path / "changed.parquet", index=False)
    base = ["--config", str(path), "--boundary", str(boundary)]
    assert R.main([*base, "--surface", str(cfg.path("oof_surface"))]) == 0
    first = capsys.readouterr().out
    assert R.main([*base, "--surface", str(tmp_path / "changed.parquet")]) == 0
    assert capsys.readouterr().out == first


def test_a_set_reads_every_repeat_with_a_surface(run, tmp_path, capsys):
    path, cfg, _ = run
    grid = R.load_grid(cfg)
    boundary = _boundary(tmp_path / "k.gpkg", (400000, 3700000, 412000, 3720000), grid.crs)
    set_dir = tmp_path / "set"
    _repeat(set_dir, "seed_42", cfg.path("oof_surface"))
    _repeat(set_dir, "seed_1", cfg.path("oof_surface"))
    (set_dir / "seed_2").mkdir()
    argv = ["--config", str(path), "--boundary", str(boundary), "--set", str(set_dir), "--models", "random_forest"]
    assert R.main(argv) == 0
    out = capsys.readouterr().out
    assert "surfaces: 2 of 3 repeats hold one" in out
    assert "seed_1 | random_forest | capture " in out and "seed_42 | random_forest | capture " in out
    assert "over 2 surface(s) | random_forest | capture mean " in out
    assert "lightgbm" not in out


def test_a_set_without_any_surface_is_refused_with_the_count(run, tmp_path, capsys):
    path, cfg, _ = run
    grid = R.load_grid(cfg)
    boundary = _boundary(tmp_path / "k.gpkg", (400000, 3700000, 412000, 3720000), grid.crs)
    set_dir = tmp_path / "seeded"
    for name in ("seed_42", "seed_1"):
        (set_dir / name).mkdir(parents=True)
    argv = ["--config", str(path), "--boundary", str(boundary), "--set", str(set_dir)]
    assert R.main(argv) == 1
    err = capsys.readouterr().err
    assert "0 of 2 repeats hold a cell surface" in err and str(tmp_path) not in err


def test_a_boundary_without_a_scored_cell_is_refused(run, tmp_path, capsys):
    path, cfg, _ = run
    grid = R.load_grid(cfg)
    boundary = _boundary(tmp_path / "far.gpkg", (0, 0, 1000, 1000), grid.crs)
    argv = ["--config", str(path), "--boundary", str(boundary), "--surface", str(cfg.path("oof_surface"))]
    assert R.main(argv) == 1
    assert "no cell of the run's grid lies inside the boundary" in capsys.readouterr().err

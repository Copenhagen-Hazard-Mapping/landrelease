# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Render the field-map mock-ups from synthetic scenes, through the real code path.

Builds two synthetic workspaces in a temporary directory from ``configs/default.yaml`` (random forest only, no
permutation importance): a dense scene with 30 hazards (the default ``min_sites``) and a sparse one with 8. Each runs
``run-all``.

**A stated synthetic signal** (owner, 2026-11-24: the mock-ups judge wording and looks, so the classes should show
different words, the top class near "about half"). The generator's own signal is weak - hazard ground is a large
share of the scene and the default sampling draws hard negatives beside every hazard - so the top class held about a
tenth. Each scene therefore gets one extra raster feature, ``mockup_signal``: a Gaussian peak on every hazard's
centroid, its width :data:`SIGNAL_WIDTH` times the hazard's equivalent radius, plus Gaussian noise of sd
:data:`SIGNAL_NOISE`. It is built from the hazards themselves, so it shows nothing about a real model's skill. A stated
synthetic noise band (band 0.05, the fine ladder's widest) stands in for the repeats until they exist. Then, into
``--out-dir``:

The dense scene has no cell without data, so the hatch would never show. The script therefore blanks the final
surface's scores in one stated square (:data:`GAP`, a share of the scene's extent) before drawing: a synthetic gap,
printed with its cell count. Everything after that is the real code path.

* ``variant_A.png`` / ``.pdf`` - dense scene, area-share rule at 2 / 5 / 10 %;
* ``variant_B.png`` / ``.pdf`` - dense scene, hazard-share rule;
* ``variant_B_sparse.png`` - sparse scene, hazard-share rule, which falls back to A and says too few hazards;
* ``qgis/`` - the dense scene's variant-A outputs of ``field-map`` named ``priority_synthetic.*``, with the
  styles and the scene's boundary, for the owner's QGIS check.

Every face carries the mock-up mark; the renderer always draws it. Nothing is read from a workspace.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml

from landrelease import field_map as FM
from landrelease import field_output as FO
from landrelease import field_render as FR
from landrelease.config import Config
from landrelease.pipeline import Pipeline
from landrelease.safe_text import configure_logging

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
MODEL = "random_forest"
#: The stated synthetic band: sd 0.025 per class, so a band of 0.05.
SYNTHETIC_SD = 0.025
SCENES = {"dense": 30, "sparse": 8}
#: The mock-up signal raster: peak width as a share of each hazard's equivalent radius, noise sd, its seed.
SIGNAL_WIDTH = 0.5
SIGNAL_NOISE = 0.05
SIGNAL_SEED = 11
SIGNAL_PATH = "data/raw/mockup_signal.tif"
#: The synthetic gap: (x0, y0, x1, y1) as shares of the scene's extent.
GAP = (0.08, 0.08, 0.22, 0.22)


def scene(root: Path, n_hazards: int, rule: str) -> Config:
    """A synthetic workspace under ``root`` from the default config, run through ``run-all``."""
    data = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    data["models"] = {"enabled": [MODEL], MODEL: (data.get("models") or {}).get(MODEL) or {}}
    data["evaluation"]["permutation_importance"] = {"enabled": False}
    data["synthetic"] = {**(data.get("synthetic") or {}), "n_hazards": n_hazards}
    data["field"] = {"rule": rule}
    data["paths"] = {**data["paths"], "rasters": {**(data["paths"].get("rasters") or {}), "mockup_signal": SIGNAL_PATH}}
    data["features"]["rasters"] = {**data["features"]["rasters"], "mockup_signal": {"base": True}}
    cfg = Config.from_dict(data, root=root)
    pipe = Pipeline(cfg)
    pipe.generate_synthetic()
    signal_raster(cfg)
    pipe.run_all()
    return cfg


def signal_raster(cfg: Config) -> Path:
    """The mock-up signal on the population raster's grid: a peak per hazard centroid, plus noise."""
    with rasterio.open(cfg.path("population")) as src:
        profile, transform, shape = src.profile, src.transform, src.shape
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    xs, ys = (np.asarray(v).reshape(shape) for v in rasterio.transform.xy(transform, rows, cols))
    signal = np.zeros(shape)
    for geom in gpd.read_file(cfg.path("hazards")).geometry:
        centre, radius = geom.centroid, np.sqrt(geom.area / np.pi)
        peak = np.exp(-((xs - centre.x) ** 2 + (ys - centre.y) ** 2) / (2 * (SIGNAL_WIDTH * radius) ** 2))
        signal = np.maximum(signal, peak)
    signal += np.random.default_rng(SIGNAL_SEED).normal(0, SIGNAL_NOISE, shape)
    path = cfg.root / SIGNAL_PATH
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(signal.astype(profile["dtype"]), 1)
    return path


def with_rule(cfg: Config, rule: str) -> Config:
    """The same workspace under another field rule."""
    data = dict(cfg.raw) | {"field": {"rule": rule}}
    return Config.from_dict(data, root=cfg.root)


def synthetic_gap(cfg: Config) -> int:
    """Blank the final surface's scores of the cells in :data:`GAP`; return how many were blanked."""
    cells = gpd.read_file(cfg.path("predictions"), columns=["cell_id"])
    minx, miny, maxx, maxy = cells.total_bounds
    x0, y0, x1, y1 = GAP
    x, y = cells.geometry.x, cells.geometry.y
    inside = (x >= minx + x0 * (maxx - minx)) & (x <= minx + x1 * (maxx - minx))
    inside &= (y >= miny + y0 * (maxy - miny)) & (y <= miny + y1 * (maxy - miny))
    gap = set(cells.loc[inside, "cell_id"])
    surface = pd.read_parquet(cfg.path("final_surface"))
    surface.loc[surface["cell_id"].isin(gap), "score"] = np.nan
    surface.to_parquet(cfg.path("final_surface"), index=False)
    return len(gap)


def band_file(root: Path) -> Path:
    path = root / "noise_band.synthetic.json"
    body = {"schema": FM.NOISE_SCHEMA, "models": {MODEL: {"class_held_sd": [SYNTHETIC_SD] * FM.N_CLASSES}}}
    path.write_text(json.dumps(body))
    return path


def render(cfg: Config, band: Path, out: Path, name: str, *, pdf: bool) -> list[Path]:
    figure = FO.mockup_figure(cfg, MODEL, band)
    written = [FR.save_png(figure, out / f"{name}.png")]
    if pdf:
        written.append(FR.save_pdf(figure, out / f"{name}.pdf"))
    return written


def qgis_files(cfg: Config, band: Path, out: Path) -> list[Path]:
    """The dense scene's variant-A field map, renamed for the QGIS check, with the boundary beside it."""
    target = out / "qgis"
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for path in FO.run_field_map(cfg, MODEL, band):
        copy = target / path.name.replace(MODEL, "synthetic")
        shutil.copyfile(path, copy)
        written.append(copy)
    boundary = cfg.path("boundary")
    written.append(Path(shutil.copyfile(boundary, target / f"boundary{boundary.suffix}")))
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    configure_logging(logging.INFO, "%(levelname)s %(message)s")
    with tempfile.TemporaryDirectory(prefix="field_mockup_") as tmp:
        dense = scene(Path(tmp) / "dense", SCENES["dense"], "area_share")
        sparse = scene(Path(tmp) / "sparse", SCENES["sparse"], "hazard_share")
        band = band_file(Path(tmp))
        print(f"synthetic gap: {synthetic_gap(dense)} cell(s) of the dense scene blanked")
        written = render(dense, band, args.out_dir, "variant_A", pdf=True)
        written += render(with_rule(dense, "hazard_share"), band, args.out_dir, "variant_B", pdf=True)
        written += render(sparse, band, args.out_dir, "variant_B_sparse", pdf=False)
        written += qgis_files(dense, band, args.out_dir)
        for name, cfg in (("dense A", dense), ("dense B", with_rule(dense, "hazard_share")), ("sparse B", sparse)):
            print(f"{name}:")
            for line in FO.summary_lines(cfg, MODEL, band):
                print(f"  {line}")
    print(f"wrote {len(written)} file(s) into {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

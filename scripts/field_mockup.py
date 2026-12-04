# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Render the field-map mock-ups from synthetic scenes, through the real code path.

Builds three synthetic workspaces in a temporary directory from ``configs/default.yaml`` (random forest only, no
permutation importance): a dense scene with 30 hazards (the default ``min_sites``), a sparse one with 8, and a
weak-ranking one with 30 (owner, 2026-12-04). Each runs ``run-all``.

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

**The weak-ranking scene** (owner, 2026-12-04: "as on a country-wide map", most hazard ground in the lowest class)
puts the signal's peak on only a stated share of the hazards (:data:`WEAK_SHARE`, drawn with :data:`SIGNAL_SEED`) and
leaves out the population feature (:data:`WEAK_DROP`), which the generator builds around every hazard, so the ranking
finds the peaked hazards and misses the rest. The script prints what each class held; the owner asked for about a
sixth, a tenth, a tenth and three fifths (measured 2026-12-04: 0.189, 0.111, 0.127, 0.573).

**Invented names** (owner, 2026-12-04): each scene gets a layer of towns ("Town A" ...), points on the scene's
buildings with an invented population, and a copy of its waterways named "River 1" ..., longest first; both are
``field.place_labels``, so the page shows where names go. The cut-off and the area's name are stated constants
(:data:`PLACE`). No real name is used anywhere.

* ``variant_A.png`` / ``.pdf`` - dense scene, area-share rule at 2 / 5 / 10 %;
* ``variant_B.png`` / ``.pdf`` - dense scene, hazard-share rule;
* ``variant_B_sparse.png`` - sparse scene, hazard-share rule, which falls back to A and says too few hazards;
* ``variant_A_weak.png`` / ``.pdf`` - weak-ranking scene, area-share rule;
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
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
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
SCENES = {"dense": 30, "sparse": 8, "weak": 30}
#: The weak-ranking scene: the share of its hazards whose centroid gets a signal peak (13 of 30), and the feature it
#: leaves out - the generator builds the population raster around every hazard, which alone ranked well.
WEAK_SHARE = 13 / 30
WEAK_DROP = ("population",)
#: The stated cut-off and area name of every mock-up face: invented.
PLACE = FR.Place(date(2026, 6, 30), "Area A")
#: The invented label layers: towns on buildings with an invented population, rivers named by length.
TOWNS_PATH, RIVERS_PATH = "data/raw/mockup_towns.gpkg", "data/raw/mockup_rivers.gpkg"
#: Where the invented towns go, as shares of the buildings' extent: on the building nearest each spot.
TOWN_SPOTS = ((0.5, 0.5), (0.22, 0.75), (0.78, 0.28), (0.25, 0.25), (0.75, 0.8))
N_TOWNS = len(TOWN_SPOTS)
PLACE_LABELS = [
    {"path": TOWNS_PATH, "name_field": "name", "size_field": "population", "count": N_TOWNS},
    {"path": RIVERS_PATH, "name_field": "name", "count": 2},
]
#: The mock-up signal raster: peak width as a share of each hazard's equivalent radius, noise sd, its seed.
SIGNAL_WIDTH = 0.5
SIGNAL_NOISE = 0.05
SIGNAL_SEED = 11
SIGNAL_PATH = "data/raw/mockup_signal.tif"
#: The synthetic gap: (x0, y0, x1, y1) as shares of the scene's extent.
GAP = (0.08, 0.08, 0.22, 0.22)


def scene(root: Path, n_hazards: int, rule: str, signal_share: float = 1.0, drop: Sequence[str] = ()) -> Config:
    """A synthetic workspace under ``root`` from the default config, run through ``run-all``; the signal peaks on
    ``signal_share`` of the hazards, and the features named in ``drop`` are left out."""
    data = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    data["models"] = {"enabled": [MODEL], MODEL: (data.get("models") or {}).get(MODEL) or {}}
    data["evaluation"]["permutation_importance"] = {"enabled": False}
    data["synthetic"] = {**(data.get("synthetic") or {}), "n_hazards": n_hazards}
    data["field"] = {"rule": rule, "place_labels": PLACE_LABELS}
    data["paths"] = {**data["paths"], "rasters": {**(data["paths"].get("rasters") or {}), "mockup_signal": SIGNAL_PATH}}
    data["features"]["rasters"] = {**data["features"]["rasters"], "mockup_signal": {"base": True}}
    for kind in ("layers", "rasters"):
        data["features"][kind] = {k: v for k, v in data["features"][kind].items() if k not in drop}
    cfg = Config.from_dict(data, root=root)
    pipe = Pipeline(cfg)
    pipe.generate_synthetic()
    signal_raster(cfg, signal_share)
    invented_names(cfg)
    pipe.run_all()
    return cfg


def signal_raster(cfg: Config, share: float) -> Path:
    """The mock-up signal on the population raster's grid: a peak on ``share`` of the hazard centroids, plus noise."""
    with rasterio.open(cfg.path("population")) as src:
        profile, transform, shape = src.profile, src.transform, src.shape
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    xs, ys = (np.asarray(v).reshape(shape) for v in rasterio.transform.xy(transform, rows, cols))
    signal = np.zeros(shape)
    hazards = gpd.read_file(cfg.path("hazards")).geometry
    chosen = np.random.default_rng(SIGNAL_SEED).permutation(len(hazards))[: round(share * len(hazards))]
    for geom in hazards.iloc[sorted(chosen)]:
        centre, radius = geom.centroid, np.sqrt(geom.area / np.pi)
        peak = np.exp(-((xs - centre.x) ** 2 + (ys - centre.y) ** 2) / (2 * (SIGNAL_WIDTH * radius) ** 2))
        signal = np.maximum(signal, peak)
    signal += np.random.default_rng(SIGNAL_SEED).normal(0, SIGNAL_NOISE, shape)
    path = cfg.root / SIGNAL_PATH
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(signal.astype(profile["dtype"]), 1)
    return path


def invented_names(cfg: Config) -> None:
    """The invented label layers: towns "Town A" ... on spread buildings, and the waterways as "River 1" ..."""
    buildings = gpd.read_file(cfg.path("buildings")).geometry.centroid
    minx, miny, maxx, maxy = buildings.total_bounds
    picks = []
    for fx, fy in TOWN_SPOTS:
        spot = shapely.Point(minx + fx * (maxx - minx), miny + fy * (maxy - miny))
        picks.append(buildings.iloc[int(buildings.distance(spot).to_numpy().argmin())])
    names = [f"Town {chr(ord('A') + i)}" for i in range(len(TOWN_SPOTS))]
    population = [9000 - 1500 * i for i in range(len(TOWN_SPOTS))]
    towns = gpd.GeoDataFrame({"name": names, "population": population}, geometry=picks, crs=buildings.crs)
    towns.to_file(cfg.root / TOWNS_PATH, driver="GPKG")
    rivers = gpd.read_file(cfg.path("waterways"))
    rank = (-rivers.geometry.length).argsort(kind="stable").argsort()
    rivers["name"] = [f"River {r + 1}" for r in rank]
    rivers.to_file(cfg.root / RIVERS_PATH, driver="GPKG")


def with_rule(cfg: Config, rule: str) -> Config:
    """The same workspace under another field rule."""
    data = dict(cfg.raw) | {"field": {**(cfg.raw.get("field") or {}), "rule": rule}}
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
    figure = FO.mockup_figure(cfg, MODEL, band, PLACE)
    written = [FR.save_png(figure, out / f"{name}.png")]
    if pdf:
        written.append(FR.save_pdf(figure, out / f"{name}.pdf"))
    return written


def qgis_files(cfg: Config, band: Path, out: Path) -> list[Path]:
    """The dense scene's variant-A field map, renamed for the QGIS check, with the boundary beside it."""
    target = out / "qgis"
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for path in FO.run_field_map(cfg, MODEL, band, PLACE):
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
        weak = scene(Path(tmp) / "weak", SCENES["weak"], "area_share", WEAK_SHARE, WEAK_DROP)
        band = band_file(Path(tmp))
        print(f"synthetic gap: {synthetic_gap(dense)} cell(s) of the dense scene blanked")
        written = render(dense, band, args.out_dir, "variant_A", pdf=True)
        written += render(with_rule(dense, "hazard_share"), band, args.out_dir, "variant_B", pdf=True)
        written += render(sparse, band, args.out_dir, "variant_B_sparse", pdf=False)
        written += render(weak, band, args.out_dir, "variant_A_weak", pdf=True)
        written += qgis_files(dense, band, args.out_dir)
        scenes = (("dense A", dense), ("dense B", with_rule(dense, "hazard_share")), ("sparse B", sparse))
        for name, cfg in (*scenes, ("weak A", weak)):
            print(f"{name}:")
            for line in FO.summary_lines(cfg, MODEL, band, PLACE):
                print(f"  {line}")
    print(f"wrote {len(written)} file(s) into {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

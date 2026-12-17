# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A run's stored out-of-fold surface inside a study region, no refit (owner, 2026-12-07).

The cells of the run's grid whose centre lies inside ``--boundary`` are the region. Per stored surface
(``oof_surface.parquet``: ``--surface`` files, or every repeat folder of ``--set`` that holds one) and per model,
over the region's scored cells only, as the run's own figures score the whole run (``oof_metrics._row``, ``_covered``):

- the capture of the positive hazard ground (the union of the positive records, ``tuning_prepare._scored_union``)
  inside the region's scored cells at the four budgets and their mean;
- the share of the sites (the positive records with ground in a scored cell of the region) with at least one flagged
  cell, and the share a random ranking is expected to find (``heldout_refit.site_chance``).

Over several surfaces: their mean and sd (sample sd). **The budgets are shares of the region's scored cells**, so the
figures are not comparable with the figures of the whole run, whose budgets are shares of another area.

A seeded repeat keeps no cell scores (``repeats.write_repeat`` removes its parts; ``oof_surface.parquet`` is written
by legacy repeats only, ``repeat_runner``); a set none of whose repeats holds a surface is refused with the count.
The grid is the run's cell-feature cache (``repeats._cached_grid``); a surface of another length is refused. Counts,
shares and figures only: no path, coordinate, place or record value is printed. Exit 0 reported, 1 refused.

    python scripts/region_capture.py --config RUN.yaml --boundary REGION.gpkg (--surface FILE ... | --set SET)
                                     [--models random_forest,lightgbm]
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from landrelease import areal, io, oof_metrics, records, repeats
from landrelease import cell_sample as CS
from landrelease import heldout_refit as HR
from landrelease import tuning_prepare as TP
from landrelease.config import Config, load_config
from landrelease.safe_text import configure_logging, warnings_once

MODELS = ("random_forest", "lightgbm")
BUDGETS = oof_metrics.BUDGETS


class Refused(Exception):
    """A reason to stop; the message names counts and options, never a path or value."""


@dataclasses.dataclass(frozen=True)
class Figures:
    """One surface and model in the region: per budget the capture, the sites found and found at random."""

    capture: list[float | None]
    found: list[float | None]
    chance: list[float | None]


@dataclasses.dataclass(frozen=True)
class Region:
    """The region's cells (grid positions, ascending), each one's positive ground, its sites' (cell, site) pairs."""

    cells: np.ndarray
    ground: np.ndarray
    touch_cell: np.ndarray
    touch_site: np.ndarray


def _f(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def _row(values: Sequence[float | None]) -> str:
    return ", ".join(_f(v) for v in values)


# --------------------------------------------------------------------------- the region


def load_grid(cfg: Config) -> gpd.GeoDataFrame:
    """The run's grid, from its cell-feature cache, in the run's CRS."""
    return repeats._cached_grid(cfg)


def read_boundary(path: Path, crs: object) -> object:
    """The boundary's union in the run's CRS."""
    frame = io.read_vec(path, crs=str(crs))
    return frame.geometry.union_all()


def region_cells(grid: gpd.GeoDataFrame, area: object) -> np.ndarray:
    """The grid positions whose cell centre lies inside ``area``, ascending."""
    return np.flatnonzero(grid.geometry.within(area).to_numpy())


def scored_records(cfg: Config, crs: object) -> gpd.GeoDataFrame:
    """The positive records as the run scores them: ids before repair, repaired, the scored union's records."""
    raw = io.read_vec(cfg.path("hazards"), crs=str(crs), assume_crs=cfg.declared_crs("hazards"))
    hazards, _ = areal.prepare_hazards(raw.assign(_record_id=records.record_ids(raw)))
    return TP._scored_union(hazards)[0].reset_index(drop=True)


def region(cfg: Config, grid: gpd.GeoDataFrame, inside: np.ndarray) -> Region:
    """The region's positive ground per cell (the union of the records) and its sites' cells, region-local."""
    squares = areal.cell_squares(grid.iloc[inside], cfg.predict.grid_resolution_m)
    cells = HR.record_cells(squares, scored_records(cfg, grid.crs))
    union = HR.ground_by_category(cells, np.zeros(int(cells.row.max()) + 1 if len(cells.row) else 0, np.int64))
    ground = np.zeros(len(inside))
    ground[union["cell"].to_numpy(dtype=np.int64)] = union["area_m2"].to_numpy(dtype="float64")
    return Region(inside, ground, cells.cell, cells.row)


# --------------------------------------------------------------------------- the surfaces


def _is_repeat(name: str) -> bool:
    """A repeat's folder name (``repeats.repeat_dir_name``): ``legacy`` or ``seed_<n>``."""
    return name == repeats.repeat_dir_name(None) or (name.startswith("seed_") and name[5:].lstrip("-").isdigit())


def surface_files(args: argparse.Namespace) -> tuple[list[tuple[str, Path]], str | None]:
    """``(label, file)`` per surface, and the set's count line; refused when a set has no surface at all."""
    if args.surface:
        return [(f"surface {i}", Path(p)) for i, p in enumerate(args.surface, start=1)], None
    folders = sorted(p for p in Path(args.set).iterdir() if p.is_dir() and _is_repeat(p.name))
    found = [(p.name, p / repeats.SURFACE) for p in folders if (p / repeats.SURFACE).is_file()]
    line = f"surfaces: {len(found)} of {len(folders)} repeats hold one"
    if not found:
        raise Refused(
            f"0 of {len(folders)} repeats hold a cell surface: a seeded repeat keeps no cell scores "
            "(oof_surface.parquet is written by legacy repeats only)"
        )
    return found, line


def read_scores(path: Path, n_cells: int, models: Sequence[str]) -> dict[str, np.ndarray]:
    """Per model in the file, each grid cell's score (NaN unscored); a surface of another grid is refused."""
    frame = pd.read_parquet(path, columns=["cell_id", "model", "score"])
    out = {}
    for model in models:
        rows = frame[frame["model"].astype(str) == model]
        if rows.empty:
            continue
        cell = rows["cell_id"].to_numpy(dtype=np.int64)
        if len(rows) != n_cells or cell.min() < 0 or cell.max() >= n_cells:
            raise Refused(f"a surface holds {len(rows)} cells of {model}, the run's grid {n_cells}: another grid")
        score = np.full(n_cells, np.nan)
        score[cell] = rows["score"].to_numpy(dtype="float64")
        out[model] = score
    return out


# --------------------------------------------------------------------------- the figures


def figures(sample: CS.CellSample, score: np.ndarray, touch_cell: np.ndarray, touch_site: np.ndarray) -> Figures:
    """Capture, sites found and found at random per budget, over ``sample`` (its budgets: shares of its area)."""
    found = []
    for budget in BUDGETS:
        n, hit = HR.site_hits(sample, CS.flagged(score, sample, budget), touch_cell, touch_site)
        found.append(hit / n if n else None)
    return Figures(CS.capture(score, sample), found, HR.found_at_random(sample, touch_cell, touch_site))


def scored_sample(area: Region, score: np.ndarray) -> tuple[CS.CellSample, np.ndarray]:
    """The region's scored cells as one area of weight-1 cells, region-local; and their scores."""
    local = np.flatnonzero(np.isfinite(score[area.cells]))
    n = len(local)
    sample = CS.CellSample(local, np.zeros(n, np.int64), np.ones(n), area.ground[local], float(n))
    return sample, score[area.cells][local]


def mean_sd(rows: Sequence[Sequence[float | None]]) -> tuple[list[float | None], list[float | None]]:
    """Per column, the mean and the sample sd of the values given (``None`` left out; sd needs two)."""
    means, sds = [], []
    for column in zip(*rows, strict=True):
        kept = [v for v in column if v is not None]
        means.append(statistics.mean(kept) if kept else None)
        sds.append(statistics.stdev(kept) if len(kept) > 1 else None)
    return means, sds


def figure_lines(head: str, fig: Figures) -> list[str]:
    return [
        f"{head} | capture {_row(fig.capture)}, mean {_f(CS.objective(fig.capture))}",
        f"{head} | sites found, share per budget: {_row(fig.found)}",
        f"{head} | sites found at random (expected share per budget): {_row(fig.chance)}",
    ]


def summary_lines(model: str, figs: Sequence[Figures]) -> list[str]:
    head = f"over {len(figs)} surface(s) | {model}"
    means = [CS.objective(f.capture) for f in figs]
    lines = []
    for name, rows in (("capture", [f.capture for f in figs]), ("sites found", [f.found for f in figs])):
        mean, sd = mean_sd(rows)
        lines.append(f"{head} | {name} mean {_row(mean)}; sd {_row(sd)}")
    mean, sd = mean_sd([[m] for m in means])
    lines.append(f"{head} | mean capture over the budgets: mean {_f(mean[0])}, sd {_f(sd[0])}")
    lines.append(f"{head} | sites found at random, mean {_row(mean_sd([f.chance for f in figs])[0])}")
    return lines


# --------------------------------------------------------------------------- main


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--boundary", type=Path, required=True, help="the study region's polygon(s)")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--surface", action="append", help="an oof_surface.parquet; repeat for several")
    source.add_argument("--set", type=Path, help="a repeat set: every repeat folder holding oof_surface.parquet")
    p.add_argument("--models", default=",".join(MODELS))
    return p.parse_args(argv)


def head_lines(grid: gpd.GeoDataFrame, area: Region, step_m: float) -> list[str]:
    n_sites = len(np.unique(area.touch_site))
    km2 = len(area.cells) * step_m**2 / 1e6
    first = (
        f"region: cells {len(area.cells)} of {len(grid)} in the run's grid ({km2:.2f} km2);"
        f" sites with positive ground in it {n_sites}; positive ground {area.ground.sum() / 1e6:.2f} km2"
    )
    second = (
        f"budgets {_row(BUDGETS)} of the region's scored cells: not comparable with the figures of the whole run,"
        " whose budgets are shares of another area"
    )
    return [first, second]


def report(args: argparse.Namespace) -> list[str]:
    cfg = load_config(args.config)
    files, count = surface_files(args)
    grid = load_grid(cfg)
    inside = region_cells(grid, read_boundary(args.boundary, grid.crs))
    if not len(inside):
        raise Refused("no cell of the run's grid lies inside the boundary")
    area = region(cfg, grid, inside)
    lines = head_lines(grid, area, cfg.predict.grid_resolution_m) + ([count] if count else [])
    models = [m for m in args.models.split(",") if m]
    by_model: dict[str, list[Figures]] = {m: [] for m in models}
    for label, path in files:
        for model, score in read_scores(path, len(grid), models).items():
            sample, local_score = scored_sample(area, score)
            lines.append(f"{label} | {model} | scored cells {len(sample.cell)} of {len(area.cells)}")
            fig = figures(sample, local_score, area.touch_cell, area.touch_site)
            by_model[model].append(fig)
            lines += figure_lines(f"{label} | {model}", fig)
    for model, figs in by_model.items():
        if figs:
            lines += summary_lines(model, figs)
    return lines


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    warnings_once()
    try:
        lines = report(args)
    except Refused as error:
        sys.stderr.write(f"{error}\n")
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

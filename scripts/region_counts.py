# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""How samples, positives and hazard ground spread over candidate held-out regions, for a leave-region-out split.

Counts and shares only: nothing printed names a path, a place, a coordinate or a value of a sample.

    python scripts/region_counts.py --config RUN.yaml [--set REPEAT_SET] [--grid-km 100] [--clusters 12]
                                    [--units UNITS.gpkg] [--folds 5] [--seed 42]
                                    [--min-positives 30] [--max-ground-share 0.4]

Region units, each read on its own:

- **grid**: squares of ``--grid-km`` kilometres, anchored at the samples' lower-left corner;
- **k-means**: ``--clusters`` clusters (seeded) of the centres of the cross-validation groups;
- **units**: the polygons of ``--units``, a file the owner supplies; a sample outside every polygon goes to the
  nearest one.

Each cross-validation group goes whole to the region holding most of its rows (a tie: the lower region), so no
region cuts a group; the groups whose rows lay in more than one region are counted. The outer folds are the regions
in a seeded order, each to the fold with the fewest rows so far (``folds.seeded_group_folds``). With ``--set``, a
group's positive hazard ground is read from the set's ``shared/ground_by_group.parquet``; the ground no sampled
record covers belongs to no group and is left out of the shares.

Per unit the two criteria of the outer split are read as yes or no: no fold with fewer than ``--min-positives``
positive samples, and none above ``--max-ground-share`` of the hazard ground. A reading, not a check: the exit is 0
whatever they say, and 2 on a usage error.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from landrelease import folds, oof_metrics, repeats
from landrelease.config import load_config
from landrelease.pipeline import Pipeline
from landrelease.safe_text import configure_logging
from landrelease.sampling import LABEL_COL

#: One region id per (column, row) of grid squares.
GRID_STRIDE = 1_000_000


@dataclasses.dataclass(frozen=True)
class Reading:
    """One region unit: per region its rows, positives and ground; per outer fold the same (``None``: too few)."""

    label: str
    n_regions: int
    n_split: int
    n_groups: int
    rows: pd.Series
    positives: pd.Series
    ground: pd.Series | None
    folds: pd.DataFrame | None


def sample_frame(pipe: Pipeline) -> pd.DataFrame:
    """The training rows' position, label and cross-validation group, as the repeats see them."""
    rows = repeats.training_rows(pipe)
    return rows.clean[["x", "y", LABEL_COL]].assign(group=rows.groups).reset_index(drop=True)


def group_ground(set_dir: Path) -> pd.Series:
    """Positive hazard ground per sampled group, m², from a repeat set; the unsampled ground left out."""
    table = pd.read_parquet(set_dir / repeats.SHARED / repeats.GROUND)
    table = table[table["group"] != oof_metrics.UNSAMPLED_GROUP]
    return table.set_index("group")["area_m2"].astype("float64")


def group_regions(groups: np.ndarray, region: np.ndarray) -> tuple[pd.Series, int]:
    """Each group's region (most rows; a tie: the lower region) and the number of groups split across regions."""
    pairs = pd.DataFrame({"group": np.asarray(groups), "region": np.asarray(region)})
    split = int((pairs.groupby("group")["region"].nunique() > 1).sum())
    counts = pairs.groupby(["group", "region"]).size().reset_index(name="n")
    counts = counts.sort_values(["group", "n", "region"], ascending=[True, False, True])
    return counts.drop_duplicates("group").set_index("group")["region"], split


def grid_regions(x: np.ndarray, y: np.ndarray, km: float) -> np.ndarray:
    """The grid square of each row, squares of ``km`` kilometres from the lower-left corner."""
    step = float(km) * 1000.0
    column = np.floor((x - np.min(x)) / step).astype(np.int64)
    row = np.floor((y - np.min(y)) / step).astype(np.int64)
    return column * GRID_STRIDE + row


def cluster_regions(frame: pd.DataFrame, n: int, seed: int) -> np.ndarray:
    """Each row's k-means cluster of the group centres (``n`` clusters, seeded)."""
    from sklearn.cluster import KMeans

    centres = frame.groupby("group")[["x", "y"]].mean()
    labels = KMeans(n_clusters=n, random_state=seed, n_init=10).fit(centres.to_numpy()).labels_
    return frame["group"].map(pd.Series(labels, index=centres.index)).to_numpy(dtype=np.int64)


def unit_regions(x: np.ndarray, y: np.ndarray, crs: object, path: Path) -> np.ndarray:
    """Each row's polygon of ``path`` (its position in the file), the nearest one for a row outside every polygon."""
    units = gpd.read_file(path).to_crs(crs).reset_index(drop=True)[["geometry"]]
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=crs)
    joined = gpd.sjoin_nearest(points, units, how="left")
    return joined.groupby(level=0)["index_right"].min().sort_index().to_numpy(dtype=np.int64)


def read(label: str, frame: pd.DataFrame, region: np.ndarray, ground: pd.Series | None, k: int, seed: int) -> Reading:
    """One unit's reading: regions from whole groups, then ``k`` outer folds of whole regions."""
    of_group, split = group_regions(frame["group"].to_numpy(), region)
    per_row = frame["group"].map(of_group).to_numpy()
    positive = frame[LABEL_COL].to_numpy() == 1
    by_region = pd.DataFrame({"region": per_row, "positive": positive}).groupby("region")["positive"]
    ground_of_group = None if ground is None else ground.reindex(of_group.index).fillna(0.0)
    region_ground = None if ground_of_group is None else ground_of_group.groupby(of_group).sum()
    fold_table = None
    if of_group.nunique() >= k:
        fold = folds.seeded_group_folds(per_row, k, seed)
        fold_table = _fold_table(frame, fold, positive, ground_of_group)
    return Reading(
        label,
        int(of_group.nunique()),
        split,
        len(of_group),
        by_region.size(),
        by_region.sum(),
        region_ground,
        fold_table,
    )


def _fold_table(frame: pd.DataFrame, fold: np.ndarray, positive: np.ndarray, ground: pd.Series | None) -> pd.DataFrame:
    table = pd.DataFrame({"fold": fold, "positive": positive}).groupby("fold")["positive"].agg(["size", "sum"])
    table = table.rename(columns={"size": "rows", "sum": "positives"})
    table["ground_share"] = np.nan
    if ground is not None and ground.sum() > 0:
        fold_of_group = pd.Series(fold, index=frame["group"].to_numpy()).groupby(level=0).first()
        table["ground_share"] = ground.groupby(fold_of_group.reindex(ground.index)).sum() / ground.sum()
    return table


def _spread(values: pd.Series, digits: int = 0) -> str:
    v = values.to_numpy(dtype="float64")
    return f"min {v.min():.{digits}f}, median {np.median(v):.{digits}f}, max {v.max():.{digits}f}"


def lines(reading: Reading, min_positives: int, max_ground_share: float) -> list[str]:
    """What the command prints for one unit: counts and shares, and the two criteria as yes or no."""
    pos = reading.positives
    out = [
        (
            f"{reading.label}: {reading.n_regions} region(s) with samples; groups split across regions "
            f"{reading.n_split} of {reading.n_groups}"
        ),
        f"  rows per region {_spread(reading.rows)}; positives per region {_spread(pos)}",
        (
            f"  regions with fewer than 10 positives {int((pos < 10).sum())}, fewer than 30 {int((pos < 30).sum())}, "
            f"none {int((pos == 0).sum())}; largest region's share of positives {pos.max() / max(pos.sum(), 1):.3f}"
        ),
    ]
    if reading.ground is not None and reading.ground.sum() > 0:
        g = reading.ground
        out.append(f"  hazard ground: regions with none {int((g == 0).sum())}, largest share {g.max() / g.sum():.3f}")
    if reading.folds is None:
        return [*out, f"  outer folds: not possible, {reading.n_regions} region(s)"]
    table, n = reading.folds, len(reading.folds)
    out.append(
        f"  {n} outer folds: rows per fold {_spread(table['rows'])}; positives per fold {_spread(table['positives'])}"
    )
    few = "yes" if int(table["positives"].min()) >= min_positives else "no"
    out.append(f"  no fold with fewer than {min_positives} positives: {few}")
    if table["ground_share"].isna().all():
        return [*out, f"  no fold above {max_ground_share:.2f} of the hazard ground: unknown (no --set)"]
    out.append(f"  hazard ground share per fold {_spread(table['ground_share'], 3)}")
    big = "yes" if float(table["ground_share"].max()) <= max_ground_share else "no"
    return [*out, f"  no fold above {max_ground_share:.2f} of the hazard ground: {big}"]


def _sizes(text: str, kind: type) -> list:
    values = [kind(part) for part in text.split(",") if part.strip()]
    if any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError(f"sizes must be positive: {text}")
    return values


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Candidate held-out regions: counts and shares only.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--set", type=Path, help="a repeat set of the same config, for the hazard ground per group")
    p.add_argument("--grid-km", type=lambda t: _sizes(t, float), default=[100.0], help="comma-separated sizes")
    p.add_argument("--clusters", type=lambda t: _sizes(t, int), default=[12], help="comma-separated k")
    p.add_argument("--units", type=Path, help="a polygon file of region units")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-positives", type=int, default=30)
    p.add_argument("--max-ground-share", type=float, default=0.4)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    pipe = Pipeline(load_config(args.config))
    frame = sample_frame(pipe)
    ground = None if args.set is None else group_ground(args.set)
    x, y = frame["x"].to_numpy(), frame["y"].to_numpy()
    units = [(f"grid {km:g} km", grid_regions(x, y, km)) for km in args.grid_km]
    units += [(f"k-means of group centres, k={n}", cluster_regions(frame, n, args.seed)) for n in args.clusters]
    if args.units is not None:
        units.append(("units of the file", unit_regions(x, y, pipe.crs, args.units)))
    print(f"rows {len(frame)}, positives {int((frame[LABEL_COL] == 1).sum())}, groups {frame['group'].nunique()}")
    for label, region in units:
        reading = read(label, frame, region, ground, args.folds, args.seed)
        print("\n".join(lines(reading, args.min_positives, args.max_ground_share)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

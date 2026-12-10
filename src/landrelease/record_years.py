# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A year for each hazard record of a run (owner, 2026-12-09), for the test by time (:mod:`landrelease.time_split`).

``record_year`` is the ``site_year`` of the dated clearance site that holds :data:`MIN_SHARE` (90 %) or more of the
record's area, measured against each site on its own; when several sites qualify, the earliest year. ``site_year`` is
the year clearance **started** (the source's convention: year = start, end year = end), not the year the ground was
found. ``record_devices`` is that site's ``devices_found`` (devices found or suspected; zero may mean nothing was
recorded). A tie in year goes to the site holding the larger share of the record, then to the site's position in its
layer. A qualifying site without a year gives none; no qualifying site, or only undated ones, leaves the year empty.

The answer is a side table keyed by the record id (``records.record_ids``), never a column of the run's hazard layer,
so nothing a run reads changes: ``record_id``, ``record_year``, ``record_devices`` (both nullable integers) and
``record_site_share``, the largest share of the record any one site holds (for the counts; 0 with no site touching).
Areas are measured in the run's metric CRS.
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from landrelease import io, records
from landrelease.config import Config
from landrelease.sampling import _read_hazards

log = logging.getLogger(__name__)

#: The share of a record's area one dated site must hold (owner, 2026-12-09); a setting of the command.
MIN_SHARE = 0.9
SITE_YEAR, SITE_DEVICES = "site_year", "devices_found"
COLUMNS = ("record_id", "record_year", "record_devices", "record_site_share")
#: Slack on the share, so that a site holding exactly the threshold is not lost to a rounding error.
EPSILON = 1e-9
BIN_YEARS = 5


def record_years(hazards: gpd.GeoDataFrame, sites: gpd.GeoDataFrame, min_share: float = MIN_SHARE) -> pd.DataFrame:
    """One row per record of ``hazards``: its year and devices from ``sites`` (both in one metric CRS)."""
    if not 0 < min_share <= 1:
        raise ValueError(f"the share a site must hold is in (0, 1], got {min_share}")
    missing = [c for c in (SITE_YEAR, SITE_DEVICES) if c not in sites.columns]
    if missing:
        raise ValueError(f"the dated sites lack the column(s) {missing}")
    ids = records.record_ids(hazards)
    if len(set(ids)) != len(ids):
        raise ValueError("a record id appears more than once in the hazard layer; the side table keys each id once")
    geoms = np.asarray(hazards.geometry.to_numpy(), dtype=object)
    pairs = _pairs(geoms, sites)
    out = pd.DataFrame({"record_id": ids})
    out["record_site_share"] = pairs.groupby("record")["share"].max().reindex(range(len(ids))).fillna(0.0).to_numpy()
    chosen = _chosen(pairs[(pairs["share"] >= min_share - EPSILON) & pairs["year"].notna()])
    out["record_year"] = pd.array(chosen["year"].reindex(range(len(ids))).to_numpy(), dtype="Int64")
    out["record_devices"] = pd.array(chosen["devices"].reindex(range(len(ids))).to_numpy(), dtype="Int64")
    return out[list(COLUMNS)]


def _pairs(geoms: np.ndarray, sites: gpd.GeoDataFrame) -> pd.DataFrame:
    """Every (record, site) that overlap: the share of the record's area the site holds, its year and devices."""
    site_geoms = shapely.make_valid(np.asarray(sites.geometry.to_numpy(), dtype=object))
    usable = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
    record_idx, site_idx = shapely.STRtree(site_geoms).query(np.where(usable, geoms, None), predicate="intersects")
    area = shapely.area(geoms[record_idx])
    inside = shapely.area(shapely.intersection(geoms[record_idx], site_geoms[site_idx]))
    share = np.divide(inside, area, out=np.zeros(len(area)), where=area > 0)
    year = pd.to_numeric(sites[SITE_YEAR], errors="coerce").to_numpy(dtype="float64")
    devices = pd.to_numeric(sites[SITE_DEVICES], errors="coerce").to_numpy(dtype="float64")
    return pd.DataFrame(
        {"record": record_idx, "site": site_idx, "share": share, "year": year[site_idx], "devices": devices[site_idx]}
    )


def _chosen(qualifying: pd.DataFrame) -> pd.DataFrame:
    """Per record, the qualifying dated site with the earliest year; ties by the larger share, then the site."""
    ordered = qualifying.sort_values(["record", "year", "share", "site"], ascending=[True, True, False, True])
    return ordered.drop_duplicates("record").set_index("record")


def count_lines(table: pd.DataFrame, min_share: float = MIN_SHARE) -> list[str]:
    """The counts the command prints: with and without a year, per 5-year bin, devices among the dated. No id."""
    years = table["record_year"]
    dated = years.notna()
    lines = [f"records {len(table)}: with a year {int(dated.sum())}, without a year {int((~dated).sum())}"]
    start = (years[dated].astype(int) // BIN_YEARS) * BIN_YEARS
    bins = ", ".join(f"{b}-{b + BIN_YEARS - 1} {n}" for b, n in start.value_counts().sort_index().items())
    lines.append(f"per {BIN_YEARS}-year bin: {bins or 'none'}")
    devices = table.loc[dated, "record_devices"]
    zero, some, unknown = int((devices == 0).sum()), int((devices > 0).sum()), int(devices.isna().sum())
    lines.append(f"records with a year and zero devices {zero}, one or more {some}, devices not given {unknown}")
    shares, cut = table["record_site_share"], min_share - EPSILON
    lines.append(
        f"records whose largest single-site share is {min_share:g} or more {int((shares >= cut).sum())}, "
        f"some but less {int(((shares > 0) & (shares < cut)).sum())}, no site {int((shares == 0).sum())}"
    )
    return lines


def build(cfg: Config, sites_path: Path, out: Path, min_share: float = MIN_SHARE) -> list[str]:
    """Write the run's side table to ``out`` (never over a file) and return the count lines."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out.name} exists already; the side table is never overwritten")
    if out.suffix != ".parquet":
        raise ValueError("the side table is written as .parquet")
    hazards = _read_hazards(cfg)
    sites = io.read_vec(sites_path, crs=str(hazards.crs))
    table = record_years(hazards, sites, min_share)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    log.info("record years: %d record(s), %d site(s), share %g", len(table), len(sites), min_share)
    return [f"dated sites {len(sites)}; share a site must hold {min_share:g}", *count_lines(table, min_share)]


def read(path: Path) -> pd.DataFrame:
    """A side table written by :func:`build`; refused when a column is missing."""
    table = pd.read_parquet(path)
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"the record-year table lacks the column(s) {missing}")
    return table.astype({"record_id": str})

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``record-years``, ``time-split`` (owner, 2026-12-09) and ``time-split-pair`` (owner, 2026-12-10): their parsers
and runners, kept out of :mod:`cli`.

Argparse only at import; the pipeline is imported when a command runs. Both print counts and figures only.

    landrelease record-years --config RUN.yaml --sites SITES.gpkg --out RECORD_YEARS.parquet [--min-share 0.9]
    landrelease time-split   --config RUN.yaml --record-years RECORD_YEARS.parquet --cut-year 2014
                             --seeds 42,1,...,9 --set-name NAME [--bootstrap-seed 42] [--draws 1000]
                             [--negatives as-configured|random|far-rings] [--zone-edges 1000,5000]
    landrelease time-split-pair --config RUN.yaml --set A --pair B
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("landrelease")


def add_parsers(sub: argparse._SubParsersAction, add_common: Callable[[argparse.ArgumentParser], None]) -> None:
    p_years = sub.add_parser("record-years", help="a year for each hazard record, from dated sites (a side table)")
    add_common(p_years)
    p_years.add_argument("--sites", required=True, type=Path, help="the dated sites: site_year, devices_found")
    p_years.add_argument("--out", required=True, type=Path, help="the side table to write (.parquet; never over one)")
    p_years.add_argument("--min-share", type=float, default=0.9, help="the share of a record a site must hold")

    p_time = sub.add_parser("time-split", help="the test by time: train up to a cut year, test on later records")
    add_common(p_time)
    p_time.add_argument("--record-years", required=True, type=Path, help="the run's record-years table")
    p_time.add_argument("--cut-year", required=True, type=int, help="the last year of the training records")
    p_time.add_argument("--seeds", required=True, type=_seeds, help="comma-separated model seeds, e.g. 42,1,2")
    p_time.add_argument("--set-name", required=True, help="the output folder's name (never over one)")
    p_time.add_argument("--bootstrap-seed", type=int, default=42, help="the seed whose ranking is bootstrapped")
    p_time.add_argument("--draws", type=int, default=1000, help="the bootstrap's draws")
    p_time.add_argument(
        "--negatives",
        choices=("as-configured", "random", "far-rings"),
        default="as-configured",
        help="the negative sampling for this command only: as configured, all random, or hard ones on the far ring",
    )
    p_time.add_argument(
        "--zone-edges",
        type=_edges,
        default=(1000.0, 5000.0),
        help="the zones' edges (m), comma-separated: a cell's distance to the nearest training record",
    )

    p_pair = sub.add_parser("time-split-pair", help="two time-split sets paired seed by seed: --pair minus --set")
    add_common(p_pair)
    p_pair.add_argument("--set", required=True, type=Path, help="set A, the reference: its time_split folder")
    p_pair.add_argument("--pair", required=True, type=Path, help="set B: its time_split folder; B - A is printed")


def commands(cfg, args: argparse.Namespace) -> dict[str, Callable[[], int]]:
    """The three commands as ``cli.main`` dispatches its stand-alone ones."""
    return {
        "record-years": lambda: run_record_years(cfg, args),
        "time-split": lambda: run_time_split(args),
        "time-split-pair": lambda: run_time_pair(args),
    }


def _seeds(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"seeds must be whole numbers separated by commas, got {text!r}") from None


def _edges(text: str) -> tuple[float, ...]:
    try:
        return tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"zone edges must be numbers separated by commas, got {text!r}") from None


def run_record_years(cfg, args: argparse.Namespace) -> int:
    """Write the side table; exit 1 when it exists or an input cannot be read."""
    from landrelease import record_years

    try:
        lines = record_years.build(cfg, args.sites, args.out, args.min_share)
    except (FileExistsError, FileNotFoundError, KeyError, ValueError) as exc:
        log.error("record-years refused: %s", exc)
        return 1
    for line in lines:
        print(line)
    return 0


def run_time_split(args: argparse.Namespace) -> int:
    """The test by time; exit 1 when it is refused or the guard fails."""
    from landrelease import time_split

    request = time_split.Request(
        Path(args.config),
        args.record_years,
        args.cut_year,
        args.seeds,
        args.set_name,
        args.bootstrap_seed,
        args.draws,
        args.negatives,
        args.zone_edges,
    )
    try:
        lines = time_split.run(request)
    except (FileExistsError, FileNotFoundError, KeyError, ValueError) as exc:  # LeakError is a ValueError
        log.error("time-split refused: %s", exc)
        return 1
    for line in lines:
        print(line)
    return 0


def run_time_pair(args: argparse.Namespace) -> int:
    """Two time-split sets paired seed by seed; exit 1 when they cannot be paired or a set cannot be read."""
    from landrelease import time_pair

    try:
        lines = time_pair.summary(args.set, args.pair)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        log.error("time-split-pair refused: %s", exc)
        return 1
    for line in lines:
        print(line)
    return 0

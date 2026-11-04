#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Export a run's training samples as a point GeoPackage for QGIS: label and kind, no record IDs.

For the config it is given, the script reads ``samples.parquet`` (through ``sampling.load_samples``, in
the CRS recorded beside it) and writes one point per sample with three attributes:

* ``label``: 1 for a positive, 0 for a negative;
* ``kind``: ``positive``, ``hard negative`` or ``random negative``;
* ``ring_m``: for a hard negative, the distance in metres of the ring it was drawn on; NULL otherwise.

Nothing else is written: no sample id, no hazard-record reference, no block, group or fold. The file
goes through a ``.partial.gpkg`` file and a rename. The layer is restricted material like the hazard
layer: positives lie inside recorded hazards, and hard negatives at fixed distances from their edges.
An output path inside the workspace's ``data/`` directory is refused, because that directory holds
inputs and run artefacts only.

This script does not reproject, filter or thin the samples. Exit codes: 0 written; 1 refused.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd

from landrelease import io, sampling
from landrelease.config import Config, load_config
from landrelease.safe_text import configure_logging

log = logging.getLogger(__name__)

LAYER = "training_samples"
#: The sample kinds as written, keyed by the kind the samples carry.
KINDS = {sampling.POSITIVE: "positive", sampling.HARD: "hard negative", sampling.RANDOM: "random negative"}


class Refused(Exception):
    """The export cannot be written as asked; the message names why, and the offending values."""


def check_destination(cfg: Config, out: Path) -> None:
    """Refuse an output path inside the workspace's ``data/`` directory."""
    data = (cfg.root / "data").resolve()
    target = out.resolve()
    if target == data or data in target.parents:
        raise Refused(f"{out} lies inside {data}: write the export elsewhere, for example the workspace's qgis/")


def export_frame(samples: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The samples reduced to ``label``, ``kind`` and ``ring_m`` beside their points."""
    unknown = sorted(set(samples[sampling.KIND_COL]) - set(KINDS))
    if unknown:
        raise Refused(f"sample kind(s) {unknown} have no export name; known kinds: {sorted(KINDS)}")
    kind = samples[sampling.KIND_COL]
    ring = samples[sampling.BUFFER_COL].where(kind == sampling.HARD)
    return gpd.GeoDataFrame(
        {
            "label": samples[sampling.LABEL_COL].astype(int).to_numpy(),
            "kind": kind.map(KINDS).to_numpy(),
            "ring_m": ring.astype("float64").to_numpy(),
        },
        geometry=samples.geometry.to_numpy(),
        crs=samples.crs,
    )


def write(frame: gpd.GeoDataFrame, out: Path) -> None:
    """Write through a ``.partial.gpkg`` file, then rename over ``out``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem + ".partial.gpkg")
    partial.unlink(missing_ok=True)
    io.write_vec(frame, partial, layer=LAYER)
    partial.replace(out)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="export_training_samples.py", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="the run's config")
    parser.add_argument("--out", required=True, type=Path, help="the GeoPackage to write, outside data/")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging(logging.INFO, "%(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        cfg = load_config(args.config)
        check_destination(cfg, args.out)
        frame = export_frame(sampling.load_samples(cfg))
        write(frame, args.out)
    except (Refused, OSError, ValueError) as exc:
        log.error("export_training_samples refused: %s", exc)
        return 1
    counts = frame["kind"].value_counts().sort_index().to_dict()
    log.info("%d sample(s) %s -> %s", len(frame), counts, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

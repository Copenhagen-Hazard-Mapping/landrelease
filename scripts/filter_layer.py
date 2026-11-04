#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Keep the features of a vector layer whose value in one field is among a list of values.

Generic: any layer geopandas reads (a point file, typically), one field, one or more values. Values
are compared as text, so a numeric field matches its printed value; a null never matches. The output
holds the geometry, the filter field and the ``--keep`` fields only, so free text and identifiers of
the source are not copied. It is written as GeoJSON in the source's CRS, with a sidecar
``<stem>.provenance.json`` beside it: the source as given and its sha256, the field, the values, the
kept fields, the counts in and out, and the output's sha256. Both files are written to a ``.partial``
file first and renamed, so a refused or failed run leaves nothing behind. Two runs on the same source
write byte-identical layers.

Exit codes: 0 written; 1 the source cannot be read, lacks a named field or has no matching row;
2 a usage error (an output that is the source or not ``.geojson``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd

from landrelease.io import vector_source
from landrelease.safe_text import configure_logging

log = logging.getLogger(__name__)

SIDECAR_SUFFIX = ".provenance.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(layer: gpd.GeoDataFrame, field: str, values: Sequence[str], keep: Sequence[str]) -> gpd.GeoDataFrame:
    """The rows whose ``field``, read as text, is one of ``values``: geometry, ``field`` and ``keep`` only."""
    missing = [name for name in (field, *keep) if name not in layer.columns]
    if missing:
        raise ValueError(f"field(s) {missing} not in the layer")
    chosen = layer[layer[field].astype("string").isin(list(values)).to_numpy(dtype=bool)]
    if chosen.empty:
        raise ValueError(f"no row has {field!r} in {list(values)}")
    columns = list(dict.fromkeys([field, *keep]))
    return chosen[[*columns, layer.geometry.name]].reset_index(drop=True)


def sidecar_path(out: Path) -> Path:
    return out.with_name(out.stem + SIDECAR_SUFFIX)


def write_outputs(selected: gpd.GeoDataFrame, record: dict[str, object], out: Path) -> Path:
    """Write the layer, then the sidecar with the layer's sha256 added, each via a ``.partial`` file."""
    partial = out.with_name(out.name + ".partial")
    selected.to_file(partial, driver="GeoJSON", layer=out.stem)
    partial.replace(out)
    sidecar = sidecar_path(out)
    document = {**record, "output": out.name, "output_sha256": sha256(out)}
    partial = sidecar.with_name(sidecar.name + ".partial")
    partial.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    partial.replace(sidecar)
    return sidecar


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="filter_layer.py", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="the vector layer to filter")
    parser.add_argument("--field", required=True, help="the field the filter reads")
    parser.add_argument("--value", action="append", required=True, help="a value to keep; repeat for several")
    parser.add_argument("--keep", action="append", default=[], help="a further field to carry; repeat for several")
    parser.add_argument("--out", type=Path, required=True, help="GeoJSON file to write; the sidecar sits beside it")
    args = parser.parse_args(argv)
    if args.out.suffix.lower() != ".geojson":
        parser.error("--out must end in .geojson")
    if args.out.resolve() == args.source.resolve():
        parser.error("--out must not be the source")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    configure_logging(logging.INFO, "%(levelname)s %(message)s")
    try:
        layer = gpd.read_file(vector_source(args.source))
        selected = select(layer, args.field, args.value, args.keep)
    except (RuntimeError, ValueError, OSError) as exc:
        log.error("%s", exc)
        return 1
    record = {
        "script": "scripts/filter_layer.py",
        "created_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": str(args.source),
        "source_sha256": sha256(args.source),
        "field": args.field,
        "values": list(args.value),
        "kept_fields": list(args.keep),
        "records_in": len(layer),
        "records_out": len(selected),
    }
    sidecar = write_outputs(selected, record, args.out)
    log.info("kept %d of %d records; wrote %s and %s", len(selected), len(layer), args.out, sidecar)
    return 0


if __name__ == "__main__":
    sys.exit(main())

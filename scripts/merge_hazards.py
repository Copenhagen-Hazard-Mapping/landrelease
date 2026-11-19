#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Merge the hazard polygon layers named in a source table into one layer with a label state per record.

Each organisation exports its own schema: a survey status here, a hazard class there, device counts
or area fields elsewhere. This reads every layer of the source table (``--sources``, a YAML file the
owner keeps outside the repository; ``merge_hazards.sources.example.yaml`` shows its form), carries
the deciding fields verbatim, derives one
``label_state`` per record under the precedence rule, and writes a GeoPackage with a sidecar. A
cleared status is read per layer: only a layer that declares one, and records a count of 0 under
it, yields ``zero`` for a clearance without finds.

**It does not de-duplicate.** Organisations survey the same ground, so polygons overlap; every input
polygon is one output record, and the overlap is measured and reported rather than resolved. The
report carries counts and areas only. **Nothing is written without ``--out``.**

The sidecar's ``sha256`` is of the GeoPackage file alone, so it is only meaningful with no ``-wal``
beside it: a GeoPackage left in SQLite WAL mode (QGIS sets it on opening) takes writes into the
``-wal`` file, and the main file's digest then describes a layer it does not hold.

The precedence rule is stated where it is applied (the function that derives one record's
``label_state``); the column names are fixed by ``tests/test_merge_hazards.py``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import logging
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import yaml

from landrelease import digest, io
from landrelease.safe_text import configure_logging

log = logging.getLogger(__name__)

#: The output columns, in order. **The one place they are named**: a rename is one change here and
#: one in `requirements.md`, "Output columns". `geometry` is last, as the frame carries it.
OUTPUT_COLUMNS = (
    "source_org",
    "source_layer",
    "source_id",
    "geoKey",
    "source_status",
    "source_status_field",
    "source_type",
    "source_type_field",
    "source_class",
    "source_class_field",
    "source_count",
    "source_count_field",
    "source_areas",
    "label_state",
    "label_evidence",
    "dataProvenance",
    "geometry",
)

#: The value a class field carries when the land is a confirmed hazardous area.
CHA = "CHA"

#: The five area fields one operator's layer carries, read from the layer's header. `Area_Cancelled` decides a cancelled
#: record, `Area_Remained_CHA` is confirmed-hazard evidence; all five are carried verbatim.
AREA_FIELDS = (
    "Area_Cancelled",
    "Area_Cleared",
    "Area_Reduced",
    "Area_Remained_CHA",
    "Area_Remained_SHA",
)

#: The status value that cancels a record outright. A closed record counts as cancelled only when
#: `Area_Cancelled` is its one non-zero area, which `_is_cancelled` decides. A completed clearance is
#: spelled per layer, so its values are `LayerSpec.cleared_statuses`, not a constant here:
#: two other layers say `Cleared` too, but record no count, and a blank is not a zero.
CANCELLED_STATUS = "Cancelled"
CLOSED_STATUS = "Closed"

#: Equal-area CRS every reported area is measured in, so a km2 means the same across the country.
EQUAL_AREA_CRS = "EPSG:6933"

#: The CRS the layers are delivered in and the merged layer is written in.
OUTPUT_CRS = "EPSG:4326"

M2_PER_KM2 = 1_000_000.0

SIDECAR_SCHEMA = "landrelease/hazards-merged/1"
LAYER_NAME = "hazards_merged"


@dataclass(frozen=True)
class LayerSpec:
    """Which organisation a layer belongs to, and which of its fields the rule reads.

    ``None`` means the layer has no such field: the record then carries a null value *and* a null
    field name, rather than borrowing another layer's name for a column it cannot fill.
    """

    org: str
    status_field: str | None = None
    type_field: str | None = None
    class_field: str | None = None
    count_field: str | None = None
    area_fields: tuple[str, ...] = ()
    cleared_statuses: tuple[str, ...] = ()


class SourceTableError(ValueError):
    """A source table that cannot be read as one; the message names the layer and the key, never a value."""


#: The keys a layer may have in the source table (`--sources`, YAML): `org` is required, a field left out is one the
#: layer does not have, and the two lists default to empty.
FIELD_KEYS = ("status_field", "type_field", "class_field", "count_field")
LIST_KEYS = ("area_fields", "cleared_statuses")


def _layer_spec(name: str, entry: object) -> LayerSpec:
    """One layer's entry, checked: a mapping with a text `org`, text or null fields and lists of text."""
    if not isinstance(entry, Mapping) or not isinstance(entry.get("org"), str):
        raise SourceTableError(f"{name}: org is required, as text")
    unknown = sorted(set(entry) - {"org", *FIELD_KEYS, *LIST_KEYS})
    if unknown:
        raise SourceTableError(f"{name}: unknown key {', '.join(unknown)}")
    for key in FIELD_KEYS:
        if not isinstance(entry.get(key), str | None):
            raise SourceTableError(f"{name}: {key} must be a field name or null")
    for key in LIST_KEYS:
        values = entry.get(key, [])
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise SourceTableError(f"{name}: {key} must be a list of text")
    fields = {key: entry.get(key) for key in FIELD_KEYS}
    return LayerSpec(entry["org"], **fields, **{key: tuple(entry.get(key, [])) for key in LIST_KEYS})


def parse_sources(document: object) -> dict[str, LayerSpec]:
    """The source table, from its loaded YAML: ``{"layers": {file name: entry}}``, file names without a folder."""
    if not isinstance(document, Mapping) or set(document) != {"layers"} or not isinstance(document["layers"], Mapping):
        raise SourceTableError("the source table must be a mapping with one key, layers")
    if not document["layers"]:
        raise SourceTableError("the source table names no layer")
    for name in document["layers"]:
        if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
            raise SourceTableError("each layer must be a file name, without a folder")
    return {name: _layer_spec(name, entry) for name, entry in document["layers"].items()}


def load_sources(path: Path) -> dict[str, LayerSpec]:
    """The source table the owner keeps outside the repository; `merge_hazards.sources.example.yaml` shows its form."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SourceTableError(f"the source table is not valid YAML: {exc}") from exc
    return parse_sources(document)


#: Only one layer of the delivery carries it, and it repeats: kept as a column, counted, never used as an id.
GEO_KEY = "geoKey"


# --------------------------------------------------------------------------- the label rule


def _clean(value: object) -> object | None:
    """A value as delivered, with every shape of missing turned into ``None``."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _positive_number(value: object) -> float:
    """A numeric field as a float, with a missing or unreadable value counting as zero."""
    value = _clean(value)
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _is_cancelled(status: object, areas: Mapping[str, object] | None) -> bool:
    """A cancelled status, or a closed record whose only non-zero area field is ``Area_Cancelled``."""
    if status == CANCELLED_STATUS:
        return True
    if status != CLOSED_STATUS or not areas:
        return False
    cancelled = _positive_number(areas.get("Area_Cancelled"))
    others = [_positive_number(areas[field]) for field in areas if field != "Area_Cancelled"]
    return cancelled > 0 and not any(other > 0 for other in others)


def _is_zero_count(count: object) -> bool:
    """A stored count of exactly 0. A missing or unreadable count is not a zero."""
    count = _clean(count)
    if count is None:
        return False
    try:
        return float(count) == 0.0
    except (TypeError, ValueError):
        return False


def label_for(
    status: object,
    hazard_class: object,
    count: object,
    areas: Mapping[str, object] | None,
    *,
    cleared_statuses: Sequence[str] = (),
) -> tuple[str, str]:
    """``(label_state, label_evidence)`` for one record, by the precedence rule.

    In order, as `requirements.md` fixes it: a device count above zero is `positive`; else a
    cancelled record, or one with a status in ``cleared_statuses`` and a stored count of 0, is
    `zero` without confirmed-hazard evidence, and contradictory with it - both claims cannot hold,
    so `unknown`; else a CHA class or remaining CHA area is `positive` whatever the status; else
    `unknown`. A count of 0 is never evidence on its own: neither device-count layer can express a
    null, so a zero may mean "none found" or "never counted", and only the cleared status carries it.
    """
    if _positive_number(count) > 0:
        return "positive", "finds"

    cha_class = _clean(hazard_class) == CHA
    remaining_cha = _positive_number(areas.get("Area_Remained_CHA")) if areas else 0.0
    if _is_cancelled(_clean(status), areas):
        if cha_class or remaining_cha > 0:
            return "unknown", "contradictory"
        return "zero", "cancellation"
    if _clean(status) in cleared_statuses and _is_zero_count(count):
        if cha_class or remaining_cha > 0:
            return "unknown", "contradictory"
        return "zero", "cleared_no_finds"

    if cha_class:
        return "positive", "cha_class"
    if remaining_cha > 0:
        return "positive", "remaining_cha"
    return "unknown", "none"


# --------------------------------------------------------------------------- the merge


def _field(record: Mapping[str, object], field: str | None) -> object | None:
    """The record's value for a field the layer may not have."""
    return None if field is None else _clean(record.get(field))


def _rows_for_layer(name: str, spec: LayerSpec, frame: gpd.GeoDataFrame) -> Iterator[dict]:
    """One output record per input polygon, in the order the file delivers them."""
    for index, record in enumerate(frame.to_dict("records")):
        areas = {field: _clean(record.get(field)) for field in spec.area_fields} if spec.area_fields else None
        status = _field(record, spec.status_field)
        hazard_class = _field(record, spec.class_field)
        count = _field(record, spec.count_field)
        state, evidence = label_for(status, hazard_class, count, areas, cleared_statuses=spec.cleared_statuses)
        yield {
            "source_org": spec.org,
            "source_layer": name,
            "source_id": f"{name}:{index}",
            "geoKey": _clean(record.get(GEO_KEY)),
            "source_status": status,
            "source_status_field": spec.status_field,
            "source_type": _field(record, spec.type_field),
            "source_type_field": spec.type_field,
            "source_class": hazard_class,
            "source_class_field": spec.class_field,
            "source_count": count,
            "source_count_field": spec.count_field,
            "source_areas": areas,
            "label_state": state,
            "label_evidence": evidence,
            "dataProvenance": "real",
            "geometry": record["geometry"],
        }


def merge_layers(layers: Mapping[str, gpd.GeoDataFrame], sources: Mapping[str, LayerSpec]) -> gpd.GeoDataFrame:
    """Concatenate the layers into one frame carrying :data:`OUTPUT_COLUMNS`, dropping nothing.

    ``source_id`` is the file name plus the row index as delivered, so a re-delivery in another
    order reassigns it; the sidecar's per-layer sha256 says which delivery an id belongs to.
    """
    rows = [row for name, frame in layers.items() for row in _rows_for_layer(name, sources[name], frame)]
    if not rows:
        raise ValueError("no input records; refusing to write an empty layer")
    merged = gpd.GeoDataFrame(rows, geometry="geometry", crs=OUTPUT_CRS)
    return merged[list(OUTPUT_COLUMNS)]


def read_layers(
    directory: Path, sources: Mapping[str, LayerSpec]
) -> tuple[dict[str, gpd.GeoDataFrame], dict[str, dict[str, int]]]:
    """Read the source table's layers through ``landrelease.io``, which repairs invalid geometry.

    Returns the frames and, per layer, how many geometries were repaired and dropped, so the report
    states what the repair did rather than leaving it in the log.
    """
    frames: dict[str, gpd.GeoDataFrame] = {}
    repairs: dict[str, dict[str, int]] = {}
    for name in sources:
        path = directory / name
        if not path.exists():
            raise ValueError(f"missing input layer: {path}")
        delivered = io.read_vec(path, repair=False)
        invalid = int((~delivered.geometry.is_valid).sum())
        repaired = io.repair_geometries(delivered, label=name)
        frames[name] = repaired.to_crs(OUTPUT_CRS) if str(repaired.crs) != OUTPUT_CRS else repaired
        repairs[name] = {"repaired": invalid, "dropped": len(delivered) - len(repaired)}
        log.info("%s: %d feature(s), %d repaired", name, len(frames[name]), invalid)
    return frames, repairs


# --------------------------------------------------------------------------- the overlap report


def _counts(frame: gpd.GeoDataFrame, column: str) -> dict[str, dict[str, int]]:
    """``{layer: {value: count}}`` for one label column."""
    return {
        str(layer): {str(value): int(n) for value, n in part[column].value_counts().items()}
        for layer, part in frame.groupby("source_layer")
    }


def _self_overlap(frame: gpd.GeoDataFrame) -> dict[str, dict[str, float]]:
    """Per layer: the polygon count, the area sum, the area of the union, and the difference."""
    report: dict[str, dict[str, float]] = {}
    for layer, part in frame.groupby("source_layer"):
        log.debug("self-overlap: %s", layer)
        area_sum = float(part.geometry.area.sum()) / M2_PER_KM2
        union = float(part.geometry.union_all().area) / M2_PER_KM2
        report[str(layer)] = {
            "polygons": len(part),
            "area_sum_km2": area_sum,
            "union_km2": union,
            "overlap_km2": area_sum - union,
        }
    return report


def _pairwise(
    frame: gpd.GeoDataFrame, column: str, only_overlapping: bool = False
) -> dict[tuple[str, str], dict[str, float]]:
    """Per pair of the values in ``column``: the shared area, and the polygons reaching across.

    ``only_overlapping`` drops the empty pairs: forty-five pairs of ten layers are mostly empty, and
    a table of zeros would bury the few that count the same ground twice.
    """
    parts = {str(value): part for value, part in frame.groupby(column)}
    unions = {value: part.geometry.union_all() for value, part in parts.items()}
    report: dict[tuple[str, str], dict[str, float]] = {}
    for first, second in itertools.combinations(sorted(parts), 2):
        log.debug("pairwise %s: %s x %s", column, first, second)
        shared = float(unions[first].intersection(unions[second]).area) / M2_PER_KM2
        if only_overlapping and shared <= 0:
            continue
        reaching_first, reaching_second = _reaching(parts[first], parts[second])
        report[(first, second)] = {
            "intersection_km2": shared,
            "polygons_a": reaching_first,
            "polygons_b": reaching_second,
        }
    return report


def _reaching(one: gpd.GeoDataFrame, other: gpd.GeoDataFrame) -> tuple[int, int]:
    """How many polygons of each frame meet a polygon of the other with positive area.

    Candidate pairs come from the spatial index; only those are intersected. Testing each polygon
    against the other side's whole union would intersect a small ring against a country-sized
    multipolygon thousands of times over.
    """
    left, right = other.sindex.query(one.geometry, predicate="intersects")
    first: set[int] = set()
    second: set[int] = set()
    for one_position, other_position in zip(left, right, strict=True):
        shared = one.geometry.iloc[one_position].intersection(other.geometry.iloc[other_position])
        if shared.area > 0:
            first.add(int(one_position))
            second.add(int(other_position))
    return len(first), len(second)


def overlap_report(
    merged: gpd.GeoDataFrame, repairs: Mapping[str, Mapping[str, int]] | None = None
) -> dict[str, object]:
    """Counts and areas only: no coordinate, no record id, no place name.

    Areas are measured in :data:`EQUAL_AREA_CRS`. ``repeated_geokeys`` counts rows whose ``geoKey``
    repeats an earlier row's, which only one layer of the delivery can have.

    Two pair tables, because ground counted twice is the subject and which organisation exported a
    polygon has no bearing on it: one over organisations, one over layers. The layer table lists the
    overlapping pairs only, and is the one place a pair inside a single organisation appears.
    """
    metric = merged.to_crs(EQUAL_AREA_CRS)
    keys = merged.loc[merged[GEO_KEY].notna(), GEO_KEY]
    return {
        "features": {str(layer): int(n) for layer, n in merged["source_layer"].value_counts().items()},
        "repairs": {name: dict(counts) for name, counts in (repairs or {}).items()},
        "self_overlap": _self_overlap(metric),
        "pairwise": _pairwise(metric, "source_org"),
        "layer_pairs": _pairwise(metric, "source_layer", only_overlapping=True),
        "label_state": _counts(merged, "label_state"),
        "label_evidence": _counts(merged, "label_evidence"),
        "repeated_geokeys": int(keys.duplicated().sum()),
    }


def _report_lines(report: Mapping[str, object]) -> list[str]:
    """The report as an operator reads it: one block per section, counts and areas only."""
    lines = ["features and repairs, per layer:"]
    for layer, count in report["features"].items():
        repair = report["repairs"].get(layer, {})
        lines.append(
            f"  {layer:38s} {count:6d} feature(s), "
            f"{repair.get('repaired', 0):5d} repaired, {repair.get('dropped', 0):3d} dropped"
        )
    lines.append("label_state and label_evidence, per layer:")
    for layer in report["features"]:
        states = report["label_state"].get(layer, {})
        evidence = report["label_evidence"].get(layer, {})
        lines.append(f"  {layer:38s} {_as_text(states)} | {_as_text(evidence)}")
    totals = f"{_as_text(_totals(report['label_state']))} | {_as_text(_totals(report['label_evidence']))}"
    lines.append(f"  {'total':38s} {totals}")
    lines.append("self-overlap per layer (EPSG:6933), area sum - union:")
    for layer, figures in report["self_overlap"].items():
        lines.append(
            f"  {layer:38s} {figures['polygons']:6d} polygon(s), sum {figures['area_sum_km2']:12.3f} km2, "
            f"union {figures['union_km2']:12.3f} km2, overlap {figures['overlap_km2']:12.3f} km2"
        )
    lines += _pair_lines("organisations", report["pairwise"], 6)
    lines += _pair_lines("layers, non-zero pairs only", report["layer_pairs"], 38)
    lines.append(f"rows whose {GEO_KEY} repeats an earlier row's: {report['repeated_geokeys']}")
    return lines


def _pair_lines(title: str, table: Mapping[tuple[str, str], Mapping[str, float]], width: int) -> list[str]:
    """One pair table, as printed: the shared area, and how many polygons of each side reach across."""
    lines = [f"pairwise overlap between {title} (EPSG:6933):"]
    for (first, second), figures in table.items():
        lines.append(
            f"  {first:{width}s} x {second:{width}s} {figures['intersection_km2']:12.3f} km2 shared, "
            f"{figures['polygons_a']:5d} {first} and {figures['polygons_b']:5d} {second} polygon(s) reach across"
        )
    if not table:
        lines.append("  none")
    return lines


def _totals(per_layer: Mapping[str, Mapping[str, int]]) -> dict[str, int]:
    """One counter summed over the layers."""
    totals: dict[str, int] = {}
    for counts in per_layer.values():
        for value, count in counts.items():
            totals[value] = totals.get(value, 0) + count
    return totals


def _as_text(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{value} {count}" for value, count in sorted(counts.items()))


# --------------------------------------------------------------------------- writing


def _serialisable(merged: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """``source_areas`` as a JSON string, which is what a GeoPackage column can hold."""
    writable = merged.copy()
    writable["source_areas"] = [None if areas is None else json.dumps(areas) for areas in merged["source_areas"]]
    return writable


def write_outputs(
    merged: gpd.GeoDataFrame, report: Mapping[str, object], out: Path, inputs: Path, names: Sequence[str]
) -> Path:
    """Write the GeoPackage and its sidecar, and return the sidecar's path."""
    out.parent.mkdir(parents=True, exist_ok=True)
    _serialisable(merged).to_file(out, driver="GPKG", layer=LAYER_NAME)
    sidecar = out.with_suffix(".provenance.json")
    document = {
        "schema": SIDECAR_SCHEMA,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(),
        "written": str(out),
        "sha256": digest.sha256(out),
        "records": len(merged),
        "crs": OUTPUT_CRS,
        "sources": {name: {"path": str(inputs / name), "sha256": digest.sha256(inputs / name)} for name in names},
        "label_state": _totals(report["label_state"]),
        "label_evidence": _totals(report["label_evidence"]),
        "report": {
            "features": report["features"],
            "repairs": report["repairs"],
            "self_overlap": report["self_overlap"],
            "pairwise": {f"{a} x {b}": figures for (a, b), figures in report["pairwise"].items()},
            "layer_pairs": {f"{a} x {b}": figures for (a, b), figures in report["layer_pairs"].items()},
            "repeated_geokeys": report["repeated_geokeys"],
        },
        "notes": [
            "source_id is the file name plus the row index as delivered; a re-delivery reassigns it.",
            "The per-source sha256 above says which delivery a source_id belongs to.",
            "No de-duplication: overlapping records are kept and measured, not resolved.",
        ],
    }
    sidecar.write_text(json.dumps(document, indent=2, sort_keys=False, default=str) + "\n", encoding="utf-8")
    log.info("wrote %s and %s", out, sidecar)
    return sidecar


# --------------------------------------------------------------------------- command line


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="merge_hazards.py", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--sources", type=Path, required=True, help="the source table (YAML), kept outside the repo")
    parser.add_argument("--layers", type=Path, required=True, help="directory holding the source table's layers")
    parser.add_argument("--out", type=Path, help="GeoPackage to write; the sidecar sits beside it")
    parser.add_argument("--dry-run", action="store_true", help="print the report and write nothing")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run and args.out is None:
        parser.error("--out is required unless --dry-run is given")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    configure_logging(logging.DEBUG if args.verbose else logging.INFO, "%(levelname)s %(message)s")
    try:
        sources = load_sources(args.sources)
        frames, repairs = read_layers(args.layers, sources)
        merged = merge_layers(frames, sources)
        report = overlap_report(merged, repairs)
    except (RuntimeError, ValueError, OSError) as exc:
        log.error("%s", exc)
        return 1

    for line in _report_lines(report):
        print(line)

    if args.dry_run:
        print("Nothing was written. Drop --dry-run and give --out to write the layer.")
        return 0
    write_outputs(merged, report, args.out, args.layers, list(sources))
    return 0


if __name__ == "__main__":
    sys.exit(main())

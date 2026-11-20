#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""audit_buffer0_damage.py — look for evidence of buffer(0) repair in a cleaned polygon file.

Why this exists
---------------
The inherited pilot's polygon-cleaning script used to repair self-intersecting rings with ``geom.buffer(0)``.
buffer(0) resolves a self-intersection by keeping only the lobe whose ring orientation places
it inside the polygon and **silently discarding the rest**. On a symmetric bowtie that is
exactly half the area. Measured on the FSD completion-report corpus, buffer(0) discarded 7.5%
of the repaired area overall and 38.5% on the worst single record.

That script has been run to produce files that went to the CHM broker, so the loss may be
realised in production data rather than hypothetical.

What this check CAN establish
-----------------------------
* whether the file was produced by the fixed code (it stamps ``geometryRepair`` and
  ``areaBeforeRepair``/``areaAfterRepair``), in which case the loss is bounded and logged;
* whether any invalid geometry survives;
* **candidates** for having been repaired, via two independent heuristics (below);
* where the file carries an independently reported area, the shortfall of the geometry
  against it — the only *quantitative* estimate of loss available after the fact.

What this check CANNOT establish
--------------------------------
**If the original ring is gone, what buffer(0) discarded is not recoverable from the output.**
buffer(0) returns a valid, well-formed polygon and records nothing about what it removed.
There is no residue in the geometry that says "a lobe used to be here". Everything this script
reports for an old-style file is therefore *evidence of repair*, not *measurement of loss* —
except the reported-area shortfall, and that conflates repair loss with every other reason a
field-measured area and a digitised polygon disagree.

The definitive check is to re-run the fixed cleaner against the original ``.ods`` sources and
diff the areas. Nothing here substitutes for that.

Usage
-----
    python scripts/audit_buffer0_damage.py source_13_polygons.geojson [more.geojson ...]
    python scripts/audit_buffer0_damage.py --json out.json source_13_polygons.geojson
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

try:
    from shapely.geometry import MultiPolygon, Polygon, shape
except ImportError:  # pragma: no cover
    print("ERROR: shapely is required", file=sys.stderr)
    raise

#: Properties the fixed cleaner stamps on a repaired feature.
REPAIR_MARKERS = ("geometryRepair", "areaBeforeRepair", "areaAfterRepair")

#: Property names that might carry an independently measured area (field form 4.1 etc.).
REPORTED_AREA_KEYS = ("areaReported", "area_reported", "Area", "area", "totalArea")

#: Two ring vertices closer than this (in the file's own units) count as a pinch.
PINCH_EPS = 1e-9

#: A source coordinate derived from MGRS lands on a metre grid; reprojected to degrees at
#: the study region's latitude that is ~1e-5. A computed intersection point carries far more precision.
#: Vertices with more than this many decimal places are candidates for being computed.
PRECISION_DP = 9


def decimals(value: float) -> int:
    """Decimal places in the shortest repr of ``value``."""
    text = repr(float(value))
    if "e" in text or "E" in text:
        return PRECISION_DP + 1  # scientific notation implies high precision
    return len(text.split(".")[1]) if "." in text else 0


def rings(geom) -> list[list]:
    if isinstance(geom, Polygon):
        return [list(geom.exterior.coords)] + [list(r.coords) for r in geom.interiors]
    if isinstance(geom, MultiPolygon):
        return [r for g in geom.geoms for r in rings(g)]
    return []


def pinch_points(geom) -> int:
    """Non-adjacent ring vertices that coincide — the fingerprint of a ring folded on itself."""
    total = 0
    for ring in rings(geom):
        pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
        for i in range(len(pts)):
            for j in range(i + 2, len(pts)):
                if i == 0 and j == len(pts) - 1:
                    continue  # adjacent through the closure
                if math.dist(pts[i][:2], pts[j][:2]) <= PINCH_EPS:
                    total += 1
    return total


def high_precision_vertices(geom) -> int:
    """Vertices carrying far more precision than a surveyed coordinate would.

    A heuristic, and a weak one: it fires on a computed intersection point, but also on any
    file whose coordinates were never rounded. Read it alongside the other signals, never
    alone.
    """
    total = 0
    for ring in rings(geom):
        for x, y, *_ in ring:
            if decimals(x) > PRECISION_DP or decimals(y) > PRECISION_DP:
                total += 1
    return total


def reported_area(props: dict[str, Any]) -> float | None:
    for key in REPORTED_AREA_KEYS:
        value = props.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None


def audit_feature(feature: dict, index: int) -> dict[str, Any]:
    props = feature.get("properties") or {}
    geom_json = feature.get("geometry")
    out: dict[str, Any] = {
        "index": index,
        "id": props.get("hazardId") or props.get("polyId") or props.get("id"),
        "geometry_type": (geom_json or {}).get("type"),
        # Non-null, not merely present: the parser emits these keys as null on every
        # record, so a presence check would call the whole file "repaired".
        "repair_stamped": any(props.get(k) is not None for k in REPAIR_MARKERS),
        "invalid": None,
        "pinch_points": None,
        "high_precision_vertices": None,
        "area_geom": None,
        "area_reported": reported_area(props),
        "area_shortfall_ratio": None,
    }
    if not geom_json:
        return out
    geom = shape(geom_json)
    out["invalid"] = not geom.is_valid
    out["pinch_points"] = pinch_points(geom)
    out["high_precision_vertices"] = high_precision_vertices(geom)
    out["area_geom"] = geom.area
    if out["area_reported"] and out["area_geom"]:
        # Only meaningful when the file's coordinates are in a metric CRS. In degrees the
        # ratio is nonsense, which is why it is reported as a ratio and flagged below.
        out["area_shortfall_ratio"] = out["area_geom"] / out["area_reported"]
    return out


def audit_file(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features") or []
    rows = [audit_feature(f, i) for i, f in enumerate(features)]

    degrees = _looks_like_degrees(rows)
    stamped = [r for r in rows if r["repair_stamped"]]
    invalid = [r for r in rows if r["invalid"]]
    pinched = [r for r in rows if (r["pinch_points"] or 0) > 0]
    precise = [r for r in rows if (r["high_precision_vertices"] or 0) > 0]
    multi = [r for r in rows if r["geometry_type"] == "MultiPolygon"]
    return {
        "path": str(path),
        "n_features": len(features),
        "coordinates_look_like_degrees": degrees,
        "repair_stamped": len(stamped),
        "invalid": len(invalid),
        "pinch_candidates": len(pinched),
        "high_precision_candidates": len(precise),
        "multipolygons": len(multi),
        "rows": rows,
    }


def _looks_like_degrees(rows: list[dict[str, Any]]) -> bool:
    areas = [r["area_geom"] for r in rows if r["area_geom"]]
    return bool(areas) and max(areas) < 1.0


def report(result: dict[str, Any], verbose: bool = False) -> None:
    print(f"\n=== {result['path']}")
    print(f"  features                        : {result['n_features']}")
    print(f"  stamped as repaired (fixed code): {result['repair_stamped']}")
    print(f"  invalid geometries remaining    : {result['invalid']}")
    print(f"  MultiPolygons                   : {result['multipolygons']}")
    print(f"  pinch-point candidates          : {result['pinch_candidates']}")
    print(f"  high-precision-vertex candidates: {result['high_precision_candidates']}")

    if result["repair_stamped"]:
        print("\n  This file was produced by the FIXED cleaner: repairs are stamped with")
        print("  areaBeforeRepair/areaAfterRepair, so the change is recorded, not inferred.")
        for row in result["rows"]:
            if row["repair_stamped"]:
                # repr: the id is a layer attribute, and repr escapes every unprintable character (L-16)
                print(f"    {row['id']!r}: geometry area {row['area_geom']}")
    else:
        print("\n  No repair stamps found. Either nothing was repaired, or this file predates")
        print("  the fix. The two cannot be told apart from the output alone.")

    if result["multipolygons"] == 0 and result["pinch_candidates"] > 0:
        print("\n  NOTE: pinch candidates with zero MultiPolygons is consistent with buffer(0)")
        print("  repair — make_valid would typically have produced a MultiPolygon. Consistent")
        print("  with, not proof of.")

    if result["coordinates_look_like_degrees"]:
        print("\n  NOTE: coordinates appear to be in degrees; geometry areas are square degrees")
        print("  and the reported-area comparison below is not meaningful. Reproject first.")

    shortfalls = [r for r in result["rows"] if r["area_shortfall_ratio"] is not None]
    if shortfalls and not result["coordinates_look_like_degrees"]:
        ratios = sorted(r["area_shortfall_ratio"] for r in shortfalls)
        under = [r for r in ratios if r < 0.9]
        print(f"\n  geometry area / reported area, over {len(ratios)} feature(s) carrying both:")
        print(f"    min {ratios[0]:.3f}  median {ratios[len(ratios) // 2]:.3f}  max {ratios[-1]:.3f}")
        print(f"    below 0.9 (geometry smaller than reported): {len(under)}")
        print("    A dropped lobe would push this ratio down, but so would a dozen other")
        print("    things. Treat it as a screen, not a measurement.")
    elif not shortfalls:
        print("\n  No feature carries an independently reported area, so no quantitative")
        print("  estimate of loss is possible from this file.")

    if verbose:
        print("\n  per-feature detail:")
        for row in result["rows"]:
            if row["invalid"] or row["pinch_points"] or row["repair_stamped"]:
                print(f"    {row}")

    print("\n  LIMIT: if this file was produced by buffer(0) and the source .ods files are")
    print("  gone, what was discarded cannot be recovered from this file. Re-run the fixed")
    print("  cleaner against the originals and diff the areas — nothing here substitutes.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None, help="write full results as JSON")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    results = []
    for path in args.files:
        if not path.exists():
            print(f"ERROR: not found: {path}", file=sys.stderr)
            return 1
        result = audit_file(path)
        results.append(result)
        report(result, verbose=args.verbose)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2, default=str))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

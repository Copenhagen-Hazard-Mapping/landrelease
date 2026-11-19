# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Build ``data/raw/hazards.gpkg`` from the parser's completion-report output.

This is the one real hazard source: ``completion_reports.geojson``, produced by
``parser/parse_completion_reports.py`` from the FSD/DMA report corpus. The pipeline reads a
polygon layer and nothing else from it - :func:`landrelease.sampling.sample_positives`
iterates ``hazards.geometry``, and ``hazards.crs`` seeds the metric CRS - but the attributes
are carried through anyway so a prediction can be traced back to the evidence behind it.

Every stage reports how many records it dropped and why. Nothing is imputed, nothing is
filled, and nothing is dropped silently: :class:`ImportReport` is returned alongside the
layer and is written next to it as JSON.

Deduplication is the one non-obvious step. The corpus reports the same physical hazard area
in several document sets - a completion form, its coordinate sidecar, an Arabic narrative -
so noticeably fewer distinct locations than geometry-bearing records. Left in, those areas would be
weighted two or three times in training and would straddle any cross-validation fold.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from landrelease import crs as crs_mod
from landrelease import io
from landrelease import provenance as prov

log = logging.getLogger(__name__)

#: Validation statuses the parser assigns that are usable as hazard evidence.
USABLE_STATUSES = ("pass", "warn")

#: Decimals used when rounding projected (metre) centroids to detect duplicate reports.
DEDUP_DECIMALS = 3

#: Columns written to the hazard layer, in order. Everything else is report metadata.
OUTPUT_COLUMNS = [
    "hazard_id",
    "date",
    "district",
    "area_m2",
    "scale_class",
    "items_found",
    "label_state",
    "hazard_class",
    "validation_status",
    "geom_source",
    "n_source_reports",
    "source_stems",
    prov.PROVENANCE_FIELD,
]

#: Boundary between a cleared structure and cleared open ground (m^2).
BUILDING_SCALE_M2 = 1000.0


@dataclass
class ImportReport:
    """Counts at every filtering stage, plus what was lost and where."""

    source: str = ""
    provenance: str = ""
    stages: list[dict[str, Any]] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=dict)
    label_states: dict[str, int] = field(default_factory=dict)
    invalid_geometries_repaired: int = 0
    unrepairable_geometries: int = 0
    crs_in: str = ""
    crs_out: str = ""

    def stage(self, name: str, kept: int, note: str = "") -> None:
        previous = self.stages[-1]["kept"] if self.stages else kept
        self.stages.append({"stage": name, "kept": kept, "dropped": previous - kept, "note": note})

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def label_state(items_found: Any, findings: Any) -> str:
    """Classify a record's label into ``positive`` / ``zero`` / ``unknown``.

    The parser writes ``itemsFoundTotal = qty_docx or n_xlsx or 0``, which collapses "no
    finding table was parsed" into a literal zero. A zero is therefore only evidence of a
    clear area when a findings list was actually parsed; otherwise the label is unknown, and
    saying so is the whole point of this function.
    """
    value = pd.to_numeric(pd.Series([items_found]), errors="coerce").iloc[0]
    has_findings = findings is not None and not (isinstance(findings, float) and pd.isna(findings))
    if pd.isna(value):
        return "unknown"
    if value > 0:
        return "positive"
    return "zero" if has_findings else "unknown"


def scale_class(area_m2: Any) -> str | None:
    """``building`` below 1000 m^2, ``area`` at or above it, ``None`` when unknown."""
    value = pd.to_numeric(pd.Series([area_m2]), errors="coerce").iloc[0]
    if pd.isna(value):
        return None
    return "building" if value < BUILDING_SCALE_M2 else "area"


def _hazard_class(findings: Any) -> str:
    from landrelease.corpus_stats import record_hazard_class

    return record_hazard_class(findings)


def load_completions(path: str | Path, *, allow_synthetic: bool = False) -> gpd.GeoDataFrame:
    """Read the parser output, refusing anything that looks fabricated.

    The guard runs before the data is used for anything. ``allow_synthetic`` is keyword-only
    and cannot be supplied from a config file - see :mod:`landrelease.provenance`.
    """
    path = Path(path)
    # repair=False so that geometry repair is counted by build_hazards rather than happening
    # silently at read time; the import report is the only place that accounting belongs.
    gdf = io.read_vec(path, repair=False)
    prov.guard(path=path, source=path.name, allow_synthetic=allow_synthetic)
    if len(gdf):
        prov.guard_frame(gdf, source=path.name, allow_synthetic=allow_synthetic)
    return gdf


def build_hazards(
    completions: gpd.GeoDataFrame,
    *,
    source: str = "completion_reports.geojson",
    provenance: str = prov.REAL,
    statuses: Sequence[str] = USABLE_STATUSES,
    dedup: bool = True,
    allow_synthetic: bool = False,
) -> tuple[gpd.GeoDataFrame, ImportReport]:
    """Turn parser records into the pipeline's hazard layer, counting every drop."""
    if provenance not in prov.VALID_PROVENANCE:
        raise prov.ProvenanceError(f"provenance must be one of {list(prov.VALID_PROVENANCE)}, got {provenance!r}")
    prov.guard(provenance=provenance, source=source, allow_synthetic=allow_synthetic)

    report = ImportReport(source=source, provenance=provenance)
    report.crs_in = str(completions.crs)
    frame = completions.copy()
    report.stage("read", len(frame), "features in the parser output")

    # 1. usable validation status
    if "validationStatus" in frame.columns:
        before_counts = frame["validationStatus"].value_counts().to_dict()
        frame = frame[frame["validationStatus"].isin(list(statuses))]
        report.dropped["validation_status_not_usable"] = report.stages[-1]["kept"] - len(frame)
        report.stage("validation_status", len(frame), f"kept {list(statuses)}; input mix {before_counts}")

    # 2. geometry present
    frame = frame[frame.geometry.notna() & ~frame.geometry.is_empty]
    report.stage("geometry_present", len(frame), "dropped null/empty geometries")

    # 3. repair invalid rings (the pipeline's own reader would do this on load anyway)
    invalid = ~frame.geometry.is_valid
    report.invalid_geometries_repaired = int(invalid.sum())
    if invalid.any():
        frame = io.repair_geometries(frame, label=source)
    still_bad = int((~frame.geometry.is_valid).sum()) if len(frame) else 0
    report.unrepairable_geometries = still_bad
    if still_bad:
        frame = frame[frame.geometry.is_valid]
    report.stage(
        "geometry_valid", len(frame), f"repaired {report.invalid_geometries_repaired}, unrepairable {still_bad}"
    )

    # 4. positive area — a zero-area polygon cannot host a sample point.
    # Measured in a projected CRS: `.area` on lon/lat returns square degrees, which is
    # meaningless as a magnitude even though the >0 test would survive it. Skipped when the
    # frame is already empty: a UTM zone cannot be derived from empty bounds.
    if len(frame):
        metric_crs = crs_mod.resolve("auto", frame)
        metric = frame.to_crs(metric_crs)
        frame = frame[metric.geometry.area.to_numpy() > 0]
        note = f"dropped zero-area polygons (measured in {metric_crs})"
    else:
        note = "skipped: no records remain"
    report.stage("positive_area", len(frame), note)

    if len(frame) == 0:
        empty = gpd.GeoDataFrame(columns=OUTPUT_COLUMNS + ["geometry"], geometry="geometry", crs=completions.crs)
        report.crs_out = str(completions.crs)
        return empty, report

    # 5. attributes
    out = gpd.GeoDataFrame(
        {
            "hazard_id": frame.get("hazardId"),
            "date": frame.get("date"),
            "district": frame.get("district"),
            "area_m2": pd.to_numeric(frame.get("areaComputed"), errors="coerce"),
            "items_found": pd.to_numeric(frame.get("itemsFoundTotal"), errors="coerce"),
            "validation_status": frame.get("validationStatus"),
            "geom_source": frame.get("geomSource"),
        },
        geometry=frame.geometry.values,
        crs=frame.crs,
    )
    # A missing findings list arrives as NaN from the geo reader; normalise to None so the
    # shared classifier sees the same value it would from raw JSON.
    if "findings" in frame.columns:
        findings = [None if (f is None or isinstance(f, float)) else f for f in frame["findings"]]
    else:
        findings = [None] * len(frame)
    out["label_state"] = [label_state(i, f) for i, f in zip(out["items_found"], findings)]
    out["hazard_class"] = [_hazard_class(f) for f in findings]
    out["scale_class"] = [scale_class(a) for a in out["area_m2"]]
    stems = frame["sourceStem"] if "sourceStem" in frame.columns else pd.Series([""] * len(frame))
    out["source_stems"] = [str(s) for s in stems]
    out["n_source_reports"] = 1
    out[prov.PROVENANCE_FIELD] = provenance

    # 6. deduplicate repeated reports of the same physical area
    if dedup:
        out = _dedup(out, report)
    else:
        report.stage("dedup", len(out), "skipped")

    report.label_states = {str(k): int(v) for k, v in out["label_state"].value_counts().items()}
    report.crs_out = str(out.crs)
    return out[OUTPUT_COLUMNS + ["geometry"]].reset_index(drop=True), report


def _dedup(out: gpd.GeoDataFrame, report: ImportReport) -> gpd.GeoDataFrame:
    """Collapse records describing one physical area into a single polygon.

    Two records are the same area when their centroids agree to :data:`DEDUP_DECIMALS`
    places. Where they also share a hazard id that id is kept; the surviving row keeps the
    largest polygon and records how many reports it came from. A record with a *positive*
    label wins over one with an unknown label, so deduplication never discards evidence.
    """
    # Centroids in the projected CRS: a degree-space centroid keys duplicates just as well,
    # but mixing units across the module invites the next reader to compare them.
    centroids = out.to_crs(crs_mod.resolve("auto", out)).geometry.centroid
    key = pd.Series(
        list(zip(centroids.x.round(DEDUP_DECIMALS), centroids.y.round(DEDUP_DECIMALS))),
        index=out.index,
    )
    priority = out["label_state"].map({"positive": 0, "zero": 1, "unknown": 2}).fillna(3)
    order = np.lexsort((-out["area_m2"].fillna(0).to_numpy(), priority.to_numpy()))
    ordered = out.iloc[order]
    ordered_key = key.iloc[order]

    winners = ~ordered_key.duplicated(keep="first")
    counts = ordered_key.value_counts()
    kept = ordered[winners].copy()
    kept["n_source_reports"] = [int(counts[k]) for k in ordered_key[winners]]
    merged_stems = ordered.groupby(ordered_key.values)["source_stems"].apply(lambda s: "; ".join(sorted(set(s))))
    kept["source_stems"] = [merged_stems[k] for k in ordered_key[winners]]

    report.dropped["duplicate_reports_of_same_area"] = len(out) - len(kept)
    report.stage("dedup", len(kept), f"collapsed to distinct locations at {DEDUP_DECIMALS} dp")
    return kept.sort_index()


def write_hazards(hazards: gpd.GeoDataFrame, path: str | Path, report: ImportReport | None = None) -> Path:
    """Write the layer, and the import report beside it."""
    path = Path(path)
    io.write_vec(hazards, path)
    if report is not None:
        (path.parent / f"{path.stem}.import.json").write_text(report.to_json())
    return path


def import_completions(
    source_path: str | Path,
    output_path: str | Path,
    *,
    provenance: str = prov.REAL,
    dedup: bool = True,
    allow_synthetic: bool = False,
) -> tuple[gpd.GeoDataFrame, ImportReport]:
    """End-to-end: read the parser output, build the hazard layer, write it."""
    completions = load_completions(source_path, allow_synthetic=allow_synthetic)
    hazards, report = build_hazards(
        completions,
        source=str(source_path),
        provenance=provenance,
        dedup=dedup,
        allow_synthetic=allow_synthetic,
    )
    write_hazards(hazards, output_path, report)
    log.info("wrote %d hazard polygons -> %s", len(hazards), output_path)
    return hazards, report

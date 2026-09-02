# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Pre-flight validation of a deployment's input layers.

Everything here runs *before* a pipeline stage does, and reads no more than it must. The
point is that an organisation pointing this tool at its own data finds out in one second
that a boundary is missing or a layer carries no CRS, rather than three minutes into a run
that has already sampled and written a feature table.

Findings are graded by what they cost:

``error``
    The run will fail, or - worse - succeed on data that cannot mean what it appears to.
    A hazard layer that does not intersect the boundary is an error rather than a warning:
    nothing crashes, positives are drawn inside the hazards and negatives inside the
    boundary, and the model learns to separate two regions instead of two conditions.
``warn``
    The run will complete, degraded in a way worth knowing about: a missing optional layer
    drops a feature column, an undeclared CRS is assumed, an absent ``type_field`` silently
    becomes ``unknown``.
``info``
    Facts a reader needs to interpret the result - the resolved metric CRS, how many samples
    the configuration implies, how many spatial blocks cross-validation will have to work
    with.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np
import rasterio

from landrelease import crs as crs_mod
from landrelease import evaluation as E
from landrelease import features as F
from landrelease import io
from landrelease import provenance as prov
from landrelease.config import Config

log = logging.getLogger(__name__)

ERROR = "error"
WARN = "warn"
INFO = "info"
_ORDER = {ERROR: 0, WARN: 1, INFO: 2}

#: Largest raster window read when probing for an all-nodata band. A decimated read answers
#: the question at constant cost, whatever the source resolution.
_PROBE = 512


@dataclass(frozen=True)
class Finding:
    level: str
    scope: str
    message: str

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return f"{self.level.upper():5}  {self.scope:14}  {self.message}"


@dataclass
class CheckReport:
    findings: List[Finding] = field(default_factory=list)

    def add(self, level: str, scope: str, message: str) -> None:
        self.findings.append(Finding(level, scope, message))

    def of(self, level: str) -> List[Finding]:
        return [f for f in self.findings if f.level == level]

    @property
    def ok(self) -> bool:
        """True when nothing will stop the run. Warnings do not make a config unusable."""
        return not self.of(ERROR)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "counts": {level: len(self.of(level)) for level in (ERROR, WARN, INFO)},
            "findings": [{"level": f.level, "scope": f.scope, "message": f.message} for f in self.findings],
        }

    def render(self) -> str:
        ordered = sorted(self.findings, key=lambda f: (_ORDER[f.level], f.scope))
        lines = [str(f) for f in ordered]
        counts = self.to_dict()["counts"]
        lines.append("")
        lines.append(
            f"{counts[ERROR]} error(s), {counts[WARN]} warning(s)  ->  "
            + ("ready to run" if self.ok else "NOT ready: fix the errors above")
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------- inventory


def _declared_layers(cfg: Config) -> Dict[str, Dict[str, Any]]:
    """Every vector path key the run will open, with what is expected of it.

    ``hazards`` carries no feature of its own - it supplies the labels - so it is not in
    ``features.layers`` and has to be added explicitly. ``boundary`` is required even when no
    layer references it, because the prediction grid is cut from it.
    """
    declared: Dict[str, Dict[str, Any]] = {
        "hazards": {"required": True, "type_field": None, "value_fields": {}, "roles": ["labels"]},
        "boundary": {"required": True, "type_field": None, "value_fields": {}, "roles": ["prediction grid"]},
    }
    for layer in cfg.features.layers:
        entry = declared.setdefault(
            layer.path_key,
            {"required": not layer.optional, "type_field": None, "value_fields": {}, "roles": []},
        )
        entry["roles"].append(f"feature {layer.name!r}")
        entry["required"] = entry["required"] or not layer.optional
        entry["type_field"] = entry["type_field"] or layer.type_field
        entry["value_fields"] = {**entry["value_fields"], **layer.value_fields}
    return declared


# --------------------------------------------------------------------------- probes


def _check_vector(report: CheckReport, cfg: Config, key: str, spec: Dict[str, Any]) -> Optional[gpd.GeoDataFrame]:
    path = cfg.path(key)
    roles = ", ".join(spec["roles"])
    if not path.exists():
        if spec["required"]:
            report.add(ERROR, key, f"required layer missing: {path}  ({roles})")
        else:
            report.add(WARN, key, f"optional layer absent; its feature column will be dropped: {path}")
        return None
    try:
        gdf = io.read_vec(path, repair=False)
    except Exception as exc:  # noqa: BLE001 - any reader failure is the same finding
        report.add(ERROR, key, f"unreadable ({type(exc).__name__}): {path}")
        return None

    if len(gdf) == 0:
        level = ERROR if spec["required"] else WARN
        report.add(level, key, f"contains no features: {path}")
        return gdf

    if gdf.crs is None:
        level = ERROR if key == "hazards" and str(cfg.project.crs_metric).lower() == "auto" else WARN
        report.add(level, key, "no CRS declared; it will be assumed to be the working CRS")
    else:
        report.add(INFO, key, f"{len(gdf)} feature(s), CRS {gdf.crs.to_string()}  ({roles})")

    geoms = gdf.geometry
    missing = int(geoms.isna().sum() + geoms.is_empty.sum())
    if missing:
        report.add(WARN, key, f"{missing} null/empty geometr(ies) will be dropped")
    invalid = int((~geoms.is_valid).sum())
    if invalid:
        report.add(WARN, key, f"{invalid} invalid geometr(ies) will be repaired with make_valid")

    if spec["type_field"] and spec["type_field"] not in gdf.columns:
        report.add(WARN, key, f"declared type_field {spec['type_field']!r} is absent; the category becomes 'unknown'")
    for feature_name, column in spec["value_fields"].items():
        if column not in gdf.columns:
            report.add(WARN, key, f"declared value field {column!r} is absent; {feature_name!r} will be NaN")
    return gdf


def _check_raster(report: CheckReport, cfg: Config, key: str, required: bool) -> None:
    path = cfg.path(key)
    if not path.exists():
        level = ERROR if required else WARN
        report.add(level, key, f"{'required' if required else 'optional'} raster missing: {path}")
        return
    try:
        with rasterio.open(path) as src:
            if src.crs is None:
                report.add(WARN, key, "raster has no CRS; sampling assumes it matches the working CRS")
            report.add(
                INFO, key,
                f"{src.width}x{src.height} raster, {src.count} band(s), CRS "
                f"{src.crs.to_string() if src.crs else 'none'}, nodata {src.nodata}",
            )
            step = max(src.width // _PROBE, src.height // _PROBE, 1)
            band = src.read(1, out_shape=(max(src.height // step, 1), max(src.width // step, 1)))
            finite = np.isfinite(band)
            if src.nodata is not None:
                finite &= band != src.nodata
            if not finite.any():
                report.add(WARN, key, "every sampled pixel is nodata; this feature will be entirely NaN")
    except Exception as exc:  # noqa: BLE001
        report.add(ERROR, key, f"unreadable ({type(exc).__name__}): {path}")


# --------------------------------------------------------------------------- report


def check_config(cfg: Config) -> CheckReport:
    """Validate every input a run of ``cfg`` would open, without running a stage."""
    report = CheckReport()
    report.add(INFO, "config", f"workspace root {cfg.root}")

    declared = _declared_layers(cfg)
    frames = {key: _check_vector(report, cfg, key, spec) for key, spec in declared.items()}
    for raster in cfg.features.rasters:
        _check_raster(report, cfg, raster.path_key, required=not raster.optional)

    hazards, boundary = frames.get("hazards"), frames.get("boundary")
    if hazards is None or len(hazards) == 0:
        report.add(ERROR, "config", "no usable hazard layer; nothing downstream can run")
        return report

    # ------------------------------------------------------------------ working CRS
    try:
        metric = crs_mod.resolve(cfg.project.crs_metric, hazards, strict=cfg.project.strict_crs)
        report.add(INFO, "config", f"working (metric) CRS resolves to {metric}")
    except Exception as exc:  # noqa: BLE001 - surface whatever resolve refused, verbatim
        report.add(ERROR, "config", f"cannot resolve a metric CRS: {exc}")
        return report

    hazards_m = hazards.to_crs(metric) if hazards.crs is not None else hazards.set_crs(metric)
    hazards_m = io.repair_geometries(hazards_m, label="hazards")
    usable = hazards_m[hazards_m.geometry.area > 0] if len(hazards_m) else hazards_m
    if len(usable) == 0:
        report.add(ERROR, "hazards", "no hazard polygon has positive area; no positive can be sampled")
        return report
    if len(usable) < len(hazards):
        report.add(WARN, "hazards", f"{len(hazards) - len(usable)} hazard(s) have no area and will be skipped")

    if prov.PROVENANCE_FIELD not in hazards.columns:
        report.add(
            WARN, "hazards",
            f"no {prov.PROVENANCE_FIELD!r} column; add one set to 'real' or 'synthetic' so the "
            "generator refuses to overwrite this layer",
        )
    else:
        values = hazards[prov.PROVENANCE_FIELD].tolist()
        report.add(INFO, "hazards", f"{prov.PROVENANCE_FIELD}={'real' if prov.declares_real(values) else 'synthetic'}")

    # ------------------------------------------------------------------ cross-layer
    if boundary is not None and len(boundary):
        boundary_m = boundary.to_crs(metric) if boundary.crs is not None else boundary.set_crs(metric)
        area = io.repair_geometries(boundary_m, label="boundary").geometry.union_all()
        hit = int(usable.geometry.intersects(area).sum())
        if hit == 0:
            report.add(
                ERROR, "boundary",
                "no hazard polygon intersects the boundary. Nothing crashes, but positives would "
                "be drawn inside the hazards and negatives inside the boundary, so the model "
                "would separate two regions rather than two conditions. Check the CRS and extent "
                "of both layers.",
            )
        elif hit < len(usable):
            report.add(WARN, "boundary", f"only {hit}/{len(usable)} hazard(s) intersect the boundary")
        cells = area.area / (cfg.predict.grid_resolution_m ** 2)
        report.add(INFO, "boundary", f"prediction grid will be roughly {int(cells):,} cells at {cfg.predict.grid_resolution_m:g} m")
        if cells > 5_000_000:
            report.add(WARN, "boundary", "that grid is very large; consider a coarser predict.grid_resolution_m")

    # ------------------------------------------------------------------ what the run implies
    spec = F.feature_spec(cfg, cfg.features.feature_set)
    report.add(INFO, "config", f"feature set {cfg.features.feature_set!r}: {len(spec)} column(s) -> {spec.columns}")
    report.add(INFO, "config", f"models enabled: {cfg.models.enabled}")

    # ------------------------------------------------------------------ label semantics
    from landrelease import sampling as S

    declared = S.hazard_label_states(usable)
    admitted = S.positive_source_mask(usable, cfg.sampling.positive_label_states)
    sources = usable[admitted]
    states = declared.value_counts().to_dict()
    if set(states) == {S.STATE_UNDECLARED}:
        report.add(
            WARN, "labels",
            f"the hazard layer declares no {S.LABEL_STATE_COL!r} column, so every polygon is "
            "taken as positive evidence. If some records describe ground that was surveyed and "
            "found clear, add the column - a positive drawn inside one teaches the opposite of "
            "what it establishes.",
        )
    else:
        report.add(INFO, "labels", f"{S.LABEL_STATE_COL} on the hazard layer: {states}")
        report.add(
            INFO, "labels",
            f"positive_label_states={list(cfg.sampling.positive_label_states)} admits "
            f"{len(sources)}/{len(usable)} polygon(s) as positive evidence",
        )
        excluded = declared[~admitted].value_counts().to_dict()
        if excluded:
            report.add(INFO, "labels", f"excluded from positives: {excluded}")
        evidenced = int((declared[admitted] == "positive").sum())
        if len(sources) and evidenced / len(sources) < 0.5:
            report.add(
                WARN, "labels",
                f"only {evidenced}/{len(sources)} admitted polygon(s) have evidenced "
                "contamination; the rest are 'unknown'. The models will substantially be "
                "learning where survey happened - state that alongside any metric.",
            )
    if len(sources) == 0:
        report.add(
            ERROR, "labels",
            f"no hazard polygon is admitted as positive evidence: the layer declares "
            f"{sorted(states)} and positive_label_states admits "
            f"{list(cfg.sampling.positive_label_states)}",
        )
        return report

    per = cfg.sampling.positives_per_polygon
    positives = len(sources) * per
    total = positives * (1 + cfg.sampling.negatives_per_positive)
    report.add(INFO, "sampling", f"~{positives} positive(s) and ~{total} row(s) total from {len(sources)} polygon(s)")
    if positives < 50:
        report.add(WARN, "sampling", f"~{positives} positives is very few; treat every metric as indicative")

    centroids = sources.geometry.centroid
    blocks = len(np.unique(E.spatial_block_labels(centroids.x, centroids.y, cfg.evaluation.block_size_m)))
    report.add(
        INFO, "evaluation",
        f"hazard polygons fall in {blocks} block(s) of {cfg.evaluation.block_size_m:g} m; "
        f"sampled points will span at least that many",
    )
    if blocks < cfg.evaluation.n_splits:
        report.add(
            WARN, "evaluation",
            f"fewer indicative blocks ({blocks}) than evaluation.n_splits ({cfg.evaluation.n_splits}); "
            "cross-validation caps the fold count at the number of blocks",
        )
    return report


def check_paths(cfg: Config) -> CheckReport:
    """Backwards-friendly alias for :func:`check_config`."""
    return check_config(cfg)

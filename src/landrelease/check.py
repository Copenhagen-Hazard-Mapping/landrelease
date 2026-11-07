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
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from pyproj.aoi import AreaOfInterest
from pyproj.transformer import TransformerGroup
from scipy.spatial import cKDTree

from landrelease import crs as crs_mod
from landrelease import evaluation as E
from landrelease import features as F
from landrelease import heatmap, io
from landrelease import provenance as prov
from landrelease.config import Config
from landrelease.safe_text import terminal_safe

log = logging.getLogger(__name__)

ERROR = "error"
WARN = "warn"
INFO = "info"
_ORDER = {ERROR: 0, WARN: 1, INFO: 2}

#: Largest raster window read when probing for an all-nodata band. A decimated read answers
#: the question at constant cost, whatever the source resolution.
_PROBE = 512

#: Coarsest accepted accuracy, in metres, of a layer's transformation to WGS 84 (D4). A legacy datum whose best
#: known transformation is coarser is a WARN: its features may sit that far from where WGS 84 layers put them.
DATUM_ACCURACY_LIMIT_M = 10.0
_WGS84 = CRS.from_epsg(4326)


#: Version of the JSON report shape. Bumped when a consumer would have to change to read it;
#: adding a key does not bump it, because a reader that ignores unknown keys still works. The
#: dashboard reads this report, and a version is what lets it refuse a shape it does not know.
#: Documented for consumers in `docs/check-report.md`.
SCHEMA_VERSION = "landrelease/check-report/1"


@dataclass(frozen=True)
class Finding:
    """One observation about the configured data, and optionally what to do about it.

    ``fix`` is a separate field rather than a sentence appended to ``message`` because this
    report is a published interface: the dashboard has to render the action differently from
    the observation, and a consumer that has to pull the action back out of prose with a
    regular expression will eventually pull out the wrong half. It is ``None`` when there is no
    single action worth naming - better absent than filled with a hedge.
    """

    level: str
    scope: str
    message: str
    fix: str | None = None

    def __str__(self) -> str:
        """The finding for a terminal: each field through ``terminal_safe``, so a file name holding a newline or
        an escape sequence cannot forge a report line or control the terminal. The line break before ``fix`` is
        this method's own."""
        line = f"{self.level.upper():5}  {terminal_safe(self.scope):14}  {terminal_safe(self.message)}"
        return f"{line}\n{'':21}  fix: {terminal_safe(self.fix)}" if self.fix else line


@dataclass
class CheckReport:
    findings: list[Finding] = field(default_factory=list)

    def add(self, level: str, scope: str, message: str, fix: str | None = None) -> None:
        self.findings.append(Finding(level, scope, message, fix))

    def of(self, level: str) -> list[Finding]:
        return [f for f in self.findings if f.level == level]

    def _scopes_worst_first(self) -> list[str]:
        """Scopes in report order: worst finding first, then alphabetically within a severity.

        Insertion order is deliberately not used. It follows the order the checks happen to run
        in, which is an implementation detail the reader should not have to learn.
        """
        worst: dict[str, int] = {}
        for f in self.findings:
            worst[f.scope] = min(worst.get(f.scope, _ORDER[INFO]), _ORDER[f.level])
        return sorted(worst, key=lambda scope: (worst[scope], scope))

    @property
    def ok(self) -> bool:
        """True when nothing will stop the run. Warnings do not make a config unusable."""
        return not self.of(ERROR)

    def to_dict(self) -> dict[str, Any]:
        """The report as JSON. **Additive only**: no existing key is renamed or removed.

        ``fix`` is omitted from a finding that has none, rather than emitted as ``null``, so a
        consumer can test for the key instead of testing for a value.
        """
        findings = []
        for f in self.findings:
            entry: dict[str, Any] = {"level": f.level, "scope": f.scope, "message": f.message}
            if f.fix:
                entry["fix"] = f.fix
            findings.append(entry)
        return {
            "schema_version": SCHEMA_VERSION,
            "ok": self.ok,
            "counts": {level: len(self.of(level)) for level in (ERROR, WARN, INFO)},
            "findings": findings,
        }

    def render(self) -> str:
        """The report for a person: one block per layer, worst finding first inside each block.

        Grouped by scope rather than sorted by severity alone, because a reader fixing their
        `hazards` layer wants everything about `hazards` together. Sorting by severity across
        the whole report scattered one layer's findings down the screen. Scopes are ordered by
        their own worst finding, so whatever is broken is at the top.
        """
        lines: list[str] = []
        for scope in self._scopes_worst_first():
            for finding in sorted((f for f in self.findings if f.scope == scope), key=lambda f: _ORDER[f.level]):
                lines.append(str(finding))
        counts = self.to_dict()["counts"]
        lines.append("")
        lines.append(
            f"{counts[ERROR]} error(s), {counts[WARN]} warning(s)  ->  "
            + ("ready to run" if self.ok else "NOT ready: fix the errors above")
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------- inventory


def _declared_layers(cfg: Config) -> dict[str, dict[str, Any]]:
    """Every vector path key the run will open, with what is expected of it.

    ``hazards`` carries no feature of its own - it supplies the labels - so it is not in
    ``features.layers`` and has to be added explicitly. ``boundary`` is required even when no
    layer references it, because the prediction grid is cut from it.
    """
    declared: dict[str, dict[str, Any]] = {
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


# --------------------------------------------------------------------------- near misses


@dataclass(frozen=True)
class NearMiss:
    """A file sitting under a layer's stem that is not the file the config named."""

    path: Path
    #: True when the extension is one this pipeline can open at all.
    readable: bool


def near_misses(path: Path) -> list[NearMiss]:
    """Files beside ``path`` that share its stem, classified by whether we could open them.

    The point is the analyst who put ``waterways.geojson`` in the folder and is being told that
    ``waterways`` is missing. Naming what *is* there turns an unexplained error into an obvious
    one, without them leaving the terminal.

    Classification only: this decides nothing about wording or severity, so the two callers can
    say different things about the same file. The readable set is
    :data:`landrelease.io.VECTOR_SUFFIXES` and :data:`landrelease.io.RASTER_SUFFIXES` - the same
    allowlist path resolution uses, never a second copy of it.
    """
    stem = path.name.split(".")[0]
    directory = path.parent
    if not directory.is_dir():
        return []
    readable = io.VECTOR_SUFFIXES | io.RASTER_SUFFIXES
    return [
        NearMiss(candidate, candidate.suffix.lower() in readable)
        for candidate in sorted(directory.glob(f"{stem}.*"))
        # `io.matches_stem` is the rule stem resolution uses, shared rather than repeated:
        # `hazards.import.json` carries a `.json` suffix but is the importer's manifest, not a
        # layer, and offering to rename or convert it would damage the workspace.
        if candidate.is_file() and candidate != path and io.matches_stem(candidate, stem)
    ]


def _accepted_extensions(raster: bool) -> str:
    """The extensions that would satisfy a stem, as a phrase for a person to read."""
    suffixes = io.RASTER_SUFFIXES if raster else io.VECTOR_SUFFIXES
    return ", ".join(sorted(suffixes))


def _missing_layer_findings(report: CheckReport, key: str, path: Path, *, level: str, roles: str, raster: bool) -> None:
    """Report a layer that is not there, saying what would satisfy it and what is nearby.

    Three parts, because a bare path answers none of the reader's questions. Since layers are
    declared as extension-less stems, ``data/raw/boundary`` on its own reads like a file with a
    lost extension; the accepted extensions turn it back into a rule, and the near misses turn a
    typo or a wrong folder into something visible.
    """
    kind = "raster" if raster else "layer"
    detail = f"  ({roles})" if roles else ""
    if path.suffix:
        report.add(
            level,
            key,
            f"{kind} not found: {path}{detail}",
            fix=f"put the file at {path}, or declare the stem {path.with_suffix('')} to accept "
            f"any of: {_accepted_extensions(raster)}",
        )
    else:
        report.add(
            level,
            key,
            f"no {kind} found for {path} - a stem, so any of these extensions would do: "
            f"{_accepted_extensions(raster)}{detail}",
            fix=f"put the file in {path.parent} named {path.name} with one of those extensions",
        )

    for miss in near_misses(path):
        if miss.readable:
            report.add(
                WARN,
                key,
                f"{miss.path.name} is in that folder and this pipeline can read it, but the config names {path.name}",
                fix=f"rename it to {path.name}, or declare the stem {path.with_suffix('')} and let it resolve",
            )
        else:
            report.add(
                WARN,
                key,
                f"{miss.path.name} is in that folder but {miss.path.suffix} is not a format this pipeline reads",
                fix=_conversion_fix(miss.path),
            )


def _conversion_fix(source: Path) -> str:
    """The ogr2ogr command converting ``source`` to GeoPackage - only when neither path needs shell quoting.

    The name comes from the data folder and the reader is invited to paste the command: a name such as
    ``roads.x;<cmd>`` would run ``<cmd>``. Quoting differs between shells (D5: Windows users expected), so a path
    that needs any gets the advice without a command.
    """
    paths = (str(source.with_suffix(".gpkg")), str(source))
    if all(shlex.quote(p) == p for p in paths):
        return f"convert it: ogr2ogr -f GPKG {paths[0]} {paths[1]}"
    return (
        "convert it to GeoPackage, e.g. with ogr2ogr; the file name holds characters a shell would interpret, "
        "so no command is printed - rename the file first or quote it for your shell"
    )


# --------------------------------------------------------------------------- hazard spacing

#: Two hazard centroids are the same place when they agree to this many metres.
#:
#: Exact float equality would miss a re-digitised copy sitting a few decimetres away, and a
#: larger tolerance would merge genuine neighbours in a dense urban corpus. One metre is far
#: below any spacing that matters for a block size and far above the noise in a re-import.
CENTROID_ROUNDING_M = 1.0


@dataclass(frozen=True)
class CentroidSpread:
    """How far apart the hazard polygons are, and how many of them are in the same place."""

    n_polygons: int
    n_unique: int
    #: Polygons that share a rounded centroid with at least one other polygon.
    n_duplicated: int
    median_m: float | None
    p90_m: float | None
    max_m: float | None


def centroid_spread(geometries: gpd.GeoSeries) -> CentroidSpread:
    """Nearest-neighbour distances between hazard polygons, over **unique** centroids.

    Distances are computed on the whole layer - there is no sampling. Measured before that was
    decided: centroids plus the tree cost about 3 ms for 5 000 polygons and under a second for
    500 000, less than reading the layer. If that ever stops being true, measure again before
    adding a cap.

    **Duplicates are collapsed first, and that is not a tidying step.** The PLACE export carries
    repeated records until deduplication on record id lands; two records of the same ground sit
    at distance zero, and enough of them drag the 90th percentile to the floor - which would
    recommend a block size far smaller than the data supports, with nothing on screen to say
    why. The count of duplicated polygons is returned so the caller can report it.
    """
    n = len(geometries)
    if n == 0:
        return CentroidSpread(0, 0, 0, None, None, None)

    centroids = geometries.centroid
    coords = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
    rounded = np.round(coords / CENTROID_ROUNDING_M) * CENTROID_ROUNDING_M
    unique, counts = np.unique(rounded, axis=0, return_counts=True)
    n_duplicated = int(counts[counts > 1].sum())

    if len(unique) < 2:
        return CentroidSpread(n, len(unique), n_duplicated, None, None, None)

    tree = cKDTree(unique)
    # k=2: the first neighbour of a point is itself, at distance zero.
    distances = tree.query(unique, k=2)[0][:, 1]
    return CentroidSpread(
        n_polygons=n,
        n_unique=len(unique),
        n_duplicated=n_duplicated,
        median_m=float(np.median(distances)),
        p90_m=float(np.percentile(distances, 90)),
        max_m=float(distances.max()),
    )


#: Recommendations are rounded to this, and never fall below it.
#:
#: The number goes into a config and gets defended to a partner: a reader can stand behind
#: "2000 m" and cannot stand behind "1 843.7 m", and the precision would imply a confidence the
#: proxy below does not support. The floor exists because under half a kilometre a block stops
#: being a spatial control and starts being noise.
BLOCK_SIZE_STEP_M = 500.0

#: Stated wherever the recommendation appears. The number is defensible; it is not a measurement
#: of what it is standing in for, and a reader who quotes it as one will be wrong.
BLOCK_SIZE_CAVEAT = (
    "nearest-neighbour distance is a proxy for label clustering, not a measurement of spatial "
    "autocorrelation - the appropriate basis is the autocorrelation range of the features "
    "themselves (Roberts et al. 2017)"
)


@dataclass(frozen=True)
class BlockSizeAdvice:
    """A recommended ``block_size_m`` and the sentence that justifies it.

    Returned together on purpose: a caller cannot print the number without the reasoning, and
    a number without its reasoning is the thing this phase exists to stop producing.
    """

    value_m: float
    rule: str


def recommend_block_size(p90_m: float) -> BlockSizeAdvice:
    """The block size the hazard spacing implies: p90 rounded up, floored at 500 m.

    Spatially blocked cross-validation exists so that correlated neighbours cannot straddle a
    fold. A block smaller than the scale at which hazards cluster puts a polygon in one fold and
    its near neighbour in another, the model is scored on ground it effectively saw, and the
    number that comes out is too good. At the 90th percentile a block holds a hazard together
    with its nearest neighbour for nine records in ten; the median would leave half the corpus
    split, and the maximum would be set by a single outlier in empty ground.

    No upper bound is imposed. A large recommendation may leave fewer blocks than
    ``evaluation.n_splits``, which is a real tension for the reader to resolve - shrinking the
    recommendation to hide it would be answering a different question than the one asked.
    """
    step = BLOCK_SIZE_STEP_M
    value = max(step, float(np.ceil(p90_m / step) * step))
    rule = f"the 90th percentile nearest-neighbour distance is {p90_m:,.0f} m, rounded up to the next {step:,.0f} m"
    if value == step and p90_m < step:
        rule += f" and floored at {step:,.0f} m"
    return BlockSizeAdvice(value, rule)


def _empty_label_states(hazards: gpd.GeoDataFrame, column: str) -> tuple[int, int]:
    """Records whose ``label_state`` cell exists but holds nothing, split by *how* it is empty.

    Returns ``(n_null, n_blank_string)``. The split is not pedantry: the pipeline treats the
    two oppositely. A null becomes ``undeclared`` and **is** admitted as positive evidence; an
    empty string is a state of its own, matches nothing in the policy, and **is not**. Counting
    them together would put a true sentence and a false one under the same number.
    """
    if column not in hazards.columns:
        return 0, 0
    values = hazards[column]
    null = values.isna()
    blank = ~null & values.astype(str).str.strip().eq("")
    return int(null.sum()), int(blank.sum())


#: The merged layer's evidence and findings-count columns (`scripts/merge_hazards.py`). A layer of
#: plain polygons carries neither, and then there is no findings field to report on.
LABEL_EVIDENCE_COL = "label_evidence"
FINDINGS_COUNT_COL = "source_count"


def _report_blank_findings(
    report: CheckReport, hazards: gpd.GeoDataFrame, declared: pd.Series, admitted: pd.Series
) -> None:
    """How much of the exclusion is for a blank or absent findings field alone, and how much is not.

    Part 3 of the CHM decision of 2026-09-22 excludes a record whose only information is a blank
    findings field: ``unknown``, evidence ``none``, no findings value. The configured policy may
    exclude more than that, and a reader has to be able to tell the two sets apart.
    """
    if LABEL_EVIDENCE_COL not in hazards.columns or FINDINGS_COUNT_COL not in hazards.columns:
        return
    excluded = ~admitted
    blank = (
        excluded & declared.eq("unknown") & hazards[LABEL_EVIDENCE_COL].eq("none") & hazards[FINDINGS_COUNT_COL].isna()
    )
    n_excluded, n_blank = int(excluded.sum()), int(blank.sum())
    report.add(
        INFO,
        "labels",
        f"{n_blank} of the {n_excluded} record(s) excluded as positive evidence carry nothing but a "
        f"blank or absent findings field (label_state 'unknown', {LABEL_EVIDENCE_COL} 'none', no "
        f"{FINDINGS_COUNT_COL}); the other {n_excluded - n_blank} are excluded for another reason",
    )


def _state_is_admitted(declared: pd.Series, admitted: pd.Series, state: str) -> bool:
    """Whether records in ``state`` are admitted as positive evidence under the current policy."""
    rows = declared == state
    return bool(rows.any() and admitted[rows].all())


# --------------------------------------------------------------------------- probes


def _read_layer(report: CheckReport, cfg: Config, key: str, path: Path) -> gpd.GeoDataFrame | None:
    """The layer at ``path`` as the run reads it, or ``None`` after an ERROR saying why it cannot be read."""
    try:
        return io.read_vec(path, repair=False, assume_crs=cfg.declared_crs(key))
    except io.MissingCRSError as exc:
        report.add(ERROR, key, str(exc), fix=_declare_crs_fix(key))
    except (io.InputPathError, io.CRSMismatchError) as exc:  # the message names the path and what to do
        report.add(ERROR, key, str(exc))
    except Exception as exc:  # noqa: BLE001 - any reader failure is the same finding
        report.add(ERROR, key, f"unreadable ({type(exc).__name__}): {path}")
    return None


def _check_vector(report: CheckReport, cfg: Config, key: str, spec: dict[str, Any]) -> gpd.GeoDataFrame | None:
    path = cfg.path(key)
    roles = ", ".join(spec["roles"])
    if not path.exists():
        _missing_layer_findings(
            report,
            key,
            path,
            level=ERROR if spec["required"] else WARN,
            roles=roles if spec["required"] else f"optional; {roles} - its feature columns will carry no information",
            raster=False,
        )
        return None
    gdf = _read_layer(report, cfg, key, path)
    if gdf is None:
        return None

    if len(gdf) == 0:
        level = ERROR if spec["required"] else WARN
        report.add(level, key, f"contains no features: {path}")
        return gdf

    declared = " declared in paths.crs" if cfg.declared_crs(key) else ""
    report.add(INFO, key, f"{len(gdf)} feature(s), CRS {gdf.crs.to_string()}{declared}  ({roles})")
    _check_datum(report, key, gdf)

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


def _declare_crs_fix(key: str) -> str:
    return f"declare the file's CRS in the config: paths.crs: {{{key}: <EPSG code>}}"


def _check_datum(report: CheckReport, key: str, gdf: gpd.GeoDataFrame) -> None:
    """For a layer whose datum is not WGS 84: the transformation to WGS 84 PROJ will use, and how accurate it is.

    INFO with the first transformer of the group for the layer's extent; WARN when its accuracy is unknown, coarser
    than :data:`DATUM_ACCURACY_LIMIT_M`, or not the best PROJ knows (a grid it lacks). Nothing for WGS 84 layers.
    """
    layer_crs = CRS.from_user_input(gdf.crs)
    geodetic = layer_crs.geodetic_crs
    if geodetic is None or geodetic.equals(_WGS84, ignore_axis_order=True):
        return
    name = layer_crs.to_string()
    area = AreaOfInterest(*gdf.to_crs(_WGS84).total_bounds)
    group = TransformerGroup(layer_crs, _WGS84, always_xy=True, area_of_interest=area)
    fix = "where a shift of that size matters, reproject the layer with a more accurate transformation first"
    if not group.transformers:
        report.add(WARN, key, f"CRS {name} is on a datum other than WGS 84 and PROJ knows no transformation", fix=fix)
        return
    first = group.transformers[0]
    stated = "unknown" if first.accuracy < 0 else f"{first.accuracy:g} m"
    message = f"CRS {name} is on a datum other than WGS 84; to WGS 84 by {first.description!r}, accuracy {stated}"
    limit = f"{DATUM_ACCURACY_LIMIT_M:g} m"
    reasons = []
    if first.accuracy < 0:
        reasons.append(f"an unknown accuracy cannot be held to the {limit} limit")
    elif first.accuracy > DATUM_ACCURACY_LIMIT_M:
        reasons.append(f"coarser than the {limit} limit")
    if not group.best_available:
        reasons.append(f"PROJ lacks a grid for a better transformation (limit {limit})")
    if not reasons:
        report.add(INFO, key, message)
        return
    report.add(WARN, key, f"{message}: {'; '.join(reasons)}", fix=fix)


def _check_raster(report: CheckReport, cfg: Config, key: str, required: bool, expected_crs: str | None) -> None:
    """One raster as the run opens it: with ``expected_crs`` (the working CRS) its CRS must be that one."""
    path = cfg.path(key)
    if not path.exists():
        _missing_layer_findings(
            report,
            key,
            path,
            level=ERROR if required else WARN,
            roles="" if required else "optional",
            raster=True,
        )
        return
    declared = cfg.declared_crs(key)
    try:
        with io.open_raster(path, expected_crs, declared) as src:
            if src.crs is None and declared is None:  # only without a working CRS to compare against
                report.add(WARN, key, "raster has no CRS; the run refuses it unless paths.crs declares one")
            crs = src.crs.to_string() if src.crs else (f"{declared} declared in paths.crs" if declared else "none")
            report.add(
                INFO, key, f"{src.width}x{src.height} raster, {src.count} band(s), CRS {crs}, nodata {src.nodata}"
            )
            step = max(src.width // _PROBE, src.height // _PROBE, 1)
            band = src.read(1, out_shape=(max(src.height // step, 1), max(src.width // step, 1)))
            finite = np.isfinite(band)
            if src.nodata is not None:
                finite &= band != src.nodata
            if not finite.any():
                report.add(WARN, key, "every sampled pixel is nodata; this feature will be entirely NaN")
    except io.MissingCRSError as exc:
        report.add(ERROR, key, str(exc), fix=_declare_crs_fix(key))
    except io.CRSMismatchError as exc:
        report.add(ERROR, key, str(exc))
    except Exception as exc:  # noqa: BLE001
        report.add(ERROR, key, f"unreadable ({type(exc).__name__}): {path}")


def _empty_columns(cfg: Config, spec: F.FeatureSpec) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """The selected columns an absent optional input leaves empty, and the inputs responsible.

    Returns ``({column: what it will hold}, [(kind, name)])``. A missing layer's distance and value
    columns have no observed value, its nearest-hub type is the placeholder on every row; a missing
    raster's column has no observed value. Only what the config and the file system say - no stage
    is run, so a present layer whose values are all empty is not seen here.
    """
    empty: dict[str, str] = {}
    missing: list[tuple[str, str]] = []
    for layer in cfg.features.layers:
        numeric, categorical = F._layer_columns(layer)
        selected = [c for c in numeric + categorical if c in spec.columns]
        if not layer.optional or not selected or cfg.path(layer.path_key).exists():
            continue
        missing.append(("layer", layer.name))
        empty.update({c: "no observed value" for c in numeric if c in selected})
        empty.update({c: f"{F.UNKNOWN!r} on every row" for c in categorical if c in selected})
    for raster in cfg.features.rasters:
        if raster.optional and raster.name in spec.columns and not cfg.path(raster.path_key).exists():
            missing.append(("raster", raster.name))
            empty[raster.name] = "no observed value"
    return empty, missing


def _report_empty_columns(report: CheckReport, cfg: Config, spec: F.FeatureSpec) -> None:
    """One warning naming every selected column that will carry no information, if any will."""
    empty, missing = _empty_columns(cfg, spec)
    if not empty:
        return
    parts = [f"{c} ({empty[c]})" for c in spec.columns if c in empty]
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    kinds = {kind for kind, _ in missing}
    noun = kinds.pop() if len(kinds) == 1 else "input"
    names = ", ".join(repr(name) for _, name in missing)
    source = (
        f"optional {noun} {names} was not found" if len(missing) == 1 else f"optional {noun}s {names} were not found"
    )
    informative = len(spec) - len(parts)
    report.add(
        WARN,
        "config",
        f"feature set {cfg.features.feature_set!r}: {len(parts)} of {len(spec)} column(s) will carry no "
        f"information on this deployment - {listed} - because {source}; they stay in the set and reach "
        f"the model. {informative} column(s) carry information.",
        fix=f"provide the missing {noun}(s), or keep them out deliberately and read every "
        f"{cfg.features.feature_set!r} figure as measured on {informative} column(s)",
    )


# --------------------------------------------------------------------------- report


def _working_crs(report: CheckReport, cfg: Config, hazards: gpd.GeoDataFrame | None) -> str | None:
    """The working (metric) CRS the run would resolve, or ``None`` after an ERROR saying why there is none."""
    if hazards is None or len(hazards) == 0:
        report.add(ERROR, "config", "no usable hazard layer; nothing downstream can run")
        return None
    try:
        metric = crs_mod.resolve(cfg.project.crs_metric, hazards, strict=cfg.project.strict_crs)
    except Exception as exc:  # noqa: BLE001 - surface whatever resolve refused, verbatim
        report.add(ERROR, "config", f"cannot resolve a metric CRS: {exc}")
        return None
    report.add(INFO, "config", f"working (metric) CRS resolves to {metric}")
    return metric


def _report_grid_cap(report: CheckReport, cfg: Config, area: Any) -> None:
    """An ERROR where `predict` would refuse the grid over the boundary's bounds (D11): `heatmap.grid_cell_count`."""
    step, cap = cfg.predict.grid_resolution_m, cfg.predict.max_grid_cells
    try:
        heatmap.grid_cell_count(area.bounds, step, max_cells=cap)
    except ValueError as exc:
        report.add(ERROR, "boundary", str(exc))


class _Labels(NamedTuple):
    """The usable hazard polygons and what the label policy makes of them; computed once, read by each label check."""

    usable: gpd.GeoDataFrame
    declared: pd.Series
    admitted: pd.Series
    sources: gpd.GeoDataFrame
    states: dict[str, int]


def check_config(cfg: Config) -> CheckReport:
    """Validate every input a run of ``cfg`` would open, without running a stage.

    The stages run in a fixed order and add their findings in that order; a stage that leaves the next nothing to
    work on ends the check: no working CRS, no hazard polygon with area, no polygon admitted as positive evidence.
    """
    report = CheckReport()
    report.add(INFO, "config", f"workspace root {cfg.root}")

    frames = _check_vectors(report, cfg)
    hazards, boundary = frames.get("hazards"), frames.get("boundary")
    metric = _working_crs(report, cfg, hazards)
    _check_rasters(report, cfg, metric)
    if metric is None:
        return report

    usable = _usable_hazards(report, hazards, metric)
    if usable is None:
        return report
    _check_hazard_provenance(report, hazards)
    if boundary is not None and len(boundary):
        _check_boundary(report, cfg, boundary, usable, metric)
    _check_feature_columns(report, cfg)

    sources = _check_labels(report, cfg, usable)
    if sources is None:
        return report
    _check_sampling(report, cfg, sources)
    spread = _check_hazard_spacing(report, sources)
    _check_block_size(report, cfg, sources, spread)
    return report


def _check_vectors(report: CheckReport, cfg: Config) -> dict[str, gpd.GeoDataFrame | None]:
    """Every declared vector layer, in declaration order: its frame, or ``None`` after the findings say why."""
    declared = _declared_layers(cfg)
    return {key: _check_vector(report, cfg, key, spec) for key, spec in declared.items()}


def _check_rasters(report: CheckReport, cfg: Config, metric: str | None) -> None:
    """Every configured raster, checked against the working CRS ``metric`` (``None`` when it did not resolve)."""
    for raster in cfg.features.rasters:  # after the working CRS, which each raster's CRS must equal
        _check_raster(report, cfg, raster.path_key, required=not raster.optional, expected_crs=metric)


def _usable_hazards(report: CheckReport, hazards: gpd.GeoDataFrame, metric: str) -> gpd.GeoDataFrame | None:
    """The hazard polygons with positive area in the working CRS, or ``None`` after an ERROR when there is none."""
    hazards_m = hazards.to_crs(metric)
    hazards_m = io.repair_geometries(hazards_m, label="hazards")
    usable = hazards_m[hazards_m.geometry.area > 0] if len(hazards_m) else hazards_m
    if len(usable) == 0:
        report.add(ERROR, "hazards", "no hazard polygon has positive area; no positive can be sampled")
        return None
    if len(usable) < len(hazards):
        report.add(WARN, "hazards", f"{len(hazards) - len(usable)} hazard(s) have no area and will be skipped")
    return usable


def _check_hazard_provenance(report: CheckReport, hazards: gpd.GeoDataFrame) -> None:
    """Whether the hazard layer declares itself real or synthetic, so the generator never overwrites real data."""
    if prov.PROVENANCE_FIELD not in hazards.columns:
        report.add(
            WARN,
            "hazards",
            f"no {prov.PROVENANCE_FIELD!r} column; add one set to 'real' or 'synthetic' so the "
            "generator refuses to overwrite this layer",
        )
    else:
        values = hazards[prov.PROVENANCE_FIELD].tolist()
        report.add(INFO, "hazards", f"{prov.PROVENANCE_FIELD}={'real' if prov.declares_real(values) else 'synthetic'}")


def _check_boundary(
    report: CheckReport, cfg: Config, boundary: gpd.GeoDataFrame, usable: gpd.GeoDataFrame, metric: str
) -> None:
    """Cross-layer: do the hazards fall inside the boundary, and how large is the prediction grid over it."""
    boundary_m = boundary.to_crs(metric)
    area = io.repair_geometries(boundary_m, label="boundary").geometry.union_all()
    hit = int(usable.geometry.intersects(area).sum())
    if hit == 0:
        report.add(
            ERROR,
            "boundary",
            "no hazard polygon intersects the boundary. Nothing crashes, but positives would "
            "be drawn inside the hazards and negatives inside the boundary, so the model "
            "would separate two regions rather than two conditions. Check the CRS and extent "
            "of both layers.",
        )
    elif hit < len(usable):
        report.add(WARN, "boundary", f"only {hit}/{len(usable)} hazard(s) intersect the boundary")
    cells = area.area / (cfg.predict.grid_resolution_m**2)
    report.add(
        INFO,
        "boundary",
        f"prediction grid will be roughly {int(cells):,} cells at {cfg.predict.grid_resolution_m:g} m",
    )
    if cells > 5_000_000:
        report.add(WARN, "boundary", "that grid is very large; consider a coarser predict.grid_resolution_m")
    _report_grid_cap(report, cfg, area)


def _check_feature_columns(report: CheckReport, cfg: Config) -> None:
    """What the run implies: the configured feature set, its columns that carry no information, the models."""
    spec = F.feature_spec(cfg, cfg.features.feature_set)
    report.add(INFO, "config", f"feature set {cfg.features.feature_set!r}: {len(spec)} column(s) -> {spec.columns}")
    _report_empty_columns(report, cfg, spec)
    report.add(INFO, "config", f"models enabled: {cfg.models.enabled}")


def _check_labels(report: CheckReport, cfg: Config, usable: gpd.GeoDataFrame) -> gpd.GeoDataFrame | None:
    """Label semantics: the polygons the policy admits as positive evidence, or ``None`` after an ERROR if none."""
    from landrelease import sampling as S

    declared = S.hazard_label_states(usable)
    admitted = S.positive_source_mask(usable, cfg.sampling.positive_label_states)
    sources = usable[admitted]
    states = declared.value_counts().to_dict()
    #: Where a reader goes to see or change what counts as positive evidence. Every finding
    #: below points here rather than recommending a value: the policy is CHM's decision with
    #: FSD/DMA, and `check` reports what the configured one does, not what it should be.
    policy_pointer = (
        f"the policy lives in sampling.positive_label_states (currently "
        f"{list(cfg.sampling.positive_label_states)}); see docs/assumptions.md for what each "
        f"state means"
    )

    if S.LABEL_STATE_COL not in usable.columns:
        # The whole layer says nothing. Distinct from a column that exists and is blank on some
        # records - see below - because the two are treated differently when positives are drawn.
        report.add(
            WARN,
            "labels",
            f"the hazard layer has no {S.LABEL_STATE_COL!r} column, so nothing is known about "
            f"what each record established. All {len(usable)} polygon(s) are admitted as "
            f"positive evidence today.",
            fix=policy_pointer,
        )
    else:
        _report_label_states(report, cfg, _Labels(usable, declared, admitted, sources, states), policy_pointer)
    if len(sources) == 0:
        report.add(
            ERROR,
            "labels",
            f"no hazard polygon is admitted as positive evidence: the layer declares "
            f"{sorted(states)} and positive_label_states admits "
            f"{list(cfg.sampling.positive_label_states)}",
        )
        return None
    return sources


def _report_label_states(report: CheckReport, cfg: Config, labels: _Labels, policy_pointer: str) -> None:
    """The declared label states, what the policy admits, blank findings, empty states and the evidenced share."""
    from landrelease import sampling as S

    usable, declared, admitted, sources, states = labels
    report.add(
        INFO,
        "labels",
        f"{S.LABEL_STATE_COL} on {len(usable)} hazard polygon(s): "
        + ", ".join(
            f"{state or '(blank)'} {count} "
            f"({'admitted' if _state_is_admitted(declared, admitted, state) else 'excluded'})"
            for state, count in sorted(states.items())
        )
        + " - admitted or excluded as positive evidence under the configured policy",
    )
    report.add(
        INFO,
        "labels",
        f"positive_label_states={list(cfg.sampling.positive_label_states)} admits "
        f"{len(sources)}/{len(usable)} polygon(s) as positive evidence today",
    )
    _report_blank_findings(report, usable, declared, admitted)
    _report_empty_label_states(report, usable, policy_pointer)
    _report_evidenced_share(report, labels)


def _report_empty_label_states(report: CheckReport, usable: gpd.GeoDataFrame, policy_pointer: str) -> None:
    """A WARN for records whose label state is null or an empty string: the policy treats the two differently."""
    from landrelease import sampling as S

    n_null, n_blank = _empty_label_states(usable, S.LABEL_STATE_COL)
    if n_null or n_blank:
        parts = []
        if n_null:
            parts.append(
                f"{n_null} record(s) leave {S.LABEL_STATE_COL!r} null, which reads as "
                f"{S.STATE_UNDECLARED!r} and is admitted as positive evidence today"
            )
        if n_blank:
            parts.append(
                f"{n_blank} record(s) carry an empty string, which matches no state in the policy and is excluded today"
            )
        report.add(
            WARN,
            "labels",
            "; ".join(parts) + f". Neither is the same as the whole layer having no {S.LABEL_STATE_COL!r} "
            f"column, in which case every record is admitted.",
            fix=policy_pointer,
        )


def _report_evidenced_share(report: CheckReport, labels: _Labels) -> None:
    """A WARN when fewer than half the admitted polygons record evidenced contamination rather than worked area."""
    evidenced = int((labels.declared[labels.admitted] == "positive").sum())
    if len(labels.sources) and evidenced / len(labels.sources) < 0.5:
        report.add(
            WARN,
            "labels",
            f"{evidenced} of the {len(labels.sources)} admitted polygon(s) record evidenced "
            f"contamination; the rest attest that an area was worked, not what was found. "
            f"A model trained on them is substantially learning where survey happened.",
            fix="state this alongside any metric produced from this data (mission principle 2)",
        )


def _check_sampling(report: CheckReport, cfg: Config, sources: gpd.GeoDataFrame) -> None:
    """How many rows sampling would draw from the admitted polygons, and a WARN when the positives are very few."""
    per = cfg.sampling.positives_per_polygon
    positives = len(sources) * per
    total = positives * (1 + cfg.sampling.negatives_per_positive)
    report.add(INFO, "sampling", f"~{positives} positive(s) and ~{total} row(s) total from {len(sources)} polygon(s)")
    if positives < 50:
        report.add(WARN, "sampling", f"~{positives} positives is very few; treat every metric as indicative")


def _check_hazard_spacing(report: CheckReport, sources: gpd.GeoDataFrame) -> CentroidSpread:
    """Duplicate centroids and the nearest-neighbour spacing of the admitted polygons; the spread is returned."""
    spread = centroid_spread(sources.geometry)
    if spread.n_duplicated:
        report.add(
            WARN,
            "hazards",
            f"{spread.n_duplicated} of {spread.n_polygons} hazard polygon(s) share a centroid "
            f"with another (identical to within {CENTROID_ROUNDING_M:g} m) - possible duplicate "
            f"records. Spacing below is measured on the {spread.n_unique} distinct location(s).",
            fix="deduplication on record id is a later step; until then, read the spacing as being over "
            "distinct locations rather than over records",
        )
    if spread.median_m is not None:
        report.add(
            INFO,
            "evaluation",
            f"hazard spacing over {spread.n_unique} distinct location(s): nearest neighbour "
            f"{spread.median_m:,.0f} m median, {spread.p90_m:,.0f} m at the 90th percentile, "
            f"{spread.max_m:,.0f} m at most",
        )
    else:
        report.add(
            INFO,
            "evaluation",
            f"hazard spacing cannot be measured: {spread.n_unique} distinct location(s) - "
            f"a nearest neighbour needs two",
        )
    return spread


def _check_block_size(report: CheckReport, cfg: Config, sources: gpd.GeoDataFrame, spread: CentroidSpread) -> None:
    """The configured block size against the hazard spacing: blocks spanned, the advised size, the fold cap."""
    centroids = sources.geometry.centroid
    blocks = len(np.unique(E.spatial_block_labels(centroids.x, centroids.y, cfg.evaluation.block_size_m)))
    report.add(
        INFO,
        "evaluation",
        f"hazard polygons fall in {blocks} block(s) of {cfg.evaluation.block_size_m:g} m; "
        f"sampled points will span at least that many",
    )

    if spread.p90_m is not None:
        advice = recommend_block_size(spread.p90_m)
        would_yield = len(np.unique(E.spatial_block_labels(centroids.x, centroids.y, advice.value_m)))
        report.add(
            INFO,
            "evaluation",
            f"recommended evaluation.block_size_m {advice.value_m:,.0f} m - {advice.rule}; "
            f"your config says {cfg.evaluation.block_size_m:g} m. At {advice.value_m:,.0f} m "
            f"these hazards fall in {would_yield} block(s), against evaluation.n_splits "
            f"{cfg.evaluation.n_splits}. Read it as a starting point: {BLOCK_SIZE_CAVEAT}.",
            fix=(
                f"set evaluation.block_size_m: {advice.value_m:g}, or keep "
                f"{cfg.evaluation.block_size_m:g} deliberately and record why"
                if advice.value_m != cfg.evaluation.block_size_m
                else None
            ),
        )
    if blocks < cfg.evaluation.n_splits:
        report.add(
            WARN,
            "evaluation",
            f"fewer indicative blocks ({blocks}) than evaluation.n_splits ({cfg.evaluation.n_splits}); "
            "cross-validation caps the fold count at the number of blocks",
        )


def check_paths(cfg: Config) -> CheckReport:
    """Backwards-friendly alias for :func:`check_config`."""
    return check_config(cfg)

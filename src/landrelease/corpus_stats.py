# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Descriptive statistics for the FSD/DMA completion-report corpus.

Pure functions over the parser's output (``completion_reports.geojson`` and its
quarantine companion). Nothing here trains, imputes, tunes or filters silently: every
function that drops records returns the count it dropped, and every categorical summary
returns the raw strings it could not classify.

The module is deliberately free of plotting. ``notebooks/01_corpus_overview.ipynb`` imports
these functions and only draws.

Three conventions matter throughout:

* ``0`` and ``NULL`` are never conflated. A record with ``itemsFoundTotal == 0`` is a
  cleared area where nothing was found; a record with ``NULL`` is one where nothing was
  *parsed*. They are different evidence and are counted separately.
* Only reports whose IMSMA field 3.2 says ``complete`` are evidence of anything. Suspended
  and cancelled reports describe an interrupted task, not a cleared area.
* Distances are computed in a projected metric CRS (see :mod:`landrelease.crs`), never in
  degrees.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- constants

#: Split between building-scale and area-scale records (m^2). Records below this are
#: individual structures cleared room by room; above it they are open ground.
BUILDING_SCALE_M2 = 1000.0

#: IMSMA v22 field 3.2. Only ``complete`` is evidence; the others mean the task stopped.
REPORT_STATUS_FIELD = "3.2 reportStatus"
EVIDENTIAL_STATUS = "complete"

_ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


# --------------------------------------------------------------------------- loading


@dataclass(frozen=True)
class CorpusLoad:
    """A loaded corpus plus the counts of everything that happened while loading."""

    records: pd.DataFrame
    n_features_read: int
    n_without_geometry: int
    source_files: Dict[str, int]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.records)


def read_geojson(path: str | Path) -> List[dict]:
    """Return the raw feature list of a GeoJSON file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(payload.get("features") or [])


def features_to_frame(features: Sequence[dict]) -> pd.DataFrame:
    """Flatten GeoJSON features into a frame, keeping geometry as a ring coordinate list.

    ``findings`` and ``checkboxSelected`` stay as nested objects; the functions below read
    them directly rather than exploding them, so no record is duplicated by a join.
    """
    rows = []
    for feature in features:
        props = dict(feature.get("properties") or {})
        geometry = feature.get("geometry")
        props["_ring"] = (geometry or {}).get("coordinates", [None])[0] if geometry else None
        props["_geometry_type"] = (geometry or {}).get("type") if geometry else None
        rows.append(props)
    return pd.DataFrame(rows)


def load_corpus(clean_path: str | Path, quarantine_path: Optional[str | Path] = None) -> CorpusLoad:
    """Load the passed records, optionally concatenating the quarantined ones.

    Quarantined records are included with their ``validationStatus`` intact so that the
    corpus can be characterised as a whole; filtering to ``pass``/``warn`` is a separate,
    explicit step (:func:`filter_by_status`).
    """
    sources: Dict[str, int] = {}
    features = read_geojson(clean_path)
    sources[str(clean_path)] = len(features)
    if quarantine_path is not None and Path(quarantine_path).exists():
        quarantined = read_geojson(quarantine_path)
        sources[str(quarantine_path)] = len(quarantined)
        features = features + quarantined

    frame = features_to_frame(features)
    n_without_geometry = int(frame["_ring"].isna().sum()) if "_ring" in frame else len(frame)
    return CorpusLoad(
        records=frame,
        n_features_read=len(features),
        n_without_geometry=n_without_geometry,
        source_files=sources,
    )


def filter_by_status(frame: pd.DataFrame, keep: Sequence[str] = ("pass", "warn")) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Keep only the given validation statuses, reporting what was removed and why."""
    counts = value_counts_with_null(frame, "validationStatus")
    kept = frame[frame["validationStatus"].isin(list(keep))]
    return kept.reset_index(drop=True), {"before": len(frame), "after": len(kept), "by_status": counts}


# --------------------------------------------------------------------------- generic helpers


def value_counts_with_null(frame: pd.DataFrame, column: str) -> Dict[str, int]:
    """Frequency table that keeps NULL as its own visible category."""
    if column not in frame.columns:
        return {}
    series = frame[column]
    counts = {str(k): int(v) for k, v in series.value_counts(dropna=True).items()}
    n_null = int(series.isna().sum())
    if n_null:
        counts["<NULL>"] = n_null
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def flag_frequency(frame: pd.DataFrame, column: str = "validationFlags", strip_detail: bool = True) -> Dict[str, int]:
    """Frequency of validation flags, sorted by count.

    Flags carry their offending values after a colon (``area_mismatch:computed=...``).
    ``strip_detail`` groups by the flag name so the table shows failure *modes*; set it
    False to see every distinct instance.
    """
    counter: Counter = Counter()
    if column not in frame.columns:
        return {}
    for flags in frame[column]:
        for flag in flags or []:
            counter[str(flag).split(":", 1)[0] if strip_detail else str(flag)] += 1
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def records_with_flag(frame: pd.DataFrame, flag_prefix: str, column: str = "validationFlags") -> pd.DataFrame:
    """Records carrying a flag with the given prefix."""
    mask = frame[column].apply(lambda flags: any(str(f).startswith(flag_prefix) for f in (flags or [])))
    return frame[mask]


def contains_arabic(text: Any) -> bool:
    """True if the string carries any Arabic-script codepoint."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return False
    return any(any(lo <= ord(ch) <= hi for lo, hi in _ARABIC_RANGES) for ch in str(text))


# --------------------------------------------------------------------------- labels


def label_counts(frame: pd.DataFrame, column: str = "itemsFoundTotal") -> Dict[str, int]:
    """Split records into ``zero`` / ``positive`` / ``null`` - three distinct states.

    A zero means the report was parsed and recorded no items. A null means the field could
    not be read at all. Treating the second as the first invents negative evidence.
    """
    if column not in frame.columns:
        return {"zero": 0, "positive": 0, "null": len(frame)}
    series = pd.to_numeric(frame[column], errors="coerce")
    unparseable = int(series.isna().sum() - frame[column].isna().sum())
    return {
        "zero": int((series == 0).sum()),
        "positive": int((series > 0).sum()),
        "negative": int((series < 0).sum()),
        "null": int(frame[column].isna().sum()),
        "non_numeric": unparseable,
        "total": len(frame),
    }


def report_status(frame: pd.DataFrame, column: str = "checkboxSelected") -> pd.Series:
    """IMSMA field 3.2 per record, or NaN where no checkbox was captured."""

    def extract(selected: Any) -> Optional[str]:
        if not isinstance(selected, dict):
            return None
        for entry in selected.values():
            if isinstance(entry, dict) and entry.get("field") == REPORT_STATUS_FIELD:
                return entry.get("value")
        return None

    if column not in frame.columns:
        return pd.Series([None] * len(frame), index=frame.index, dtype=object)
    return frame[column].apply(extract)


def report_status_distribution(frame: pd.DataFrame) -> Dict[str, int]:
    """Distribution of field 3.2, with unknown (uncaptured) counted explicitly."""
    status = report_status(frame)
    counts = {str(k): int(v) for k, v in status.value_counts(dropna=True).items()}
    counts["<unknown>"] = int(status.isna().sum())
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def evidential_subset(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Records whose report status is ``complete`` - the only ones that carry evidence."""
    status = report_status(frame)
    kept = frame[status == EVIDENTIAL_STATUS]
    return kept.reset_index(drop=True), {
        "before": len(frame),
        "after": len(kept),
        "excluded_not_complete": int(((status.notna()) & (status != EVIDENTIAL_STATUS)).sum()),
        "excluded_unknown_status": int(status.isna().sum()),
    }


# --------------------------------------------------------------------------- hazard class

# Vocabulary copied verbatim from the merge script of CHM's internal pilot repository (FSD iedType
# harmonisation) so this module stays reproducible without reaching outside the repo. Any
# change there must be mirrored here; test_corpus_stats.py pins the mapping.
_FSD_IED = {
    "ied", "plastic jug", "pj", "p.j",
    "metal platter", "metal platter charge",
    "speed bump", "speed",
    "impr m", "improvised mine", "improvised min", "mprovised min",
    "mpc", "mcp", "pmc",
}

_FSD_UXO = {
    "uxo", "uxo improvised",
    "fuze", "fuze mortar82m", "fuze mortar 82",
    "rpg7", "uxo rpg 7", "pg",
    "shell",
    "mortar illum 60m", "mortar 82m", "mortar 120mm", "mortar 82",
    "mortar 60mm", "120mm mortar rounds", "20mm mortar rounds",
    "mortar82", "mortarr 100m illum",
    "rocet 107m", "rocet", "s5 rocket", "uxo-rocket",
    "og7 projected", "14.5 mm round", "hand garend",
}

HAZARD_CLASSES = ("IED", "UXO", "Mine", "IED/UXO", "Other")


# Copied together with the vocabulary above; see the origin note on `_FSD_IED`.
def _normalize(raw: Any) -> Optional[str]:
    """Strip, lowercase, collapse whitespace including non-breaking spaces."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    return " ".join(str(raw).replace("\xa0", " ").lower().split())


def harmonize_fsd(raw: Any) -> str:
    """Map a raw finding type to the shared vocabulary (IED / UXO / Mine / IED/UXO / Other)."""
    v = _normalize(raw)
    if v is None:
        return "Other"
    # Kept byte-identical to the pilot's merge script; do not "simplify" into a
    # tuple startswith, or the two implementations can silently drift apart.
    if v.startswith("ied uxo") or v.startswith("uxo ied") or "ied-uxo" in v:  # noqa: PIE810
        return "IED/UXO"
    if v in _FSD_IED:
        return "IED"
    if v in _FSD_UXO:
        return "UXO"
    if v.startswith("vs") or "at mine" in v or "atmine" in v:
        return "Mine"
    return "Other"


def iter_finding_types(frame: pd.DataFrame, column: str = "findings"):
    """Yield ``(record_index, raw_type)`` for every finding in the corpus."""
    if column not in frame.columns:
        return
    for idx, findings in frame[column].items():
        for finding in findings or []:
            yield idx, (finding or {}).get("type")


def finding_type_frequency(frame: pd.DataFrame) -> Dict[str, int]:
    """Frequency of every raw finding-type string, NULLs included."""
    counter: Counter = Counter()
    for _, raw in iter_finding_types(frame):
        counter["<NULL>" if raw is None else str(raw)] += 1
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def unmapped_finding_types(frame: pd.DataFrame) -> Dict[str, int]:
    """Every raw string that falls through the vocabulary to ``Other``, with its count.

    This is the audit trail for the harmonisation: anything appearing here is contamination
    whose class the vocabulary does not know, not contamination that is genuinely 'other'.
    """
    counter: Counter = Counter()
    for _, raw in iter_finding_types(frame):
        if harmonize_fsd(raw) == "Other":
            counter["<NULL>" if raw is None else str(raw)] += 1
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def arabic_finding_types(frame: pd.DataFrame) -> Dict[str, int]:
    """Raw finding types containing Arabic script, which the vocabulary cannot cover."""
    counter: Counter = Counter()
    for _, raw in iter_finding_types(frame):
        if contains_arabic(raw):
            counter[str(raw)] += 1
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def record_hazard_class(findings: Any) -> str:
    """Class of one record: its findings' classes, or ``mixed`` when they disagree.

    ``none`` marks a record with no findings at all, which is not the same as ``Other``.
    """
    if findings is None or isinstance(findings, float):  # NaN from a geo/parquet reader
        return "none"
    classes = {harmonize_fsd((f or {}).get("type")) for f in (findings or [])}
    if not classes:
        return "none"
    if classes == {"Other"}:
        return "Other"
    substantive = classes - {"Other"}
    if len(substantive) == 1:
        return substantive.pop()
    return "mixed"


def hazard_class_mix(frame: pd.DataFrame, column: str = "findings") -> Dict[str, int]:
    """Per-record hazard class over the whole corpus."""
    if column not in frame.columns:
        return {}
    classes = frame[column].apply(record_hazard_class)
    return dict(sorted(({str(k): int(v) for k, v in classes.value_counts().items()}).items(), key=lambda kv: (-kv[1], kv[0])))


def hazard_class_by_governorate(frame: pd.DataFrame, column: str = "findings") -> pd.DataFrame:
    """Cross-tabulation of hazard class against governorate, NULL governorate included."""
    classes = frame[column].apply(record_hazard_class)
    governorate = frame["governorate"].fillna("<NULL>") if "governorate" in frame.columns else pd.Series("<NULL>", index=frame.index)
    return pd.crosstab(governorate, classes)


# --------------------------------------------------------------------------- geometry


def area_check_residual_ratio(frame: pd.DataFrame) -> pd.Series:
    """``areaResidual / areaComputed`` for the independently-checked subset.

    Only meaningful where the reported area came from a different source than the geometry,
    which is what ``areaCheckType == 'independent'`` records.
    """
    subset = frame[frame.get("areaCheckType") == "independent"] if "areaCheckType" in frame.columns else frame.iloc[0:0]
    residual = pd.to_numeric(subset.get("areaResidual"), errors="coerce")
    computed = pd.to_numeric(subset.get("areaComputed"), errors="coerce")
    return (residual / computed).replace([np.inf, -np.inf], np.nan).dropna()


def describe_numeric(values: Sequence[float], percentiles: Sequence[float] = (50, 90)) -> Dict[str, float]:
    """min / percentiles / max plus the counts behind them."""
    array = pd.to_numeric(pd.Series(list(values)), errors="coerce")
    finite = array.dropna()
    out: Dict[str, float] = {"n": len(finite), "n_null": int(len(array) - len(finite))}
    if len(finite) == 0:
        return out
    out["min"] = float(finite.min())
    for p in percentiles:
        out[f"p{int(p)}"] = float(np.percentile(finite, p))
    out["max"] = float(finite.max())
    out["mean"] = float(finite.mean())
    return out


def area_distribution(frame: pd.DataFrame, column: str = "areaComputed", split_m2: float = BUILDING_SCALE_M2) -> Dict[str, Any]:
    """Cleared-area distribution, reported overall and split at ``split_m2``.

    Building-scale records (a cleared house) and area-scale records (open ground) are
    different objects; a single median over both describes neither.
    """
    values = pd.to_numeric(frame.get(column), errors="coerce") if column in frame.columns else pd.Series(dtype=float)
    finite = values.dropna()
    building = finite[finite < split_m2]
    area_scale = finite[finite >= split_m2]
    return {
        "split_m2": split_m2,
        "overall": describe_numeric(finite),
        "building_scale": describe_numeric(building),
        "area_scale": describe_numeric(area_scale),
        "n_null": int(values.isna().sum()),
        "n_zero": int((finite == 0).sum()),
    }


# --------------------------------------------------------------------------- spatial


def ring_centroid(ring: Any) -> Optional[Tuple[float, float]]:
    """Centroid of a GeoJSON ring in lon/lat, or None when there is no usable ring."""
    if not ring or not isinstance(ring, (list, tuple)) or len(ring) < 3:
        return None
    coords = np.asarray([c[:2] for c in ring if c is not None], dtype="float64")
    if len(coords) < 3:
        return None
    if np.allclose(coords[0], coords[-1]) and len(coords) > 3:
        coords = coords[:-1]
    return float(coords[:, 0].mean()), float(coords[:, 1].mean())


def centroids_lonlat(frame: pd.DataFrame, column: str = "_ring") -> Tuple[np.ndarray, np.ndarray]:
    """``(coords, row_positions)`` for records with a usable ring.

    The second return value is the positional index of each retained row, so callers can
    line coordinates back up with labels without a silent reindex.
    """
    coords: List[Tuple[float, float]] = []
    keep: List[int] = []
    for position, (_, ring) in enumerate(frame[column].items()):
        centroid = ring_centroid(ring)
        if centroid is not None:
            coords.append(centroid)
            keep.append(position)
    return np.asarray(coords, dtype="float64").reshape(-1, 2), np.asarray(keep, dtype=int)


def to_metric(coords_lonlat: np.ndarray, crs: Optional[str] = None) -> Tuple[np.ndarray, str]:
    """Project lon/lat centroids into a metric CRS. Distances in degrees are meaningless."""
    import geopandas as gpd

    from landrelease import crs as crs_mod

    if len(coords_lonlat) == 0:
        return np.zeros((0, 2)), crs or "EPSG:4326"
    points = gpd.GeoSeries(gpd.points_from_xy(coords_lonlat[:, 0], coords_lonlat[:, 1]), crs="EPSG:4326")
    target = crs or crs_mod.utm_crs_for(gpd.GeoDataFrame(geometry=points))
    projected = points.to_crs(target)
    return np.column_stack([projected.x.to_numpy(), projected.y.to_numpy()]), str(target)


def nearest_neighbour_distances(coords_m: np.ndarray) -> np.ndarray:
    """Distance from each point to its nearest *other* point, in metres.

    Exact duplicates give a distance of zero and are kept: they are a real property of the
    corpus and the thing that decides whether spatial CV blocks can be small.
    """
    from scipy.spatial import cKDTree

    if len(coords_m) < 2:
        return np.zeros(0)
    distances, _ = cKDTree(coords_m).query(coords_m, k=2)
    return np.asarray(distances)[:, 1]


def duplicate_coordinate_stats(coords_m: np.ndarray, decimals: int = 3) -> Dict[str, Any]:
    """Exactly-coincident centroids and the size of the largest coincident cluster."""
    if len(coords_m) == 0:
        return {"n_points": 0, "n_duplicated_points": 0, "n_duplicate_groups": 0, "largest_cluster": 0}
    keys = [tuple(np.round(c, decimals)) for c in coords_m]
    counter = Counter(keys)
    repeated = {k: v for k, v in counter.items() if v > 1}
    return {
        "n_points": len(coords_m),
        "n_distinct_locations": len(counter),
        "n_duplicate_groups": len(repeated),
        "n_duplicated_points": int(sum(repeated.values())),
        "largest_cluster": int(max(repeated.values())) if repeated else 1,
        "cluster_size_histogram": dict(sorted(Counter(repeated.values()).items())),
    }


def empirical_variogram(
    coords_m: np.ndarray,
    values: Sequence[float],
    bin_edges: Optional[Sequence[float]] = None,
    max_pairs: int = 4_000_000,
) -> pd.DataFrame:
    """Empirical semivariogram of a (binary) label over distance.

    For a binary label ``(z_i - z_j)**2`` is 1 exactly when the two labels disagree, so
    ``gamma(h) = 0.5 * P(labels differ at lag h)`` and the sill sits at ``p*(1-p)`` for
    spatially independent labels. Returns one row per lag bin with its pair count, because
    a variogram computed from a handful of pairs per bin is not interpretable and the
    caller must be able to see that.
    """
    values = np.asarray(values, dtype="float64")
    n = len(coords_m)
    if n != len(values):
        raise ValueError(f"coords ({n}) and values ({len(values)}) disagree")
    if n < 2:
        return pd.DataFrame(columns=["lag_lower_m", "lag_upper_m", "lag_center_m", "n_pairs", "semivariance"])

    if n * (n - 1) // 2 > max_pairs:
        raise ValueError(f"{n * (n - 1) // 2} pairs exceeds max_pairs={max_pairs}; subsample first")

    iu = np.triu_indices(n, k=1)
    separation = np.hypot(
        coords_m[iu[0], 0] - coords_m[iu[1], 0],
        coords_m[iu[0], 1] - coords_m[iu[1], 1],
    )
    squared_difference = (values[iu[0]] - values[iu[1]]) ** 2

    if bin_edges is None:
        upper = np.percentile(separation, 50) if separation.size else 1.0  # half the max lag
        bin_edges = np.linspace(0.0, max(upper, 1.0), 16)
    bin_edges = np.asarray(bin_edges, dtype="float64")

    rows = []
    for lower, upper in pairwise(bin_edges):
        mask = (separation >= lower) & (separation < upper)
        n_pairs = int(mask.sum())
        rows.append(
            {
                "lag_lower_m": float(lower),
                "lag_upper_m": float(upper),
                "lag_center_m": float((lower + upper) / 2),
                "n_pairs": n_pairs,
                "semivariance": float(0.5 * squared_difference[mask].mean()) if n_pairs else np.nan,
            }
        )
    return pd.DataFrame(rows)


def variogram_sill(values: Sequence[float]) -> float:
    """Sill expected under spatial independence: ``p * (1 - p)`` for a binary label."""
    values = np.asarray(values, dtype="float64")
    p = float(np.mean(values)) if len(values) else 0.0
    return p * (1.0 - p)


def estimate_variogram_range(
    variogram: pd.DataFrame,
    sill: float,
    min_pairs: int = 30,
    reach: float = 0.95,
) -> Dict[str, Any]:
    """Estimate the range, or explain why the data does not support one.

    A range is only reported when enough bins carry ``min_pairs`` pairs, the near-zero lag
    sits meaningfully below the sill, and the curve actually reaches ``reach * sill``.
    Otherwise the reason is returned instead of a fitted number, because a range fitted to
    an unresolved variogram is worse than no range at all.
    """
    usable = variogram[(variogram["n_pairs"] >= min_pairs) & variogram["semivariance"].notna()]
    result: Dict[str, Any] = {
        "sill": float(sill),
        "n_bins_total": len(variogram),
        "n_bins_usable": len(usable),
        "min_pairs": min_pairs,
    }
    if len(usable) < 3:
        result["range_m"] = None
        result["reason"] = f"only {len(usable)} lag bin(s) carry >= {min_pairs} pairs; the variogram is unresolved"
        return result
    if sill <= 0:
        result["range_m"] = None
        result["reason"] = "label has no variance (single class); a variogram is undefined"
        return result

    first = float(usable.iloc[0]["semivariance"])
    result["nugget_estimate"] = first
    if first >= reach * sill:
        result["range_m"] = None
        result["reason"] = (
            f"semivariance at the shortest resolved lag ({first:.4f}) already reaches "
            f"{reach:.0%} of the sill ({sill:.4f}): no spatial structure is resolvable at this sampling density"
        )
        return result

    reached = usable[usable["semivariance"] >= reach * sill]
    if reached.empty:
        result["range_m"] = None
        result["reason"] = (
            f"semivariance never reaches {reach:.0%} of the sill within the observed lags "
            f"(max {float(usable['semivariance'].max()):.4f} vs sill {sill:.4f}); range exceeds the corpus extent"
        )
        return result
    result["range_m"] = float(reached.iloc[0]["lag_center_m"])
    result["reason"] = "first lag bin whose semivariance reaches the independence sill"
    return result


# --------------------------------------------------------------------------- temporal


def parse_dates(frame: pd.DataFrame, column: str = "date") -> pd.Series:
    """Parse the date column to datetimes without inventing values for unparseable ones."""
    if column not in frame.columns:
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    return pd.to_datetime(frame[column], errors="coerce", format="mixed")


def temporal_distribution(frame: pd.DataFrame, column: str = "date") -> Dict[str, Any]:
    """Date range and per-year counts, with unparseable/missing dates counted separately."""
    dates = parse_dates(frame, column)
    valid = dates.dropna()
    per_year = {int(y): int(c) for y, c in valid.dt.year.value_counts().sort_index().items()}
    return {
        "n_records": len(frame),
        "n_dated": len(valid),
        "n_undated": int(dates.isna().sum()),
        "min_date": str(valid.min().date()) if len(valid) else None,
        "max_date": str(valid.max().date()) if len(valid) else None,
        "per_year": per_year,
    }


def temporal_split_feasibility(frame: pd.DataFrame, column: str = "date", min_test: int = 30) -> Dict[str, Any]:
    """Whether a pre/post temporal split leaves a usable test set at any cut point.

    Reports the best available cut (the one maximising the smaller side) rather than
    asserting a split is possible; ``feasible`` is False when no cut clears ``min_test``.
    """
    dates = parse_dates(frame, column).dropna().sort_values()
    result: Dict[str, Any] = {"n_dated": len(dates), "min_test": min_test}
    if len(dates) < 2 * min_test:
        result["feasible"] = False
        result["reason"] = f"only {len(dates)} dated record(s); a {min_test}-record test set leaves too few to train on"
        return result
    years = sorted({int(y) for y in dates.dt.year})
    candidates = []
    for year in years[1:]:
        before = int((dates.dt.year < year).sum())
        after = int((dates.dt.year >= year).sum())
        candidates.append({"cut_year": year, "n_before": before, "n_after": after})
    viable = [c for c in candidates if min(c["n_before"], c["n_after"]) >= min_test]
    result["candidates"] = candidates
    result["feasible"] = bool(viable)
    result["best_cut"] = max(viable, key=lambda c: min(c["n_before"], c["n_after"])) if viable else None
    if not viable:
        result["reason"] = f"no year boundary leaves >= {min_test} records on both sides"
    return result

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Geospatial feature generation (reference paper, section 4.1, Table 1).

Four families of features are produced for every sample point:

``dist_<layer>``
    Euclidean distance in metres to the nearest feature of a vector layer. The paper works
    around a QGIS limitation by exploding lines into vertices and running "Distance to nearest
    hub (points)"; we compute the true point-to-geometry distance with a spatial index
    instead, which is the same quantity without the vertex-spacing discretisation error.
``cat_<layer>``
    The *type* of that nearest feature (school / hospital / helipad / controlling authority,
    ...), a categorical feature in the paper's expanded set.
``<value>``
    A numeric attribute carried over from the nearest feature - the paper uses the estimated
    death toll of the nearest recorded conflict event.
``<raster>`` and ``slope``
    Point samples of the raster layers (elevation, population density) plus terrain slope
    derived from the elevation grid.

The config declares which layers exist; :func:`feature_spec` then selects either the paper's
seven-feature base set (the entries starred in Table 1) or the eighteen-feature expanded set.

Distances rely on the geometry already being in a metric CRS - see :mod:`landrelease.crs`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

from landrelease import crs as crs_mod
from landrelease import io
from landrelease.config import Config, LayerCfg
from landrelease.sampling import (
    BLOCK_COL,
    BUFFER_COL,
    FOLD_COL,
    GROUP_COL,
    KIND_COL,
    LABEL_COL,
    LABEL_STATE_COL,
    SOURCE_COL,
)

log = logging.getLogger(__name__)

META_COLUMNS = [
    "sample_id",
    LABEL_COL,
    SOURCE_COL,
    KIND_COL,
    BUFFER_COL,
    LABEL_STATE_COL,
    BLOCK_COL,
    GROUP_COL,
    FOLD_COL,
    "x",
    "y",
]

#: Placeholder used when a categorical layer is missing or has no value for the nearest hub.
UNKNOWN = "unknown"


@dataclass(frozen=True)
class FeatureSpec:
    """The columns a model consumes, split by dtype so the encoder can be built from it."""

    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)

    @property
    def columns(self) -> list[str]:
        return list(self.numeric) + list(self.categorical)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.numeric) + len(self.categorical)


def dist_column(layer: LayerCfg | str) -> str:
    return f"dist_{layer.name if isinstance(layer, LayerCfg) else layer}"


def cat_column(layer: LayerCfg | str) -> str:
    return f"cat_{layer.name if isinstance(layer, LayerCfg) else layer}"


def _layer_columns(layer: LayerCfg) -> tuple[list[str], list[str]]:
    """``(numeric, categorical)`` column names contributed by one vector layer."""
    numeric = [dist_column(layer)] + list(layer.value_fields.keys())
    categorical = [cat_column(layer)] if layer.type_field else []
    return numeric, categorical


def feature_spec(cfg: Config, feature_set: str | None = None, columns: Sequence[str] | None = None) -> FeatureSpec:
    """Columns handed to the model for the requested feature set.

    ``base`` keeps only the layers/rasters flagged ``base: true`` (the paper's seven starred
    features); ``expanded`` keeps everything declared. ``columns`` keeps only the named ones, in the set's order and
    each in its own kind (a baseline's feature subset, Gate 2 item 2); a name the set lacks is refused.
    """
    spec = _full_spec(cfg, feature_set)
    if columns is None:
        return spec
    missing = sorted(set(columns) - set(spec.columns))
    if missing:
        raise ValueError(f"feature set {feature_set or cfg.features.feature_set!r} has no column(s) {missing}")
    wanted = set(columns)
    return FeatureSpec(
        numeric=[c for c in spec.numeric if c in wanted], categorical=[c for c in spec.categorical if c in wanted]
    )


def _full_spec(cfg: Config, feature_set: str | None) -> FeatureSpec:
    wanted = feature_set or cfg.features.feature_set
    base_only = wanted == "base"

    numeric: list[str] = []
    categorical: list[str] = []
    for layer in cfg.features.layers:
        if base_only and not layer.base:
            continue
        num, cat = _layer_columns(layer)
        if base_only:
            # In the base set a layer contributes its distance only - no type, no attributes.
            num, cat = num[:1], []
        numeric.extend(num)
        categorical.extend(cat)
    for raster in cfg.features.rasters:
        if base_only and not raster.base:
            continue
        numeric.append(raster.name)
    if cfg.features.compute_slope:
        numeric.append("slope")
    return FeatureSpec(numeric=numeric, categorical=categorical)


def feature_columns(cfg: Config, feature_set: str | None = None) -> list[str]:
    """Ordered feature-column names implied by the config (kept for backwards compatibility)."""
    return feature_spec(cfg, feature_set).columns


def all_feature_columns(cfg: Config) -> list[str]:
    """Every column the builder produces, regardless of the selected feature set."""
    return feature_spec(cfg, "expanded").columns


# --------------------------------------------------------------------------- primitives


def nearest_attributes(
    points: gpd.GeoDataFrame,
    layer: gpd.GeoDataFrame,
    type_field: str | None = None,
    value_fields: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Distance to, and attributes of, the nearest feature of ``layer`` for each point.

    Returns a frame indexed like ``points`` with a ``_dist`` column plus one column per
    requested attribute. Ties (a point equidistant from two features) yield several join rows;
    the first is kept, which is arbitrary but deterministic for a given input ordering.
    """
    value_fields = value_fields or {}
    out = pd.DataFrame(index=points.index)
    out["_dist"] = np.nan
    for name in value_fields:
        out[name] = np.nan
    if type_field:
        out["_type"] = UNKNOWN

    if len(layer) == 0 or len(points) == 0:
        return out

    right = layer.reset_index(drop=True)
    right = right.assign(_rid=np.arange(len(right)))[["_rid", "geometry"]]
    left = points[["geometry"]].reset_index(drop=True)

    joined = gpd.sjoin_nearest(left, right, how="left", distance_col="_dist")
    joined = joined[~joined.index.duplicated(keep="first")].sort_index()

    out["_dist"] = joined["_dist"].to_numpy()
    rid = joined["_rid"].to_numpy()
    valid = ~pd.isna(rid)
    rid_int = np.where(valid, np.nan_to_num(rid, nan=0.0), 0).astype(int)

    source = layer.reset_index(drop=True)
    if type_field:
        if type_field in source.columns:
            values = source[type_field].to_numpy(dtype=object)[rid_int]
            values = np.where(valid, values, UNKNOWN)
            out["_type"] = pd.Series(values, index=points.index).fillna(UNKNOWN).astype(str)
        else:
            log.warning("layer is missing type field %r; falling back to %r", type_field, UNKNOWN)
    for feature_name, column in value_fields.items():
        if column in source.columns:
            values = pd.to_numeric(source[column], errors="coerce").to_numpy(dtype="float64")[rid_int]
            out[feature_name] = np.where(valid, values, np.nan)
        else:
            log.warning("layer is missing value field %r; %r will be NaN", column, feature_name)
    return out


def distance_to_layer(points: gpd.GeoDataFrame, layer: gpd.GeoDataFrame) -> pd.Series:
    """Distance from each point to the nearest geometry in ``layer`` (metres)."""
    return nearest_attributes(points, layer)["_dist"]


def slope_from_elevation(elevation: np.ndarray, transform: rasterio.Affine, units: str = "percent") -> np.ndarray:
    """Terrain slope from an elevation grid, in percent (GDAL ``slope -p``) or degrees.

    Slope percent is ``100 * tan(theta)`` where ``theta`` is the steepest-descent angle, i.e.
    ``100 * |grad z|`` for a grid whose spacing is in the same units as ``z``. Gradients use
    central differences, matching GDAL's Horn-style neighbourhood closely enough for a feature.
    NaN cells (raster nodata) propagate into their neighbours' gradients, which is the honest
    outcome: slope is undefined next to a data hole.
    """
    px = abs(transform.a)
    py = abs(transform.e)
    if px == 0 or py == 0:  # pragma: no cover - defensive
        raise ValueError("elevation raster has a degenerate transform")
    # np.gradient's first output runs along rows. For a north-up raster rows increase
    # southward, so its sign is flipped relative to +y; magnitude (all we need) is unaffected.
    dz_dy, dz_dx = np.gradient(elevation, py, px)
    magnitude = np.hypot(dz_dx, dz_dy)
    return magnitude * 100.0 if units == "percent" else np.degrees(np.arctan(magnitude))


def sample_grid(array: np.ndarray, transform: rasterio.Affine, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Nearest-cell sampling of an in-memory array at world coordinates."""
    if len(xs) == 0:
        return np.empty(0, dtype="float64")
    rows, cols = rasterio.transform.rowcol(transform, xs, ys)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    h, w = array.shape
    valid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    out = np.full(len(xs), np.nan, dtype="float64")
    out[valid] = array[rows[valid], cols[valid]]
    return out


#: Rows of the elevation raster per slope strip: four 256-row tiles. The slope step's memory is
#: bounded by one strip and its two halo rows, not by the raster. A constant, not a config key: a
#: key would change every run's settings fingerprint without changing a single value.
SLOPE_STRIP_ROWS = 1024


class SlopeStrips:
    """Slope of an elevation raster, computed one row strip at a time.

    Each strip is read with one halo row above and below and handed to
    :func:`slope_from_elevation` unchanged. ``np.gradient`` takes central differences inside and
    one-sided ones at the two ends of each axis, so a row's slope depends on its two neighbours
    only: with the halo present every row equals the full-raster slope bit for bit, and the
    raster's first and last rows stay the ends of their strips. The halo rows' own slope is
    discarded. The last strip computed is kept, so point batches on the same rows - ``predict``'s
    chunks walk the grid row by row - reuse it; nothing larger is held.

    ``expected_crs`` and ``assume_crs`` are :func:`landrelease.io.open_raster`'s CRS rule, applied to every read.
    """

    def __init__(
        self,
        path: str | Path,
        units: str = "percent",
        strip_rows: int = SLOPE_STRIP_ROWS,
        expected_crs: str | None = None,
        assume_crs: str | None = None,
    ):
        if strip_rows < 1:
            raise ValueError(f"strip_rows must be at least 1, got {strip_rows}")
        self.path = Path(path)
        self.units = units
        self.strip_rows = strip_rows
        self._crs = (expected_crs, assume_crs)
        self.height, self.width, self.transform = io.raster_grid(self.path, *self._crs)
        self._last: tuple[int, np.ndarray] | None = None

    def strip(self, first_row: int) -> np.ndarray:
        """Slope of rows ``[first_row, first_row + strip_rows)``, clipped at the raster's last row."""
        if self._last is not None and self._last[0] == first_row:
            return self._last[1]
        start = max(first_row - 1, 0)
        stop = min(first_row + self.strip_rows + 1, self.height)
        rows = io.read_band_rows(self.path, start, stop, *self._crs)
        slope = slope_from_elevation(rows, self.transform, self.units)
        block = slope[first_row - start : first_row - start + self.strip_rows]
        self._last = (first_row, block)
        return block

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        for first_row in range(0, self.height, self.strip_rows):
            yield first_row, self.strip(first_row)

    def sample(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Nearest-cell slope at world coordinates by :func:`sample_grid`'s rule; NaN outside the raster."""
        out = np.full(len(xs), np.nan, dtype="float64")
        if len(xs) == 0:
            return out
        rows, cols = (np.asarray(a) for a in rasterio.transform.rowcol(self.transform, xs, ys))
        valid = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        strip_of = rows // self.strip_rows
        # Ascending, so the strip kept from the previous batch, if it is needed, comes first.
        for index in np.unique(strip_of[valid]):
            first_row = int(index) * self.strip_rows
            hit = valid & (strip_of == index)
            out[hit] = self.strip(first_row)[rows[hit] - first_row, cols[hit]]
        return out


def slope_strips(
    path: str | Path, units: str = "percent", strip_rows: int = SLOPE_STRIP_ROWS, expected_crs: str | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """``(first_row, slope)`` for each row strip of the elevation raster at ``path``, top to bottom."""
    return iter(SlopeStrips(path, units, strip_rows, expected_crs))


def sample_slope(
    path: str | Path,
    xs: np.ndarray,
    ys: np.ndarray,
    units: str = "percent",
    strip_rows: int = SLOPE_STRIP_ROWS,
    expected_crs: str | None = None,
) -> np.ndarray:
    """Slope at world coordinates, computing only the strips that hold a point."""
    return SlopeStrips(path, units, strip_rows, expected_crs).sample(xs, ys)


# --------------------------------------------------------------------------- builder


class FeatureBuilder:
    """Builds the feature matrix for arbitrary point batches.

    Source layers are read once and cached, so a country-scale prediction grid can be pushed
    through in chunks without re-reading (and re-indexing) the road network for every chunk.
    """

    def __init__(self, cfg: Config, crs: str | None = None):
        self.cfg = cfg
        self.crs = crs or self._resolve_crs()
        self._vectors: dict[str, gpd.GeoDataFrame | None] = {}
        self._slope: SlopeStrips | None = None

    def _resolve_crs(self) -> str:
        reference = io.read_vec(self.cfg.path("hazards"), assume_crs=self.cfg.declared_crs("hazards"))
        return crs_mod.resolve(self.cfg.project.crs_metric, reference, strict=self.cfg.project.strict_crs)

    # -------------------------------------------------------------- source access
    def _vector(self, layer: LayerCfg) -> gpd.GeoDataFrame | None:
        if layer.name in self._vectors:
            return self._vectors[layer.name]
        path = self.cfg.path(layer.path_key)
        if not path.exists():
            if not layer.optional:
                raise FileNotFoundError(f"required layer {layer.name!r} not found at {path}")
            log.warning("optional layer %r missing at %s; its features will be NaN", layer.name, path)
            self._vectors[layer.name] = None
            return None
        gdf = io.read_vec(path, crs=self.crs, assume_crs=self.cfg.declared_crs(layer.path_key))
        if layer.geometry == "boundary":
            # "Distance to the national border" is the distance to the outline of the country
            # polygon, not to the polygon itself (which would be zero everywhere inside it).
            gdf = gdf.assign(geometry=gdf.geometry.boundary)
        self._vectors[layer.name] = gdf
        return gdf

    def _slope_strips(self) -> SlopeStrips:
        if self._slope is None:
            self._slope = SlopeStrips(
                self.cfg.path("elevation"),
                self.cfg.features.slope_units,
                SLOPE_STRIP_ROWS,
                expected_crs=self.crs,
                assume_crs=self.cfg.declared_crs("elevation"),
            )
        return self._slope

    # -------------------------------------------------------------- computation
    @property
    def columns(self) -> list[str]:
        return all_feature_columns(self.cfg)

    def transform(self, points: gpd.GeoDataFrame) -> pd.DataFrame:
        """Compute every declared feature for ``points`` (reprojected if necessary)."""
        if points.crs is not None and str(points.crs) != str(self.crs):
            points = points.to_crs(self.crs)
        elif points.crs is None:
            points = points.set_crs(self.crs)

        feats = pd.DataFrame(index=points.index)

        for layer in self.cfg.features.layers:
            gdf = self._vector(layer)
            if gdf is None:
                feats[dist_column(layer)] = np.nan
                for name in layer.value_fields:
                    feats[name] = np.nan
                if layer.type_field:
                    feats[cat_column(layer)] = UNKNOWN
                continue
            near = nearest_attributes(points, gdf, layer.type_field, layer.value_fields)
            feats[dist_column(layer)] = near["_dist"].to_numpy()
            for name in layer.value_fields:
                feats[name] = near[name].to_numpy()
            if layer.type_field:
                feats[cat_column(layer)] = near["_type"].to_numpy() if "_type" in near else UNKNOWN

        xs = points.geometry.x.to_numpy()
        ys = points.geometry.y.to_numpy()
        coords = list(zip(xs, ys))

        for raster in self.cfg.features.rasters:
            path = self.cfg.path(raster.path_key)
            if not path.exists():
                if not raster.optional:
                    raise FileNotFoundError(f"required raster {raster.name!r} not found at {path}")
                log.warning("optional raster %r missing at %s; its feature will be NaN", raster.name, path)
                feats[raster.name] = np.nan
                continue
            feats[raster.name] = io.sample_raster(path, coords, self.crs, self.cfg.declared_crs(raster.path_key))

        if self.cfg.features.compute_slope:
            feats["slope"] = self._slope_strips().sample(xs, ys)

        return feats[self.columns]


def build_features_for_points(cfg: Config, points: gpd.GeoDataFrame) -> pd.DataFrame:
    """Compute the full feature matrix for an arbitrary set of points."""
    return FeatureBuilder(cfg).transform(points)


def build_features(cfg: Config, samples: gpd.GeoDataFrame) -> pd.DataFrame:
    """Attach features to labelled samples, returning a flat (non-geo) DataFrame."""
    feats = build_features_for_points(cfg, samples)
    meta_cols = [c for c in META_COLUMNS if c in samples.columns]
    return pd.concat([samples[meta_cols].reset_index(drop=True), feats.reset_index(drop=True)], axis=1)


def save_features(features: pd.DataFrame, cfg: Config) -> None:
    path = cfg.path("features")
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(path, index=False)


def load_features(cfg: Config) -> pd.DataFrame:
    return pd.read_parquet(cfg.path("features"))

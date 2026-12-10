# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Point sampling for weakly-supervised hazard classification (reference paper, section 4.2).

Positives are drawn inside known hazardous polygons - two per polygon regardless of polygon
size, so that small polygons are not drowned out by large ones.

Negatives have no ground truth, so they are drawn with one of three strategies:

``random``
    Uniformly across the study area, outside an exclusion buffer around the hazards. This is
    the Schultz et al. baseline the paper starts from. It produces easy negatives: in the
    paper's Afghanistan data the nearest random negative sits kilometres from a hazard.
``hard``
    Hard-negative mining: negatives are placed at a fixed distance from the hazards, on the
    reasoning that ground close to a confirmed hazardous area is far more likely to have been
    surveyed - and found clear - than remote ground. One dataset is produced per buffer
    distance (50 / 500 / 5000 m), and ``hard`` mixes all of them in equal parts.
``hybrid``
    The paper's best trade-off: hard negatives at every buffer size, plus a slice of random
    negatives so the model also sees the parts of the country with no records at all.

Under ``hybrid`` one stratum the paper does not have is added, not substituted:

``zero_land``
    Negatives on released land. A hazard record whose ``label_state`` is ``zero`` states the
    absence of contamination, so the cell centres of a grid at the hard-negative spacing inside
    it are negatives, except within the exclusion buffer of any non-zero record - capped at
    ``zero_land_fraction`` of the strategy's own negatives, drawn with the project seed.

Each negative records the strategy that produced it (``source`` = ``random`` /
``hard_50`` / ``zero_land`` / ...), which is what lets :mod:`landrelease.evaluation` reproduce
the paper's train-dataset x test-dataset matrix, with ``zero_land`` as a stratum of its own.

All geometry is assumed to already be in the metric CRS resolved from the config.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from landrelease import crs as crs_mod
from landrelease import io, records
from landrelease.config import Config

log = logging.getLogger(__name__)

LABEL_COL = "label"
SOURCE_COL = "source"
KIND_COL = "kind"
BUFFER_COL = "buffer_m"

#: Column on the hazard layer recording what its source report established, and the column
#: carried onto each sampled point so the choice stays visible downstream.
LABEL_STATE_COL = "label_state"

#: Spatial block a sample falls in, and the cross-validation fold that block was assigned to.
#: Both are written by the sampling stage so that one run's split is a fact on disk rather than
#: a computation each consumer repeats - see :func:`landrelease.evaluation.fold_labels`.
BLOCK_COL = "block"
FOLD_COL = "fold"

#: The hazard records each point belongs to, as a list of record ids - what cross-validation groups
#: on beside the block. A positive names its record; a hard negative on a ring of at most
#: :data:`KEYED_HARD_MAX_M` its nearest record(s); a ``zero_land`` point the ``zero`` records it
#: falls inside; every other negative an empty list. See :mod:`landrelease.records`.
RECORDS_COL = "records"

#: Hard negatives this close to a hazard sit on its ground for cross-validation's purpose - the
#: contiguity the 50 m block buffer addresses - and are keyed to their nearest record. Wider rings
#: are keyed to their block alone: a tie at 5 km would link records kilometres apart.
KEYED_HARD_MAX_M = 50.0

#: Cross-validation group: the connected component over blocks and the records in
#: :data:`RECORDS_COL`, written beside :data:`BLOCK_COL`, which keeps meaning the block. The fold is
#: assigned per group. See :func:`landrelease.records.record_groups`.
GROUP_COL = "group"

#: Value of :data:`LABEL_STATE_COL` on negatives, which derive from no hazard record, and on
#: positives drawn from a layer that declares no state at all. ``zero_land`` negatives derive
#: from a ``zero`` record and carry that state instead.
STATE_UNDECLARED = "undeclared"

#: The ``label_state`` of released land: no evidence of contamination.
STATE_ZERO = "zero"

POSITIVE = "positive"
RANDOM = "random"
HARD = "hard"
HYBRID = "hybrid"
ZERO_LAND = "zero_land"


def hard_source(buffer_m: float) -> str:
    """Canonical ``source`` label for hard negatives at ``buffer_m`` metres."""
    value = float(buffer_m)
    return f"hard_{int(value)}" if value.is_integer() else f"hard_{value:g}"


# --------------------------------------------------------------------------- primitives


def _uniform_points_in(geom: BaseGeometry, n: int, rng: np.random.Generator, max_rounds: int = 200) -> list[Point]:
    """Rejection-sample up to ``n`` points uniformly inside ``geom``.

    Candidates are tested in vectorised batches against a prepared geometry, which matters
    for the 5000 m rings: those can be thin relative to their bounding box, so the acceptance
    rate is low and a per-point Python loop would dominate the runtime.

    Returns fewer than ``n`` points only if ``max_rounds`` batches were exhausted; callers
    are expected to notice and rebalance.
    """
    if n <= 0 or geom.is_empty or geom.area <= 0:
        return []
    minx, miny, maxx, maxy = geom.bounds
    shapely.prepare(geom)  # caches a spatial index on the geometry for the contains tests
    xs_acc: list[np.ndarray] = []
    ys_acc: list[np.ndarray] = []
    found = 0
    # Aim each batch at the shortfall, scaled by the (unknown) acceptance rate; start at 4x.
    batch = max(4 * n, 64)
    for _ in range(max_rounds):
        if found >= n:
            break
        xs = rng.uniform(minx, maxx, size=batch)
        ys = rng.uniform(miny, maxy, size=batch)
        hit = shapely.contains_xy(geom, xs, ys)
        if hit.any():
            xs_acc.append(xs[hit])
            ys_acc.append(ys[hit])
            found += int(hit.sum())
        batch = min(batch * 2, 1_000_000)
    if not xs_acc:
        return []
    xs_all = np.concatenate(xs_acc)[:n]
    ys_all = np.concatenate(ys_acc)[:n]
    return [Point(x, y) for x, y in zip(xs_all, ys_all)]


def _chainage_points(line: BaseGeometry, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every ``spacing`` metres along ``line`` (the QChainage step of the paper)."""
    parts = shapely.get_parts(shapely.line_merge(line)) if not line.is_empty else np.empty(0, dtype=object)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for part in np.atleast_1d(parts):
        length = float(shapely.length(part))
        if length <= 0:
            continue
        n = max(int(np.floor(length / spacing)), 1)
        dists = np.arange(n, dtype="float64") * spacing
        pts = shapely.line_interpolate_point(part, dists)
        xs.append(shapely.get_x(pts))
        ys.append(shapely.get_y(pts))
    if not xs:
        return np.empty(0), np.empty(0)
    return np.concatenate(xs), np.concatenate(ys)


def _keep_valid(xs: np.ndarray, ys: np.ndarray, study: BaseGeometry, forbidden: BaseGeometry | None) -> np.ndarray:
    """Boolean mask of candidates inside the study area and outside ``forbidden``."""
    if len(xs) == 0:
        return np.zeros(0, dtype=bool)
    shapely.prepare(study)
    keep = shapely.contains_xy(study, xs, ys)
    if forbidden is not None and not forbidden.is_empty:
        shapely.prepare(forbidden)
        keep &= ~shapely.intersects_xy(forbidden, xs, ys)
    return keep


# --------------------------------------------------------------------------- samplers


def _interior_fallback(geom: BaseGeometry, n: int) -> list[Point]:
    """Up to ``n`` *distinct* interior points for a polygon that defeats rejection sampling.

    A sliver thin relative to its bounding box can exhaust the rejection sampler. Its
    representative point is guaranteed interior; further points are taken by walking from it
    toward the polygon's own vertices, which stays inside for any simple polygon. Returning the
    representative point n times instead would put identical feature rows into the dataset and
    quietly overweight that polygon.
    """
    if n <= 0:
        return []
    seed = geom.representative_point()
    out: list[Point] = [seed]
    if n > 1:
        vertices = shapely.get_coordinates(geom)
        for fraction in (0.5, 0.25, 0.75, 0.125, 0.875):
            for vx, vy in vertices:
                candidate = Point(seed.x + fraction * (vx - seed.x), seed.y + fraction * (vy - seed.y))
                if geom.contains(candidate) and not any(candidate.equals_exact(p, 1e-9) for p in out):
                    out.append(candidate)
                    if len(out) >= n:
                        return out
    return out[:n]


def hazard_label_states(hazards: gpd.GeoDataFrame) -> pd.Series:
    """The ``label_state`` of each hazard record, or ``undeclared`` where the layer has none.

    A layer without the column is the normal case for a deployment bringing its own polygons:
    nothing is known about what each record established, so nothing is filtered.
    """
    if LABEL_STATE_COL not in hazards.columns:
        return pd.Series([STATE_UNDECLARED] * len(hazards), index=hazards.index, dtype=object)
    return hazards[LABEL_STATE_COL].fillna(STATE_UNDECLARED).astype(str)


def positive_source_mask(hazards: gpd.GeoDataFrame, states: Sequence[str] | None) -> pd.Series:
    """Which hazard records may supply positive samples.

    ``undeclared`` always qualifies: a layer that says nothing about its records cannot be
    filtered on what it does not say, and refusing it would break every deployment that
    brings plain polygons.
    """
    declared = hazard_label_states(hazards)
    if states is None:
        return pd.Series(True, index=hazards.index)
    admitted = {str(s) for s in states} | {STATE_UNDECLARED}
    return declared.isin(admitted)


def sample_positives(
    hazards: gpd.GeoDataFrame,
    per_polygon: int,
    rng: np.random.Generator,
    states: Sequence[str] | None = None,
) -> gpd.GeoDataFrame:
    """Sample ``per_polygon`` points inside every eligible hazard polygon.

    Two per polygon regardless of size, as the paper prescribes. ``states`` restricts which
    records count as positive evidence - see
    :attr:`landrelease.config.SamplingCfg.positive_label_states`. A record excluded here
    still shapes the negatives: it stays inside the exclusion buffer and inside the union the
    hard-negative rings are offset from, because "not usable as a positive" is not the same
    claim as "ordinary ground".
    """
    eligible = positive_source_mask(hazards, states)
    declared = hazard_label_states(hazards)
    if not bool(eligible.all()):
        dropped = declared[~eligible].value_counts().to_dict()
        log.warning(
            "%d of %d hazard polygon(s) supply no positives; excluded label_state counts: %s",
            int((~eligible).sum()),
            len(hazards),
            dropped,
        )
    if len(hazards) and not bool(eligible.any()):
        raise ValueError(
            f"no hazard polygon is eligible to supply positives: the layer declares "
            f"{sorted(set(declared))} but sampling.positive_label_states admits {list(states or [])}. "
            "Either widen that setting or check the label_state values on the hazard layer."
        )

    points: list[Point] = []
    states_out: list[str] = []
    keys_out: list[list[str]] = []
    empty = 0
    short = 0
    ids = records.record_ids(hazards)[np.asarray(eligible)]
    for geom, state, record in zip(hazards.geometry[eligible], declared[eligible], ids):
        if geom is None or geom.is_empty or geom.area <= 0:
            empty += 1
            continue
        got = _uniform_points_in(geom, per_polygon, rng)
        if len(got) < per_polygon:
            got = got + _interior_fallback(geom, per_polygon - len(got))
        if len(got) < per_polygon:
            short += 1
        points.extend(got)
        states_out.extend([state] * len(got))
        keys_out.extend([[record] for _ in got])
    if empty:
        log.warning("%d hazard polygon(s) had no area and were skipped", empty)
    if short:
        log.warning("%d hazard polygon(s) yielded fewer than %d points", short, per_polygon)
    return _to_gdf(
        points,
        label=1,
        source=POSITIVE,
        kind=POSITIVE,
        buffer_m=np.nan,
        crs=hazards.crs,
        label_states=states_out,
        record_keys=keys_out,
    )


def sample_random_negatives(
    boundary: gpd.GeoDataFrame,
    exclusion: BaseGeometry | None,
    n: int,
    rng: np.random.Generator,
) -> gpd.GeoDataFrame:
    """Sample ``n`` negatives uniformly in the boundary, avoiding ``exclusion``."""
    area = _union(boundary)
    region = area.difference(exclusion) if exclusion is not None else area
    points = _uniform_points_in(region, n, rng)
    if len(points) < n:
        log.warning("random sampling produced %d/%d points; study area may be small", len(points), n)
    return _to_gdf(points, label=0, source=RANDOM, kind=RANDOM, buffer_m=np.nan, crs=boundary.crs)


def hard_negative_candidates(
    hazard_union: BaseGeometry,
    study: BaseGeometry,
    buffer_m: float,
    exclusion: BaseGeometry | None,
    spacing_m: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Admissible hard-negative locations on the ``buffer_m`` offset line.

    Points are placed every ``spacing_m`` metres along the boundary of the buffered hazard
    union, so each one lies at *exactly* ``buffer_m`` metres from the nearest hazard. Candidates
    outside the study area, or falling inside another hazard polygon (or its exclusion buffer),
    are dropped - the filtering step the paper prescribes.
    """
    offset = hazard_union.buffer(buffer_m).boundary
    xs, ys = _chainage_points(offset, spacing_m)
    keep = _keep_valid(xs, ys, study, exclusion)
    return xs[keep], ys[keep]


def sample_hard_negatives_at(
    hazard_union: BaseGeometry,
    study: BaseGeometry,
    buffer_m: float,
    inner_m: float,
    exclusion: BaseGeometry | None,
    n: int,
    rng: np.random.Generator,
    mode: str = "ring_line",
    spacing_m: float = 50.0,
    crs=None,
) -> gpd.GeoDataFrame:
    """Sample ``n`` hard negatives associated with the ``buffer_m`` ring.

    ``ring_line`` draws from the offset line, i.e. from locations at *exactly* ``buffer_m``
    metres from the nearest hazard; ``annulus`` fills the band between ``inner_m`` and
    ``buffer_m`` instead.
    """
    points: list[Point] = []
    if n > 0:
        if mode == "ring_line":
            xs, ys = hard_negative_candidates(hazard_union, study, buffer_m, exclusion, spacing_m)
            points = _draw_without_replacement(xs, ys, n, rng)
        else:
            ring = hazard_union.buffer(buffer_m).difference(hazard_union.buffer(inner_m)).intersection(study)
            if exclusion is not None:
                ring = ring.difference(exclusion)
            points = _uniform_points_in(ring, n, rng)
    return _to_gdf(points, label=0, source=hard_source(buffer_m), kind=HARD, buffer_m=buffer_m, crs=crs)


def _grid_centres(part: BaseGeometry, spacing_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Centres of the ``spacing_m`` grid cells over one polygon's bounds, the grid anchored at 0."""
    minx, miny, maxx, maxy = part.bounds
    xs = (np.arange(np.floor(minx / spacing_m), np.ceil(maxx / spacing_m)) + 0.5) * spacing_m
    ys = (np.arange(np.floor(miny / spacing_m), np.ceil(maxy / spacing_m)) + 0.5) * spacing_m
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return gx.ravel(), gy.ravel()


def sample_zero_land(
    hazards: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    exclusion_buffer_m: float,
    spacing_m: float,
    n_max: int | None = None,
    rng: np.random.Generator | None = None,
) -> gpd.GeoDataFrame:
    """Negatives on released land: the grid-cell centres inside ``zero`` polygons, up to ``n_max``.

    The grid is laid per polygon part rather than over the union's bounds, which for records
    spread across a country would be a country-sized grid. Points within ``exclusion_buffer_m``
    of any non-zero record are dropped - whatever the positive policy admits, those records do
    not say the ground is clear - and so are points outside the study area. Above ``n_max`` that
    many are drawn with ``rng``; at or below it every point is kept, in grid order.
    """
    released = (hazard_label_states(hazards) == STATE_ZERO).to_numpy()
    region = _union(hazards[released]).intersection(_union(boundary)) if released.any() else None
    if region is None or region.is_empty:
        return _to_gdf([], label=0, source=ZERO_LAND, kind=ZERO_LAND, buffer_m=np.nan, crs=hazards.crs)
    others = hazards[~released]
    forbidden = _union(others).buffer(exclusion_buffer_m) if len(others) else None
    points: list[Point] = []
    for part in shapely.get_parts(region):
        xs, ys = _grid_centres(part, spacing_m)
        keep = _keep_valid(xs, ys, part, forbidden)
        points.extend(Point(x, y) for x, y in zip(xs[keep], ys[keep]))
    if n_max is not None and len(points) > n_max:
        points = _capped(points, n_max, rng)
    return _to_gdf(
        points,
        label=0,
        source=ZERO_LAND,
        kind=ZERO_LAND,
        buffer_m=np.nan,
        crs=hazards.crs,
        label_states=[STATE_ZERO] * len(points),
        record_keys=records.containing_records(np.asarray(points, dtype=object), hazards[released]),
    )


def _capped(points: list[Point], n_max: int, rng: np.random.Generator | None) -> list[Point]:
    """``n_max`` of ``points``, drawn without replacement; a cap without a generator is refused."""
    if rng is None:
        raise ValueError("a zero_land cap needs the stage's random generator, so the draw follows the seed")
    xs = np.array([p.x for p in points])
    ys = np.array([p.y for p in points])
    return _draw_without_replacement(xs, ys, n_max, rng)


def _draw_without_replacement(xs: np.ndarray, ys: np.ndarray, n: int, rng: np.random.Generator) -> list[Point]:
    """Pick ``min(n, len(xs))`` distinct candidates - a repeat would duplicate a feature row."""
    if len(xs) == 0 or n <= 0:
        return []
    idx = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
    return [Point(x, y) for x, y in zip(xs[idx], ys[idx])]


def allocate_by_capacity(total: int, capacities: Sequence[int]) -> list[int]:
    """Split ``total`` as evenly as possible across buckets, never exceeding their capacity.

    Whatever a saturated bucket cannot take is re-split over the buckets that still have room,
    repeatedly, so the allocation reaches ``total`` whenever the buckets jointly can hold it.
    """
    capacities = [max(int(c), 0) for c in capacities]
    alloc = [0] * len(capacities)
    remaining = int(total)
    while remaining > 0:
        active = [i for i, cap in enumerate(capacities) if cap > alloc[i]]
        if not active:
            break
        share = _split_counts(remaining, len(active))
        moved = 0
        for want, i in zip(share, active):
            take = min(want, capacities[i] - alloc[i])
            alloc[i] += take
            moved += take
        if moved == 0:  # pragma: no cover - defensive; `active` guarantees progress
            break
        remaining -= moved
    return alloc


def sample_hard_negatives(
    hazards: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    buffers_m: Sequence[float],
    exclusion: BaseGeometry | None,
    n: int,
    rng: np.random.Generator,
    mode: str = "ring_line",
    spacing_m: float = 50.0,
) -> gpd.GeoDataFrame:
    """Sample ``n`` hard negatives spread as evenly as possible over ``buffers_m``.

    In ``ring_line`` mode the admissible locations for each buffer are enumerated first, and the
    quota is then allocated against those capacities in one pass. A buffer that cannot supply
    its even share - a thin ring mostly clipped away by the national border, say - hands the
    remainder to the buffers that still have room, so the returned count reaches ``n`` and the
    positive/negative balance the method relies on survives. Enumerating first also means a
    location is never drawn twice.
    """
    hazard_union = _union(hazards)
    study = _union(boundary)
    radii = sorted({float(b) for b in buffers_m})
    if not radii or n <= 0:
        return _to_gdf([], 0, HARD, HARD, np.nan, crs=hazards.crs)

    inner_edges = [0.0] + radii[:-1]
    frames: list[gpd.GeoDataFrame] = []

    if mode == "ring_line":
        pools = [hard_negative_candidates(hazard_union, study, r, exclusion, spacing_m) for r in radii]
        quotas = allocate_by_capacity(n, [len(xs) for xs, _ in pools])
        for radius, (xs, ys), quota in zip(radii, pools, quotas):
            points = _draw_without_replacement(xs, ys, quota, rng)
            frames.append(_to_gdf(points, 0, hard_source(radius), HARD, radius, crs=hazards.crs))
    else:
        for radius, inner, quota in zip(radii, inner_edges, _split_counts(n, len(radii))):
            frames.append(
                sample_hard_negatives_at(
                    hazard_union,
                    study,
                    radius,
                    inner,
                    exclusion,
                    quota,
                    rng,
                    mode=mode,
                    spacing_m=spacing_m,
                    crs=hazards.crs,
                )
            )

    obtained = sum(len(f) for f in frames)
    if obtained < n:
        log.warning(
            "hard sampling produced %d/%d points across buffers %s; the dataset is not perfectly balanced",
            obtained,
            n,
            radii,
        )
    non_empty = [f for f in frames if len(f)]
    if not non_empty:
        return _to_gdf([], 0, HARD, HARD, np.nan, crs=hazards.crs)
    out = pd.concat(non_empty, ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=hazards.crs).iloc[:n].reset_index(drop=True)
    return _key_near_rings(out, hazards)


def _key_near_rings(hard: gpd.GeoDataFrame, hazards: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Key the hard negatives within :data:`KEYED_HARD_MAX_M` to their nearest record(s), ties kept.

    Searched over the whole ``hazards`` layer the rings were offset from, so the nearest record
    may be one that supplies no positives. Wider rings keep the empty list ``_to_gdf`` gave them.
    """
    near = np.flatnonzero(hard[BUFFER_COL].to_numpy() <= KEYED_HARD_MAX_M)
    keys = records.nearest_records(hard.geometry.to_numpy()[near], hazards)
    column = list(hard[RECORDS_COL])
    for row, key in zip(near.tolist(), keys):
        column[row] = key
    hard[RECORDS_COL] = pd.Series(column, index=hard.index, dtype=object)
    return hard


def _split_counts(total: int, parts: int) -> list[int]:
    """Split ``total`` items into ``parts`` counts as evenly as possible."""
    if parts <= 0:
        return []
    base, extra = divmod(int(total), parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def _union(gdf: gpd.GeoDataFrame) -> BaseGeometry:
    geoms = gdf.geometry
    return geoms.union_all() if hasattr(geoms, "union_all") else geoms.unary_union


def _to_gdf(
    points: Sequence[Point],
    label: int,
    source: str,
    kind: str,
    buffer_m: float,
    crs,
    label_states: Sequence[str] | None = None,
    record_keys: Sequence[list[str]] | None = None,
) -> gpd.GeoDataFrame:
    n = len(points)
    states = list(label_states) if label_states is not None else [STATE_UNDECLARED] * n
    if len(states) != n:  # pragma: no cover - defensive
        raise ValueError(f"label_states has {len(states)} entries for {n} point(s)")
    keys = [list(k) for k in record_keys] if record_keys is not None else [[] for _ in range(n)]
    if len(keys) != n:  # pragma: no cover - defensive
        raise ValueError(f"record_keys has {len(keys)} entries for {n} point(s)")
    return gpd.GeoDataFrame(
        {
            LABEL_COL: np.full(n, label, dtype=int),
            SOURCE_COL: np.full(n, source, dtype=object),
            KIND_COL: np.full(n, kind, dtype=object),
            BUFFER_COL: np.full(n, float(buffer_m), dtype="float64"),
            LABEL_STATE_COL: np.array(states, dtype=object),
            RECORDS_COL: pd.Series(keys, dtype=object),
        },
        geometry=list(points),
        crs=crs,
    )


# --------------------------------------------------------------------------- stage


def _read_hazards(cfg: Config) -> gpd.GeoDataFrame:
    """The hazard layer in the metric CRS the config resolves, as every sampling step reads it."""
    hazards_native = io.read_vec(cfg.path("hazards"), assume_crs=cfg.declared_crs("hazards"))
    crs = crs_mod.resolve(cfg.project.crs_metric, hazards_native, strict=cfg.project.strict_crs)
    return hazards_native.to_crs(crs)


def hazard_record_overlaps(cfg: Config) -> list[tuple[str, str]]:
    """The pairs of hazard records whose polygons overlap, keyed as :data:`RECORDS_COL` keys them."""
    return records.overlapping_record_pairs(_read_hazards(cfg))


def build_samples(cfg: Config, hazards: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    """Run the full sampling stage and return labelled points with ``x``/``y`` columns.

    ``hazards``: the layer the sampler knows, in the metric CRS; the run's layer when not given. The test by time
    (:mod:`landrelease.time_split`) passes the records known at its cut year only.
    """
    hazards = _read_hazards(cfg) if hazards is None else hazards
    crs = hazards.crs
    boundary = io.read_vec(cfg.path("boundary"), crs=crs, assume_crs=cfg.declared_crs("boundary"))
    rng = np.random.default_rng(cfg.project.seed)

    positives = sample_positives(
        hazards, cfg.sampling.positives_per_polygon, rng, states=cfg.sampling.positive_label_states
    )
    n_neg = len(positives) * cfg.sampling.negatives_per_positive

    exclusion = _union(hazards).buffer(cfg.sampling.exclusion_buffer_m)

    strategy = cfg.sampling.strategy
    if strategy == RANDOM:
        n_random, n_hard = n_neg, 0
    elif strategy == HARD:
        n_random, n_hard = 0, n_neg
    else:  # hybrid: hard negatives at every buffer plus a random slice for the rest of the land
        n_random = round(n_neg * cfg.sampling.random_fraction)
        n_hard = n_neg - n_random

    frames = [positives]
    if n_hard > 0:
        frames.append(
            sample_hard_negatives(
                hazards,
                boundary,
                cfg.sampling.hard_buffers_m,
                exclusion,
                n_hard,
                rng,
                mode=cfg.sampling.hard_mode,
                spacing_m=cfg.sampling.ring_spacing_m,
            )
        )
    if n_random > 0:
        frames.append(sample_random_negatives(boundary, exclusion, n_random, rng))
    if strategy == HYBRID:  # released land is added to the hybrid set, not taken from its quota
        n_zero_land = round(n_neg * cfg.sampling.zero_land_fraction)
        frames.append(
            sample_zero_land(
                hazards, boundary, cfg.sampling.exclusion_buffer_m, cfg.sampling.ring_spacing_m, n_zero_land, rng
            )
        )

    samples = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=crs)
    samples["x"] = samples.geometry.x
    samples["y"] = samples.geometry.y
    samples.insert(0, "sample_id", np.arange(len(samples)))

    n_pos = int((samples[LABEL_COL] == 1).sum())
    n_actual_neg = int((samples[LABEL_COL] == 0).sum())
    # The quota covers the strategy's own negatives; released land comes on top of it.
    n_quota_neg = int(((samples[LABEL_COL] == 0) & (samples[SOURCE_COL] != ZERO_LAND)).sum())
    log.info(
        "sampled %d positives / %d negatives (%s) in %s",
        n_pos,
        n_actual_neg,
        samples.loc[samples[LABEL_COL] == 0, SOURCE_COL].value_counts().to_dict(),
        crs,
    )
    if n_neg and n_quota_neg < n_neg:
        log.warning("negative sampling short by %d point(s); dataset is not perfectly balanced", n_neg - n_quota_neg)
    return samples


def save_samples(samples: gpd.GeoDataFrame, cfg: Config) -> None:
    """Persist samples as parquet (geometry stored as WKT alongside ``x``/``y``)."""
    path = cfg.path("samples")
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(samples.drop(columns="geometry"))
    df["geometry_wkt"] = samples.geometry.to_wkt()
    df.attrs = {}
    df.to_parquet(path, index=False)
    (path.parent / f"{path.stem}.crs.txt").write_text(str(samples.crs))


def load_samples(cfg: Config) -> gpd.GeoDataFrame:
    """Load samples previously written by :func:`save_samples`."""
    path = cfg.path("samples")
    df = pd.read_parquet(path)
    geom = gpd.GeoSeries.from_wkt(df.pop("geometry_wkt"))
    sidecar = path.parent / f"{path.stem}.crs.txt"
    crs = sidecar.read_text().strip() if sidecar.exists() else cfg.project.crs_metric
    return gpd.GeoDataFrame(df, geometry=geom, crs=crs)

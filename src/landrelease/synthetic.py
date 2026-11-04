# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Deterministic synthetic scene generator.

Real hazard and infrastructure layers are sensitive and not shipped with the repository.
To keep the whole pipeline runnable and testable, this module fabricates a small but
internally consistent geospatial scene (boundary, hazards, roads, waterways, buildings and
two rasters) directly in the configured metric CRS.

The scene is intentionally *structured* rather than pure noise: hazards are placed away from
the boundary edge, and both the elevation gradient and population density correlate loosely
with the hazard locations. That gives the downstream models a learnable signal so that
end-to-end tests can assert non-trivial performance without ever touching real data.

Every layer of Table 1 in the paper has a stand-in here, including the categorical ones
(education / airport / health types, controlling authority) and the conflict events with their
estimated death toll, so the eighteen-feature expanded set can be exercised end to end.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

from landrelease import io
from landrelease import provenance as prov
from landrelease.config import Config

log = logging.getLogger(__name__)

#: Every layer :func:`generate` writes, as config path keys. Single source of truth for the
#: overwrite guard and the scene manifest; :mod:`tests.test_synthetic` asserts it stays in
#: step with what the function actually writes.
SCENE_LAYERS = (
    "boundary",
    "hazards",
    "roads",
    "waterways",
    "buildings",
    "financial",
    "education",
    "airports",
    "health",
    "control_areas",
    "conflicts",
    "elevation",
    "population",
)

#: The scene layers that are rasters. They get ``.tif`` where the vectors get ``.gpkg``, and
#: they carry no attribute table, so the provenance stamp does not apply to them.
SCENE_RASTERS = frozenset({"elevation", "population"})

#: Record of the layers this generator wrote, kept beside the hazard layer. Its only job is to
#: let a later run tell its own output apart from data that arrived some other way.
SCENE_MANIFEST = ".synthetic_scene.json"


def _write_layer(gdf: gpd.GeoDataFrame, path: Path) -> Path:
    """Write one vector layer of the scene, stamped with its own provenance.

    Every layer this generator writes declares ``dataProvenance: synthetic``. The overwrite
    guard probes each vector target for a *declared* provenance before it consults the
    manifest, so leaving the generator's own output unlabelled meant the convention it
    enforces did not apply to the data it produced - and ``landrelease check`` warned about a
    missing column on a scene this code had just created.

    The value is written, not merely allowed: ``declares_real`` matches ``real`` only, so a
    ``synthetic`` stamp never trips the guard, and the manifest continues to be what makes a
    scene re-runnable. Rasters carry no attribute table and are left alone.
    """
    gdf = gdf.copy()
    gdf[prov.PROVENANCE_FIELD] = prov.SYNTHETIC
    return io.write_vec(gdf, path)


def scene_target(cfg: Config, key: str) -> Path:
    """The concrete file this generator would write for one scene layer.

    **Resolution comes first, and inventing an extension is the last resort.** ``cfg.path``
    already answers a declared stem with the file that is actually on disk, whatever extension
    it carries; only when nothing is there does it hand back the bare stem, and only then does
    this function choose - ``.tif`` for a raster, ``.gpkg`` for everything else.

    That order is what keeps the generator from polluting a workspace. Going straight to
    ``hazards.gpkg`` without looking would leave a real ``hazards.geojson`` under the same stem
    examined by nothing: the overwrite guard would inspect a path that does not exist, find
    nothing to protect, and write a synthetic layer *beside* the real one. The directory would
    then hold two files under one stem, every later resolution would be ambiguous, and the one
    command whose entire purpose is to never touch real data would have contaminated the corpus.

    Raises :class:`~landrelease.config.AmbiguousLayerPathError` when the stem already matches
    more than one file - the same refusal to guess that applies everywhere else.
    """
    path = cfg.path(key).resolve()
    if path.suffix:
        return path
    return path.with_suffix(".tif" if key in SCENE_RASTERS else ".gpkg")


def scene_targets(cfg: Config) -> dict[str, Path]:
    """Absolute path this generator would write for each layer of the scene."""
    return {key: scene_target(cfg, key) for key in SCENE_LAYERS}


def _manifest_path(cfg: Config) -> Path:
    return cfg.path("hazards").resolve().parent / SCENE_MANIFEST


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_layers(cfg: Config) -> dict:
    """The ``layers`` table of the manifest as stored, or ``{}`` when there is none to read."""
    path = _manifest_path(cfg)
    if not path.exists():
        return {}
    try:
        layers = json.loads(path.read_text()).get("layers") or {}
    except (OSError, ValueError, AttributeError):
        log.warning("%s is unreadable; treating every existing layer as foreign", path.name)
        return {}
    return layers if isinstance(layers, dict) else {}


def _recorded_files(cfg: Config, layers: dict) -> dict[Path, str]:
    """Resolved path -> sha256 of every file a previous run recorded with its digest.

    Entries without a digest (the format before L-04, plain path strings) recognise nothing (D6).
    """
    base = _manifest_path(cfg).parent
    return {
        (base / entry["path"]).resolve(): entry["sha256"]
        for entry in layers.values()
        if isinstance(entry, dict) and isinstance(entry.get("path"), str) and isinstance(entry.get("sha256"), str)
    }


def _previously_generated(cfg: Config) -> dict[Path, str]:
    """Files a previous run of this generator recorded, with the digest each had when it was written."""
    return _recorded_files(cfg, _manifest_layers(cfg))


def _declares_real_provenance(path: Path) -> bool:
    """True when the layer at ``path`` carries a ``dataProvenance`` of ``real``.

    The suffix test uses :data:`landrelease.io.VECTOR_SUFFIXES` rather than a list of its own.
    This function decides whether real data may be overwritten, and a second copy of the
    allowlist is exactly the thing that drifts from the first and takes the guard with it.
    """
    if path.suffix.lower() not in io.VECTOR_SUFFIXES:
        return False
    values = io.read_field_values(path, prov.PROVENANCE_FIELD)
    return values is not None and prov.declares_real(values)


def _refuse_to_clobber(cfg: Config, *, overwrite_real: bool) -> None:
    """Raise before writing anything if the scene would destroy data it did not create.

    Two signals, checked together so the error names every offending layer at once:

    * any vector layer declares ``dataProvenance: real`` - the case that matters most, the
      only one that survives a fresh clone (:func:`landrelease.hazards.build_hazards` writes
      that field unconditionally), and the only one that outranks the manifest; and
    * a target exists that no previous run of this generator recorded in its manifest - which
      is how a real ``roads.gpkg`` or ``elevation.tif`` dropped into ``data/raw`` is caught,
      since those carry no provenance field of their own.

    Regenerating a scene this function *did* write stays free, which is what keeps ``synth``
    re-runnable and the determinism test honest.
    """
    if overwrite_real:
        return
    layers = _manifest_layers(cfg)
    known = _recorded_files(cfg, layers)
    offenders: list[str] = []
    for key, path in scene_targets(cfg).items():
        if not path.exists():
            continue
        # A declared provenance outranks the manifest, and is therefore tested first: the
        # field is the one signal that survives a fresh clone. The manifest then counts a file
        # as the generator's own only while it still has the digest recorded when it was
        # written, so a layer replaced at a path a previous scene occupied is protected (L-04).
        if _declares_real_provenance(path):
            offenders.append(f"  {key:15} {path}  (declares {prov.PROVENANCE_FIELD}={prov.REAL!r})")
            continue
        if known.get(path) == _sha256(path):
            continue
        offenders.append(f"  {key:15} {path}  (not written by this generator)")
    if offenders:
        raise prov.RealDataOverwriteError(
            f"refusing to generate the synthetic scene: {len(offenders)} target(s) hold data "
            "this generator did not write:\n"
            + "\n".join(offenders)
            + _legacy_manifest_note(cfg, layers)
            + "\n\nGenerating would overwrite them. Move or delete them first - deliberately, so "
            "the decision is visible in the shell history - or call "
            "synthetic.generate(cfg, overwrite_real=True) from code. There is no config key "
            "and no CLI flag for this, for the same reason allow_synthetic has neither."
        )


def _legacy_manifest_note(cfg: Config, layers: dict) -> str:
    """D6: a manifest of plain paths, from before digests were recorded; the safe way out comes first."""
    if not any(isinstance(entry, str) for entry in layers.values()):
        return ""
    manifest = _manifest_path(cfg)
    return (
        f"\n\n{manifest} records no digests (written before this generator recorded them), so it recognises none "
        "of the layers above. To go on: first, regenerate into a new, empty directory; second, only if every layer "
        f"listed above is confirmed synthetic, delete {manifest} together with those layers, and generate again."
    )


def _manifest_entry(path: Path, base: Path) -> dict[str, str]:
    """A written layer as the manifest records it: relative to the manifest's directory, with its digest."""
    return {"path": Path(os.path.relpath(path, base)).as_posix(), "sha256": _sha256(path)}


def _write_manifest(cfg: Config) -> None:
    """Record what this run wrote, so the next run recognises its own output."""
    path = _manifest_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    layers = {key: _manifest_entry(target, path.parent) for key, target in scene_targets(cfg).items()}
    path.write_text(
        json.dumps(
            {
                "_comment": (
                    "Written by landrelease.synthetic. Lists the layers this generator "
                    "produced, each with its sha256, so a later run can tell them apart from "
                    "real data and from anything that replaced them. Deleting "
                    "this file makes the generator refuse to overwrite the scene."
                ),
                "created_utc": _dt.datetime.now(_dt.UTC).isoformat(),
                "layers": layers,
            },
            indent=2,
        )
    )


def _rng(cfg: Config) -> np.random.Generator:
    return np.random.default_rng(cfg.project.seed)


def _hazard_centers(cfg: Config, rng: np.random.Generator) -> np.ndarray:
    minx, miny, maxx, maxy = cfg.synthetic.bounds
    pad_x = 0.1 * (maxx - minx)
    pad_y = 0.1 * (maxy - miny)
    xs = rng.uniform(minx + pad_x, maxx - pad_x, size=cfg.synthetic.n_hazards)
    ys = rng.uniform(miny + pad_y, maxy - pad_y, size=cfg.synthetic.n_hazards)
    return np.column_stack([xs, ys])


def generate(cfg: Config, *, overwrite_real: bool = False) -> None:
    """Generate the full synthetic scene and write every layer to ``data/raw``.

    ``overwrite_real`` is keyword-only and has no config or CLI equivalent: see
    :func:`_refuse_to_clobber` for what it switches off and why it is typed at the call site.
    """
    _refuse_to_clobber(cfg, overwrite_real=overwrite_real)
    rng = _rng(cfg)
    crs = cfg.synthetic.crs
    minx, miny, maxx, maxy = cfg.synthetic.bounds
    span = min(maxx - minx, maxy - miny)
    centers = _hazard_centers(cfg, rng)

    # boundary ------------------------------------------------------------------
    boundary = gpd.GeoDataFrame({"name": ["study_area"]}, geometry=[box(minx, miny, maxx, maxy)], crs=crs)
    _write_layer(boundary, scene_target(cfg, "boundary"))

    # hazards -------------------------------------------------------------------
    hazard_geoms: list[Polygon] = []
    for cx, cy in centers:
        radius = rng.uniform(0.01 * span, 0.04 * span)
        n_vertices = int(rng.integers(6, 12))
        # Evenly spaced angles with bounded jitter keep the ring strictly monotonic in angle,
        # which makes the polygon simple; sampling angles freely can place two vertices at
        # (nearly) the same bearing and produce a self-intersection.
        step = 2 * np.pi / n_vertices
        angles = np.arange(n_vertices) * step + rng.uniform(0.1, 0.9, size=n_vertices) * step * 0.8
        radii = radius * rng.uniform(0.6, 1.0, size=n_vertices)
        pts = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a, r in zip(angles, radii)]
        hazard_geoms.append(Polygon(pts))
    hazards = gpd.GeoDataFrame(
        {"hazard_id": np.arange(len(hazard_geoms)), "type": rng.choice(["AP", "AT", "UXO"], size=len(hazard_geoms))},
        geometry=hazard_geoms,
        crs=crs,
    )
    _write_layer(hazards, scene_target(cfg, "hazards"))

    # roads ---------------------------------------------------------------------
    roads = gpd.GeoDataFrame(
        {"road_id": np.arange(cfg.synthetic.n_roads)},
        geometry=[_random_polyline(rng, cfg.synthetic.bounds, n_points=5) for _ in range(cfg.synthetic.n_roads)],
        crs=crs,
    )
    _write_layer(roads, scene_target(cfg, "roads"))

    # waterways -----------------------------------------------------------------
    waterways = gpd.GeoDataFrame(
        {"water_id": np.arange(cfg.synthetic.n_waterways)},
        geometry=[_random_polyline(rng, cfg.synthetic.bounds, n_points=6) for _ in range(cfg.synthetic.n_waterways)],
        crs=crs,
    )
    _write_layer(waterways, scene_target(cfg, "waterways"))

    # buildings: clustered near hazard centres to create a usable signal --------
    building_pts: list[Point] = []
    for _ in range(cfg.synthetic.n_buildings):
        cx, cy = centers[rng.integers(0, len(centers))]
        bx = np.clip(cx + rng.normal(0, 0.06 * span), minx, maxx)
        by = np.clip(cy + rng.normal(0, 0.06 * span), miny, maxy)
        building_pts.append(Point(bx, by))
    buildings = gpd.GeoDataFrame({"building_id": np.arange(len(building_pts))}, geometry=building_pts, crs=crs)
    _write_layer(buildings, scene_target(cfg, "buildings"))

    # points of interest: financial, education, health, air traffic ------------
    # Placed with a mild pull toward the hazard centres so the distance features carry a
    # weak signal, in keeping with the paper's finding that no single feature correlates
    # strongly with hazard presence.
    _write_poi_layer(cfg, rng, centers, "financial", cfg.synthetic.n_pois, None, None)
    _write_poi_layer(
        cfg,
        rng,
        centers,
        "education",
        cfg.synthetic.n_pois,
        "amenity",
        ["school", "college", "university", "kindergarten"],
    )
    _write_poi_layer(
        cfg,
        rng,
        centers,
        "airports",
        max(cfg.synthetic.n_pois // 3, 4),
        "aeroway",
        ["helipad", "aerodrome", "gate", "runway", "taxiway", "apron", "hangar", "terminal"],
    )
    _write_poi_layer(
        cfg,
        rng,
        centers,
        "health",
        cfg.synthetic.n_pois,
        "amenity",
        ["clinic", "hospital", "doctors", "pharmacy", "dentist", "laboratory", "unknown"],
    )

    # controlled areas: polygons with a controlling authority ------------------
    control_geoms: list[Polygon] = []
    for _ in range(cfg.synthetic.n_control_areas):
        cx = rng.uniform(minx, maxx)
        cy = rng.uniform(miny, maxy)
        half = rng.uniform(0.02 * span, 0.08 * span)
        control_geoms.append(box(cx - half, cy - half, cx + half, cy + half))
    authorities = [
        "government",
        "local",
        "faction_a",
        "faction_b",
        "faction_c",
        "faction_d",
        "faction_e",
        "faction_f",
        "faction_g",
        "unknown",
    ]
    control = gpd.GeoDataFrame(
        {
            "area_id": np.arange(len(control_geoms)),
            "authority": rng.choice(authorities, size=len(control_geoms)),
        },
        geometry=control_geoms,
        crs=crs,
    )
    _write_layer(control, scene_target(cfg, "control_areas"))

    # recorded conflict events with an estimated death toll --------------------
    conflict_pts: list[Point] = []
    for _ in range(cfg.synthetic.n_conflicts):
        cx, cy = centers[rng.integers(0, len(centers))]
        conflict_pts.append(
            Point(
                np.clip(cx + rng.normal(0, 0.12 * span), minx, maxx),
                np.clip(cy + rng.normal(0, 0.12 * span), miny, maxy),
            )
        )
    conflicts = gpd.GeoDataFrame(
        {
            "event_id": np.arange(len(conflict_pts)),
            # Heavy-tailed casualty counts, as in the UCDP GED data.
            "best": rng.integers(1, 20, size=len(conflict_pts)) * rng.integers(1, 6, size=len(conflict_pts)),
        },
        geometry=conflict_pts,
        crs=crs,
    )
    _write_layer(conflicts, scene_target(cfg, "conflicts"))

    # rasters -------------------------------------------------------------------
    size = cfg.synthetic.raster_size
    transform = io.transform_from_bounds(cfg.synthetic.bounds, size, size)
    xs = np.linspace(minx, maxx, size)
    ys = np.linspace(maxy, miny, size)  # north-up: row 0 == maxy
    grid_x, grid_y = np.meshgrid(xs, ys)

    # elevation: smooth tilt + gentle hills + noise
    elevation = (
        200.0
        + 0.02 * (grid_x - minx)
        + 0.01 * (grid_y - miny)
        + 40.0 * np.sin(grid_x / span * 3 * np.pi)
        + 30.0 * np.cos(grid_y / span * 2 * np.pi)
        + rng.normal(0, 5.0, size=(size, size))
    )
    io.write_raster(scene_target(cfg, "elevation"), elevation, transform, crs, nodata=-9999.0)

    # population: gaussian bumps around hazard centres (proxy for settlement)
    population = np.full((size, size), 5.0)
    for cx, cy in centers:
        d2 = (grid_x - cx) ** 2 + (grid_y - cy) ** 2
        population += 500.0 * np.exp(-d2 / (2 * (0.05 * span) ** 2))
    population += rng.normal(0, 2.0, size=(size, size))
    population = np.clip(population, 0.0, None)
    io.write_raster(scene_target(cfg, "population"), population, transform, crs, nodata=-9999.0)

    # The stems these layers were declared under resolved to nothing a moment ago; the files
    # exist now. Nothing cached those misses - only successes are cached - so this is belt and
    # braces rather than a fix, and it stays because the next reader of `Config.path` should not
    # have to re-derive that argument to be sure the scene is visible.
    cfg.forget_resolved(*SCENE_LAYERS)

    # Last, so a run that failed part way through leaves no claim on the layers it wrote.
    _write_manifest(cfg)


def _random_polyline(rng: np.random.Generator, bounds, n_points: int) -> LineString:
    minx, miny, maxx, maxy = bounds
    xs = np.sort(rng.uniform(minx, maxx, size=n_points))
    ys = rng.uniform(miny, maxy, size=n_points)
    return LineString(list(zip(xs, ys)))


def _write_poi_layer(
    cfg: Config,
    rng: np.random.Generator,
    centers: np.ndarray,
    path_key: str,
    n: int,
    type_field: str | None,
    categories: list[str] | None,
) -> None:
    """Write ``n`` points of interest, optionally carrying a categorical type attribute."""
    minx, miny, maxx, maxy = cfg.synthetic.bounds
    span = min(maxx - minx, maxy - miny)
    points: list[Point] = []
    for _ in range(n):
        cx, cy = centers[rng.integers(0, len(centers))]
        points.append(
            Point(
                np.clip(cx + rng.normal(0, 0.15 * span), minx, maxx),
                np.clip(cy + rng.normal(0, 0.15 * span), miny, maxy),
            )
        )
    data = {"poi_id": np.arange(len(points))}
    if type_field and categories:
        data[type_field] = rng.choice(categories, size=len(points))
    _write_layer(gpd.GeoDataFrame(data, geometry=points, crs=cfg.synthetic.crs), scene_target(cfg, path_key))

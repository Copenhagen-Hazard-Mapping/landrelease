#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Fetch the two open rasters a deployment needs: elevation and population.

Every other input layer is supplied with a deployment. These two are not, because they are
large, open, and identical for everyone working in the same place: a digital elevation model,
from which slope is derived, and a population surface. This script obtains them for the extent
a workspace config declares, and writes a provenance sidecar describing exactly what it took.

**Do not run this from an agent session.** It downloads hundreds of megabytes from public
endpoints; a session has no business doing that, and the sandbox is not where it belongs. The
operator runs it. Every test in the suite exercises this module through stubs and small local
rasters, and none of them touches the network.

See ``docs/rasters-provenance.md`` for the sidecar this writes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import logging
import math
import re
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import rasterio.mask
import rasterio.merge
import shapely
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds

from landrelease import io
from landrelease.config import Config, load_config

log = logging.getLogger(__name__)

#: The Copernicus DEM product a tile name belongs to, and the resolution infix that names it.
#: GLO-30 tiles read ``COG_10`` and GLO-90 tiles read ``COG_30`` - the number is the source
#: grid in arc-seconds, not the metres in the product name, which is why it cannot be derived
#: from the product string and is written out here instead.
COPERNICUS_INFIX = {"GLO-30": "10", "GLO-90": "30"}

#: Seconds to wait on a stalled connection. Long enough for a slow mirror and a large tile,
#: short enough that an unreachable host is an error rather than an afternoon.
TIMEOUT_S = 120

#: Bytes per read when streaming a download to disk. A DEM tile runs to tens of megabytes and
#: is not worth holding in memory to write it straight back out.
CHUNK_BYTES = 1 << 20

#: Tolerance when checking that a tile's bounds match the degree square its name claims.
#: Copernicus tiles are pixel-centre registered, so their bounds sit half a pixel outside the
#: integer degrees - 0.01 degrees is generous against that and still an order of magnitude
#: tighter than the 1 degree a wrong tile would be out by.
TILE_BOUNDS_TOLERANCE_DEG = 0.01

#: Nodata written into each output. The sentinel lies outside its own raster's valid range:
#: elevation is legitimately negative, a density is not. See `docs/rasters-provenance.md`.
ELEVATION_NODATA = -9999.0
POPULATION_NODATA = -1.0

#: The conservation bound the run enforces, as a fraction. Empirical, from the 2026-09-11
#: measurement at four target resolutions - see `docs/rasters-provenance.md`, which also
#: records why it sits below the 2% the phase promises.
CONSERVATION_BOUND = 0.001

#: The smallest share of the buffered boundary a population file may cover and still be taken for
#: the right country and product. The right file misses only border slivers where two sources
#: disagree about the border - 0.002193 % for `PLACE_real` - and a file whose bounding box leaves a
#: tenth of the area uncovered is about a different area. See `docs/rasters-provenance.md`.
MIN_COVERAGE_FRACTION = 0.9

#: The CRS coverage areas are measured in, so that a km2 means the same anywhere in the extent.
EQUAL_AREA_CRS = "EPSG:6933"

#: Spacing, in degrees, at which a raster's bounding box is densified before it is projected, so
#: its projected edges keep their curvature. 0.001 degrees is about 100 m.
FOOTPRINT_DENSIFY_DEG = 0.001

M2_PER_KM2 = 1_000_000.0

#: Degrees of longitude a whole-world bounding box would span. A boundary crossing the
#: antimeridian arrives here as a box spanning nearly the globe, because ``total_bounds`` has
#: no way to express "the short way round"; enumerating tiles from it would ask for thousands.
_ANTIMERIDIAN_SPAN_DEG = 180.0


@dataclass(frozen=True)
class Extent:
    """What to fetch, and in what CRS to write it.

    Everything downstream reads this rather than the config, so there is one place where the
    margin has been applied and one place where the target CRS was decided.
    """

    #: Resolved metric CRS every written raster ends up in.
    crs_metric: str
    #: Metres the boundary was buffered by before the bounding box was taken.
    margin_m: float
    #: The buffered boundary, in :attr:`crs_metric`. Used later to clip.
    boundary: gpd.GeoDataFrame
    #: ``(minx, miny, maxx, maxy)`` of the buffered boundary in EPSG:4326, which is the frame
    #: both source products are tiled and indexed in.
    bbox_wgs84: tuple[float, float, float, float]


def target_crs(cfg: Config) -> str:
    """The metric CRS the pipeline will use, asked of the pipeline itself.

    Deliberately not re-derived here. ``crs_metric: auto`` resolves against the *hazard* layer
    (`landrelease.pipeline.Pipeline.crs`), not the boundary, so a script that picked its own
    UTM zone from the boundary could hand the pipeline rasters in a neighbouring zone and be
    right about it in isolation. Asking the pipeline makes the two agree by construction
    instead of by a comment.

    A deployment that names its CRS explicitly never reads the hazard layer at all, which is
    the case where these rasters might legitimately be fetched before any hazard data exists.
    """
    from landrelease.pipeline import Pipeline  # deferred: importing a script must stay cheap

    return Pipeline(cfg).crs


def buffered_extent(cfg: Config, margin_m: float | None = None, boundary_path: Path | None = None) -> Extent:
    """Read the boundary, buffer it, and take its bounding box in WGS84.

    ``boundary_path`` overrides the configured layer. It exists for choosing an extent: a
    deployment decides between a national boundary and a province before it wires either into a
    config, and copying a workspace to try the other would be a worse answer than an argument.

    The margin defaults to one grid cell (``predict.grid_resolution_m``). It exists so that a
    prediction cell sitting on the boundary edge still has raster underneath it after
    reprojection rounding: a raster clipped to the boundary exactly would leave such a cell
    sampling nodata on one side.
    """
    crs = target_crs(cfg)
    if margin_m is None:
        margin_m = float(cfg.predict.grid_resolution_m)
    margin_m = float(margin_m)
    if margin_m < 0 or not math.isfinite(margin_m):
        raise ValueError(f"margin_m must be finite and non-negative, got {margin_m!r}")

    path = Path(boundary_path) if boundary_path is not None else cfg.path("boundary")
    if not path.exists():
        raise ValueError(f"boundary layer {path} does not exist")
    boundary = io.read_vec(path, crs=crs)
    if len(boundary) == 0:
        raise ValueError(f"boundary layer {path} has no geometry to fetch rasters for")

    buffered = boundary.assign(geometry=boundary.geometry.buffer(margin_m))
    minx, miny, maxx, maxy = (float(v) for v in buffered.to_crs("EPSG:4326").total_bounds)
    if not all(math.isfinite(v) for v in (minx, miny, maxx, maxy)):
        raise ValueError(f"boundary {path} has no finite bounding box in EPSG:4326")
    if maxx - minx >= _ANTIMERIDIAN_SPAN_DEG:
        raise ValueError(
            f"boundary {path} spans {maxx - minx:.1f} degrees of longitude, which is how a "
            "boundary crossing the antimeridian looks from a bounding box. Split it, or state "
            "the extent another way: enumerating tiles from this would request thousands."
        )
    log.info("extent: %s, margin %.0f m, bbox %.3f %.3f %.3f %.3f", crs, margin_m, minx, miny, maxx, maxy)
    return Extent(crs_metric=crs, margin_m=margin_m, boundary=buffered, bbox_wgs84=(minx, miny, maxx, maxy))


def tile_name(lat: int, lon: int, product: str = "GLO-30") -> str:
    """Copernicus DEM tile name for the 1-degree tile whose **south-west corner** is given.

    Tiles are named for their lower-left corner, so the tile holding 35.4 N is ``N35``, and the
    tile holding 0.4 S is ``S01`` - which covers 1 S to 0. Latitude is zero-padded to two
    digits and longitude to three.
    """
    if product not in COPERNICUS_INFIX:
        raise ValueError(f"unknown Copernicus product {product!r}; expected one of {sorted(COPERNICUS_INFIX)}")
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"Copernicus_DSM_COG_{COPERNICUS_INFIX[product]}_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def enumerate_tiles(bbox: Sequence[float], product: str = "GLO-30") -> list[str]:
    """Every 1-degree tile a WGS84 bounding box touches, in a stable order.

    A bounding box whose maximum lands exactly on a degree line does **not** pull in the tile
    beyond it: touching the southern edge of ``N36`` is not covering any of it. That is why the
    upper end is a ceiling of the maximum rather than a floor plus one, and it is the case a
    country boundary quoted to whole degrees hits every time.
    """
    minx, miny, maxx, maxy = (float(v) for v in bbox)
    if maxx < minx or maxy < miny:
        raise ValueError(f"bbox is inverted: {tuple(bbox)!r}")
    lats = _degree_span(miny, maxy)
    lons = _degree_span(minx, maxx)
    return [tile_name(lat, lon, product) for lat in lats for lon in lons]


def _degree_span(low: float, high: float) -> range:
    """Whole degrees from ``low`` to ``high``, always at least one.

    A degenerate box - a single point, or a boundary of one vertex - still sits inside exactly
    one tile, and returning nothing for it would produce an empty mosaic rather than an error.
    """
    start = math.floor(low)
    stop = math.ceil(high)
    return range(start, max(stop, start + 1))


# --------------------------------------------------------------------------- fetching


class MissingTilesError(RuntimeError):
    """Tiles the extent needs exist in neither Copernicus product.

    Its own type because it is the one failure an operator can act on directly: the message
    names the tiles, and a tile absent from both products means the extent reaches somewhere
    neither product covers, not that the network hiccupped.
    """


def tile_url(tile: str, product: str = "GLO-30") -> str:
    """Public URL of one Copernicus DEM tile. No credentials, no signing, no region."""
    return f"https://{_bucket(product)}.s3.amazonaws.com/{tile}/{tile}.tif"


def tile_list_url(product: str = "GLO-30") -> str:
    """URL of the product's ``tileList.txt`` - the authority on which tiles exist."""
    return f"https://{_bucket(product)}.s3.amazonaws.com/tileList.txt"


def _bucket(product: str) -> str:
    if product not in COPERNICUS_INFIX:
        raise ValueError(f"unknown Copernicus product {product!r}; expected one of {sorted(COPERNICUS_INFIX)}")
    return "copernicus-dem-30m" if product == "GLO-30" else "copernicus-dem-90m"


def read_url(url: str) -> bytes:
    """Fetch a URL into memory.

    **The one place this module opens a socket**, so it is the one place a test has to stub.
    Keeping every fetch behind a single function is what lets the whole suite run with no
    network and still exercise the fallback, the cache and the failure paths.
    """
    log.debug("GET %s", url)
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
            return response.read()
    # URLError and HTTPError are OSErrors, and so is a timeout or reset while the body is read.
    # A body cut short is not: `IncompleteRead` is an HTTPException, and escaped as a traceback.
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f"could not fetch {url}: {exc}") from exc


def _read_chunks(response: http.client.HTTPResponse, url: str) -> Iterator[bytes]:
    """The response body in chunks, with a failure mid-stream named as a read failure.

    Reads and writes both raise `OSError`, so without this the handler in :func:`download`
    could not tell a connection reset from a full disk. A body cut short raises
    `IncompleteRead`, an `HTTPException`, which is not an `OSError` at all.
    """
    while True:
        try:
            chunk = response.read(CHUNK_BYTES)
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"could not read {url}: {exc}") from exc
        if not chunk:
            return
        yield chunk


def download(url: str, destination: Path) -> Path:
    """Stream a URL to a file, leaving nothing behind if it fails.

    The bytes go to a sibling ``.part`` file and are renamed into place only once the stream
    has finished. An interrupted download therefore never leaves a file under the name the
    mosaic step will later glob for - a truncated GeoTIFF that opens and reads short is far
    worse than one that is absent. Every failure below removes the ``.part`` file.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response, partial.open("wb") as handle:
            for chunk in _read_chunks(response, url):
                handle.write(chunk)
    except RuntimeError:  # raised by `_read_chunks`, already labelled as a read failure
        partial.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, http.client.HTTPException) as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"could not fetch {url}: {exc}") from exc
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"could not write {destination}: {exc}") from exc
    partial.replace(destination)
    return destination


#: Tile lists keyed by product, fetched at most once per process. The GLO-30 list is 26 450
#: lines; re-fetching it per tile would turn a nine-tile extent into ten requests for the same
#: file. Cleared by :func:`forget_tile_lists`, which exists for tests rather than for callers.
_TILE_LISTS: dict[str, frozenset[str]] = {}


def forget_tile_lists() -> None:
    """Drop the cached tile lists. For tests; a run has no reason to call it."""
    _TILE_LISTS.clear()


def tile_list(product: str = "GLO-30", fetch: Callable[[str], bytes] = read_url) -> frozenset[str]:
    """Every tile name the product publishes, fetched once and kept.

    Names are returned without the trailing ``/`` the published list carries on some lines, so
    that a membership test against a name built by :func:`tile_name` compares like with like.
    """
    cached = _TILE_LISTS.get(product)
    if cached is not None:
        return cached
    url = tile_list_url(product)
    log.info("fetching tile list: %s", url)
    names = frozenset(
        line.strip().strip("/") for line in fetch(url).decode("utf-8", errors="strict").splitlines() if line.strip()
    )
    if not names:
        raise RuntimeError(f"{url} is empty; refusing to conclude that no tile exists")
    log.info("%s publishes %d tiles", product, len(names))
    _TILE_LISTS[product] = names
    return names


@dataclass(frozen=True)
class TileSelection:
    """Which product the DEM will come from, and which tiles of it."""

    product: str
    tiles: tuple[str, ...]
    #: True when the preferred product could not supply every tile and the fallback did.
    fell_back: bool
    #: Tiles the preferred product was missing. Empty unless :attr:`fell_back`.
    missing_from_preferred: tuple[str, ...]


def select_tiles(
    bbox: Sequence[float],
    preferred: str = "GLO-30",
    fallback: str = "GLO-90",
    fetch: Callable[[str], bytes] = read_url,
) -> TileSelection:
    """Choose the product that covers the whole extent, checking before anything downloads.

    **All or nothing, never a mix.** If the preferred product is missing one tile, the entire
    mosaic is taken from the fallback rather than splicing a 90 m tile into a 30 m mosaic:
    one raster with two resolutions inside it would be silently wrong everywhere a feature
    crossed the seam, and nothing downstream could detect it.

    Validation happens up front, so an extent that cannot be covered fails before the first
    byte is fetched rather than after eight tiles of nine.
    """
    wanted = enumerate_tiles(bbox, preferred)
    available = tile_list(preferred, fetch=fetch)
    missing = tuple(tile for tile in wanted if tile not in available)
    if not missing:
        return TileSelection(product=preferred, tiles=tuple(wanted), fell_back=False, missing_from_preferred=())

    log.warning(
        "%s is missing %d of %d tiles (%s); taking the whole mosaic from %s",
        preferred,
        len(missing),
        len(wanted),
        ", ".join(missing),
        fallback,
    )
    wanted_fallback = enumerate_tiles(bbox, fallback)
    available_fallback = tile_list(fallback, fetch=fetch)
    still_missing = tuple(tile for tile in wanted_fallback if tile not in available_fallback)
    if still_missing:
        raise MissingTilesError(
            f"{len(still_missing)} tile(s) exist in neither {preferred} nor {fallback}: "
            f"{', '.join(still_missing)}. The extent reaches ground neither product covers; "
            f"no mosaic is written rather than one with a hole in it."
        )
    return TileSelection(
        product=fallback,
        tiles=tuple(wanted_fallback),
        fell_back=True,
        missing_from_preferred=missing,
    )


def download_tiles(
    selection: TileSelection, destination: Path, fetch_to: Callable[[str, Path], Path] = download
) -> tuple[list[Path], list[str]]:
    """Fetch every tile of a selection, returning the written files and the URLs used.

    Progress is logged rather than printed: nine tiles is minutes of wall clock, and a silent
    terminal is indistinguishable from a hang.
    """
    paths: list[Path] = []
    urls: list[str] = []
    total = len(selection.tiles)
    for index, tile in enumerate(selection.tiles, 1):
        url = tile_url(tile, selection.product)
        log.info("tile %d/%d: %s", index, total, tile)
        paths.append(fetch_to(url, destination / f"{tile}.tif"))
        urls.append(url)
    return paths, urls


# --------------------------------------------------------------------------- tile integrity


class TileIntegrityError(RuntimeError):
    """A file under a tile's name is not that tile.

    Distinct from a failed download. The `.part` rule catches a stream that stopped; this
    catches a file that arrived whole and is wrong - the wrong square, an S3 error page saved
    with a `.tif` name, or a raster an earlier run truncated when a disk filled. A mosaic is
    built from whatever sits under those names, so the names have to be worth trusting.
    """


class CoverageError(TileIntegrityError):
    """A population file covers too little of the buffered boundary to be the one asked for.

    Carries the coverage figures, so that the failed run's sidecar still records what was missed.
    """

    def __init__(self, message: str, coverage: dict[str, float]) -> None:
        super().__init__(message)
        self.coverage = coverage


def tile_bounds(tile: str) -> tuple[float, float, float, float]:
    """The degree square a Copernicus tile name claims, as ``(minx, miny, maxx, maxy)``."""
    parts = tile.split("_")
    try:
        lat_token, lon_token = parts[4], parts[6]
        lat = int(lat_token[1:]) * (1 if lat_token[0] == "N" else -1)
        lon = int(lon_token[1:]) * (1 if lon_token[0] == "E" else -1)
    except (IndexError, ValueError) as exc:
        raise ValueError(f"{tile!r} is not a Copernicus DEM tile name") from exc
    return (float(lon), float(lat), float(lon + 1), float(lat + 1))


def verify_tile(path: Path, tile: str) -> None:
    """Open a tile and check it is the tile its name claims. Raises, or returns nothing.

    Three checks, each of which has a distinct way of being wrong: the CRS, because a
    reprojected or mislabelled file would mosaic into nonsense; the band count, because a
    multi-band file is not a DEM tile and merging it would silently take band one of
    something else; and the bounds, because that is what says this file is *this* square.
    """
    try:
        with rasterio.open(path) as src:
            crs = src.crs
            count = src.count
            bounds = tuple(float(v) for v in src.bounds)
    except rasterio.errors.RasterioError as exc:
        raise TileIntegrityError(f"{path} does not open as a raster: {exc}") from exc

    if crs is None or crs.to_epsg() != 4326:
        raise TileIntegrityError(f"{path} is in {crs}, expected EPSG:4326")
    if count != 1:
        raise TileIntegrityError(f"{path} has {count} bands, expected 1")

    expected = tile_bounds(tile)
    off_by = max(abs(a - b) for a, b in zip(bounds, expected))
    if off_by > TILE_BOUNDS_TOLERANCE_DEG:
        raise TileIntegrityError(
            f"{path} covers {bounds}, but {tile} names {expected} "
            f"(off by {off_by:.3f} degrees). This file is not the tile it is named after."
        )


def mosaic_tiles(paths: Sequence[Path], tiles: Sequence[str]) -> tuple[np.ndarray, object]:
    """Verify every tile, then merge them into one array and transform.

    Verification runs over **all** tiles before the merge, not lazily inside it, so a bad file
    is reported as itself rather than as whatever the merge made of it.
    """
    if len(paths) != len(tiles):
        raise ValueError(f"{len(paths)} file(s) for {len(tiles)} tile name(s)")
    for path, tile in zip(paths, tiles):
        verify_tile(path, tile)
    log.info("merging %d verified tile(s)", len(paths))
    handles = [rasterio.open(path) for path in paths]
    try:
        array, transform = rasterio.merge.merge(handles)
    finally:
        for handle in handles:
            handle.close()
    return array[0].astype("float64"), transform


# --------------------------------------------------------------------------- population source

#: The WorldPop release line. Verified live on 2026-09-11: `Global_2015_2030` publishes
#: `R2024A`, `R2024B` and `R2025A`. R2024B is this project's recorded choice; R2025A exists and
#: is newer, which is a decision for the owner rather than a default to drift onto.
WORLDPOP_RELEASE = "R2024B"
WORLDPOP_FILE_VERSION = "v1"
WORLDPOP_BASE = "https://data.worldpop.org/GIS/Population/Global_2015_2030"

#: The two variants published at 100 m, and the token each carries in its filename. Verified by
#: listing the live directory: `100m/` holds exactly `constrained/` and `unconstrained/`, and
#: **no UN-adjusted variant** - UN adjustment exists only at 1 km, under `1km_ua/`, where the
#: filename gains a `_UA`. Neither is offered here: this project needs 100 m.
WORLDPOP_VARIANTS = {"constrained": "CN", "unconstrained": "UC"}

#: Years the release covers. The 2024/2025 split is the boundary, for the **national totals** the
#: release is scaled to, between UN World Population Prospects estimates and UN projections. It says
#: nothing about which years' census inputs a country's surface rests on, and it does not choose the
#: year: that is a required argument - see `docs/rasters-provenance.md`.
WORLDPOP_YEARS = range(2015, 2031)


def worldpop_url(iso3: str, variant: str, year: int, release: str = WORLDPOP_RELEASE) -> str:
    """URL of a WorldPop 100 m population count raster.

    **``variant`` and ``year`` have no defaults, here or at the command line.** Which variant to
    use is a domain decision, not an acquisition one - see ``docs/rasters-provenance.md`` - and a
    default would let the sidecar record a choice nobody made. The same goes for the year: this
    release publishes projections beside observations under identical filenames.

    ``iso3`` is a CLI argument rather than a config field: nothing in a workspace config names a
    country, and deriving one from the boundary's attributes would be a guess dressed as a
    lookup. Upper case in the path and lower case in the filename is WorldPop's convention.
    """
    code = iso3.strip().upper()
    if len(code) != 3 or not code.isalpha():
        raise ValueError(f"{iso3!r} is not a three-letter ISO 3166-1 alpha-3 country code")
    if variant not in WORLDPOP_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(WORLDPOP_VARIANTS)}")
    if int(year) not in WORLDPOP_YEARS:
        raise ValueError(f"{release} covers {WORLDPOP_YEARS.start}-{WORLDPOP_YEARS.stop - 1}, not {year}")
    token = WORLDPOP_VARIANTS[variant]
    name = f"{code.lower()}_pop_{year}_{token}_100m_{release}_{WORLDPOP_FILE_VERSION}.tif"
    return f"{WORLDPOP_BASE}/{release}/{year}/{code}/{WORLDPOP_FILE_VERSION}/100m/{variant}/{name}"


#: Matches a release directory in the series index, e.g. ``href="R2024B/"``. The listing is
#: Apache's own autoindex HTML, so this reads its links rather than pretending it is an API.
_RELEASE_HREF = re.compile(r'href="(R[0-9A-Za-z]+)/"')


def available_releases(fetch: Callable[[str], bytes] = read_url) -> tuple[str, ...]:
    """Release names the series currently publishes, newest last, read from the live index."""
    body = fetch(f"{WORLDPOP_BASE}/").decode("utf-8", errors="replace")
    releases = tuple(sorted(set(_RELEASE_HREF.findall(body))))
    if not releases:
        raise RuntimeError(
            f"{WORLDPOP_BASE}/ listed no releases. The series layout has changed, or the "
            "listing is no longer served; refusing to guess which release exists."
        )
    return releases


def validate_release(release: str, fetch: Callable[[str], bytes] = read_url) -> tuple[str, ...]:
    """Check a release exists **before any tile is requested**, and return what is published.

    A release that has been retired, or a typo, would otherwise surface as a 404 on the
    population file - after the DEM tiles have already been fetched. One cheap request to a
    directory index turns that into an error at the start of the run.
    """
    releases = available_releases(fetch=fetch)
    if release not in releases:
        raise ValueError(f"WorldPop release {release!r} is not published. Available: {', '.join(releases)}.")
    newer = [name for name in releases if name > release]
    if newer:
        log.warning(
            "%s is not the newest release; %s also published. Retained deliberately - see docs/rasters-provenance.md.",
            release,
            ", ".join(newer),
        )
    return releases


def worldpop_product(variant: str, year: int, release: str = WORLDPOP_RELEASE) -> str:
    """The product string the sidecar records. Says the variant out loud, never by omission."""
    return f"Global_2015_2030 {release}, 100 m, {variant}, {year}"


def verify_population(path: Path, extent: Extent) -> dict[str, float]:
    """Check that the downloaded file is the population raster, and measure what it covers.

    A single country file has no tile list to be checked against, so these checks stand in for
    one. Coverage is measured on the buffered boundary polygon, not its bounding box, and has three
    outcomes - see `docs/rasters-provenance.md`:

    - an uncovered strip no wider than the margin is the buffer's own, and is only recorded;
    - a wider one is a disagreement about the border, and is recorded and warned about;
    - a file covering less than :data:`MIN_COVERAGE_FRACTION` of the area - the wrong country, or a
      release that quietly moved - aborts here rather than three steps later as an empty raster.
    """
    bounds = _population_bounds(path)
    coverage = measure_coverage(bounds, extent.boundary, extent.crs_metric)
    _judge_coverage(path, coverage, extent.margin_m)
    return coverage


def _population_bounds(path: Path) -> tuple[float, float, float, float]:
    """The file's EPSG:4326 bounds, once it has shown it is a single-band raster with a nodata value."""
    try:
        with rasterio.open(path) as src:
            crs = src.crs
            count = src.count
            nodata = src.nodata
            bounds = tuple(float(v) for v in src.bounds)
    except rasterio.errors.RasterioError as exc:
        raise TileIntegrityError(f"{path} does not open as a raster: {exc}") from exc

    if crs is None or crs.to_epsg() != 4326:
        raise TileIntegrityError(f"{path} is in {crs}, expected EPSG:4326")
    if count != 1:
        raise TileIntegrityError(f"{path} has {count} bands, expected 1")
    if nodata is None:
        raise TileIntegrityError(
            f"{path} declares no nodata value. A constrained population surface is mostly "
            "nodata, and summing it without one would be wrong by orders of magnitude."
        )
    return bounds


def source_footprint(bounds_wgs84: Sequence[float], crs: str) -> shapely.Polygon:
    """A raster's EPSG:4326 bounding box as a polygon in ``crs``, densified so its edges keep their curvature."""
    box = shapely.segmentize(shapely.box(*bounds_wgs84), FOOTPRINT_DENSIFY_DEG)
    return gpd.GeoSeries([box], crs="EPSG:4326").to_crs(crs).iloc[0]


def measure_coverage(bounds_wgs84: Sequence[float], boundary: gpd.GeoDataFrame, crs: str) -> dict[str, float]:
    """How much of ``boundary`` a raster with these EPSG:4326 bounds leaves uncovered.

    The footprint is the raster's bounding box, densified before projection. Areas are taken in
    :data:`EQUAL_AREA_CRS`. The edge distance is the farthest the uncovered region reaches from the
    footprint, in ``crs`` metres, taken over the uncovered region's vertices: distance to a convex
    footprint is convex, so its maximum over a polygon lies at a vertex.
    """
    area = boundary.to_crs(crs).union_all()
    footprint = source_footprint(bounds_wgs84, crs)
    uncovered = area.difference(footprint)
    areas = gpd.GeoSeries([area, uncovered], crs=crs).to_crs(EQUAL_AREA_CRS).area
    vertices = shapely.points(shapely.get_coordinates(uncovered))
    return {
        "uncovered_km2": float(areas.iloc[1]) / M2_PER_KM2,
        "uncovered_fraction": float(areas.iloc[1] / areas.iloc[0]),
        "max_edge_distance_m": float(shapely.distance(vertices, footprint).max()) if len(vertices) else 0.0,
    }


def _judge_coverage(path: Path, coverage: dict[str, float], margin_m: float) -> None:
    """Abort below the wrong-country threshold, warn beyond the margin, and otherwise stay silent."""
    if coverage["uncovered_fraction"] > 1.0 - MIN_COVERAGE_FRACTION:
        raise CoverageError(
            f"{path} leaves {coverage['uncovered_fraction']:.2%} of the buffered boundary uncovered, more "
            f"than the {1.0 - MIN_COVERAGE_FRACTION:.0%} a disagreement about the border could explain: "
            "the wrong country or product, or a release that moved.",
            coverage,
        )
    if coverage["max_edge_distance_m"] > margin_m:
        log.warning(
            "the population file stops up to %.0f m short of the buffered boundary, beyond the %.0f m "
            "margin: %.3f km2 (%.4f%%) has no population data. Which source is right about the border is "
            "a question for the data owner; the run continues.",
            coverage["max_edge_distance_m"],
            margin_m,
            coverage["uncovered_km2"],
            coverage["uncovered_fraction"] * 100,
        )


# --------------------------------------------------------------------------- reprojection


@dataclass(frozen=True)
class Reprojected:
    """A reprojected raster and the grid it landed on."""

    array: np.ndarray
    transform: object
    crs: str

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        height, width = self.array.shape
        return tuple(float(v) for v in rasterio.transform.array_bounds(height, width, self.transform))

    @property
    def cell_area_m2(self) -> float:
        return abs(self.transform.a) * abs(self.transform.e)


def covering_shape(window: Sequence[float], dst_transform: object, default_shape: tuple[int, int]) -> tuple[int, int]:
    """``(width, height)`` of a grid from ``dst_transform``'s origin that covers ``window`` in full.

    GDAL's suggested output anchors the grid at the window's west and north edges and rounds the
    pixel counts to the nearest integer, so whenever a count's fraction is below one half the grid
    ends short of the window in the east or the south - by up to half a cell, which the window
    conservation check then reports as population dropped at the edge. Rounding up instead covers
    the window. Never smaller than GDAL's own size, so a grid that already covered keeps its shape.
    """
    _, bottom, right, _ = (float(v) for v in window)
    width = math.ceil((right - dst_transform.c) / dst_transform.a)
    height = math.ceil((dst_transform.f - bottom) / -dst_transform.e)
    return max(width, default_shape[0]), max(height, default_shape[1])


def reproject_raster(
    array: np.ndarray,
    transform: object,
    src_crs: str,
    dst_crs: str,
    resampling: Resampling,
) -> Reprojected:
    """Reproject one band onto the default grid for ``dst_crs``.

    The grid comes from ``calculate_default_transform`` rather than from a resolution this
    script picks: the reprojection is not the place to decide the analysis resolution, and the
    pipeline samples these rasters at points anyway. Its origin and resolution are kept; its
    size is not - see :func:`covering_shape`.
    """
    height, width = array.shape
    bounds = rasterio.transform.array_bounds(height, width, transform)
    dst_transform, dst_width, dst_height = calculate_default_transform(src_crs, dst_crs, width, height, *bounds)
    dst_width, dst_height = covering_shape(
        transform_bounds(src_crs, dst_crs, *bounds), dst_transform, (dst_width, dst_height)
    )
    out = np.zeros((dst_height, dst_width), dtype="float64")
    reproject(
        source=array,
        destination=out,
        src_transform=transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling,
        src_nodata=None,
        dst_nodata=None,
    )
    return Reprojected(array=out, transform=dst_transform, crs=dst_crs)


def covers(inner: Sequence[float], outer: Sequence[float], tolerance: float = 1e-6) -> bool:
    """True when ``outer`` contains ``inner``, within a tolerance in the same units."""
    return (
        outer[0] <= inner[0] + tolerance
        and outer[1] <= inner[1] + tolerance
        and outer[2] >= inner[2] - tolerance
        and outer[3] >= inner[3] - tolerance
    )


# --------------------------------------------------------------------------- conservation


class ConservationError(RuntimeError):
    """An area-weighted sum did not conserve the population total.

    The message names three causes in the order they are worth checking, because each was a
    real way to get this wrong while the method was being measured.
    """


def _conservation_message(relative_error: float, bound: float) -> str:
    return (
        f"population reprojection changed the total by {relative_error:+.4%}, over the "
        f"{bound:.2%} bound. In the order worth checking:\n"
        "  1. the target grid does not cover the source window;\n"
        "  2. nodata was not zeroed before the sum (the source nodata is a large negative "
        "number, and summing it unconverted is wrong by orders of magnitude, not percent);\n"
        "  3. the resampling method is not the area-weighted sum."
    )


def conserved_totals(source: np.ndarray, reprojected: np.ndarray) -> tuple[float, float, float]:
    """``(source_total, reprojected_total, signed relative error)`` over whole arrays.

    Signed, deliberately: the sign says whether the reprojection gained or lost people, which
    a magnitude would hide, and gaining is as wrong as losing.
    """
    source_total = float(np.nansum(source))
    reprojected_total = float(np.nansum(reprojected))
    if source_total == 0:
        raise ValueError("source window holds no population; conservation cannot be measured")
    return source_total, reprojected_total, (reprojected_total - source_total) / source_total


def check_window_conservation(
    source: np.ndarray,
    source_transform: object,
    source_crs: str,
    result: Reprojected,
    bound: float = CONSERVATION_BOUND,
) -> dict[str, object]:
    """Enforce conservation on the window, and return the pair for the sidecar.

    **The window is the only pair that tests the reprojection alone.** The target grid is
    checked to cover the source window *before* the totals are compared, so that "the grid did
    not cover it" is reported as itself rather than as a mysterious shortfall. Nothing is masked
    and nothing is clipped, so every source cell has somewhere to land and the only thing this
    comparison can detect is the reprojection.
    """
    height, width = source.shape
    window_bounds = rasterio.transform.array_bounds(height, width, source_transform)
    in_target = transform_bounds(source_crs, result.crs, *window_bounds)
    if not covers(in_target, result.bounds):
        raise ConservationError(
            f"the target grid {result.bounds} does not cover the source window {in_target}; "
            "population would be dropped at the edge before any resampling happened.\n"
            + _conservation_message(float("nan"), bound)
        )

    source_total, reprojected_total, relative_error = conserved_totals(source, result.array)
    if abs(relative_error) > bound:
        raise ConservationError(_conservation_message(relative_error, bound))
    log.info("conservation: %+.4f%% over the window, within %.2f%%", relative_error * 100, bound * 100)
    return {
        "source_total": source_total,
        "reprojected_total": reprojected_total,
        "relative_error": relative_error,
        "region": (
            "the margin-clipped source window in full, against the target grid that covers it "
            "in full. No mask, no clip: every source cell has somewhere to land, which is the "
            "only case that tests the reprojection alone."
        ),
    }


def boundary_conservation(
    source: np.ndarray,
    source_transform: object,
    source_crs: str,
    result: Reprojected,
    boundary: gpd.GeoDataFrame,
) -> dict[str, object]:
    """The descriptive pair: each raster masked by the boundary in its own CRS.

    **Never fails a run.** A boundary cuts through cells, and the two grids cut them
    differently, so a difference here is geometry rather than loss. It is recorded because it
    answers "how many people are inside the area of interest", which is a question a reader
    will ask of this file.
    """
    source_total = _masked_total(source, source_transform, source_crs, boundary)
    reprojected_total = _masked_total(result.array, result.transform, result.crs, boundary)
    relative_error = (reprojected_total - source_total) / source_total if source_total else float("nan")
    return {
        "source_total": source_total,
        "reprojected_total": reprojected_total,
        "relative_error": relative_error,
        "region": (
            "cells whose centre falls inside the boundary polygon, masked in each raster's own "
            "CRS. Descriptive only: a boundary cuts cells, so a difference here is geometry, "
            "not loss."
        ),
    }


def _masked_total(array: np.ndarray, transform: object, crs: str, boundary: gpd.GeoDataFrame) -> float:
    """Sum of the cells whose centre falls inside ``boundary``, reprojected to ``crs``."""
    shapes = boundary.to_crs(crs).geometry
    mask = rasterio.features.geometry_mask(
        shapes, out_shape=array.shape, transform=transform, invert=True, all_touched=False
    )
    return float(np.nansum(np.where(mask, array, 0.0)))


# --------------------------------------------------------------------------- write


def to_density(counts: np.ndarray, cell_area_m2: float) -> np.ndarray:
    """Counts per cell to persons per km2.

    The paper's population feature is a density, and the pipeline point-samples it. Converting
    here is what lets the feature builder stay as it is: a sampler handed a count raster would
    report "the people in whichever cell the centroid landed in", which is not a quantity.
    """
    if cell_area_m2 <= 0:
        raise ValueError(f"cell area must be positive, got {cell_area_m2}")
    return counts / (cell_area_m2 / M2_PER_KM2)


def fill_unreached(result: Reprojected, source_bounds_wgs84: Sequence[float], nodata: float) -> Reprojected:
    """Set the cells no source cell reaches to ``nodata``, and leave every other cell as it is.

    The target grid is a rectangle in the metric CRS and the source is a rectangle in EPSG:4326, so
    off the central meridian some of the grid's cells lie beyond the source. The reprojection leaves
    them at 0, which reads as "nobody lives here" - a measurement nobody made. A cell counts as
    reached when it touches the source's footprint at all, so a partly covered edge cell keeps its
    value.

    **Called after the conservation sums and after the conversion to density.** The mask is built
    separately from the footprint, so the counts the sums read are never modified, and ``nodata`` is
    never divided by a cell area.
    """
    reached = rasterio.features.geometry_mask(
        [source_footprint(source_bounds_wgs84, result.crs)],
        out_shape=result.array.shape,
        transform=result.transform,
        invert=True,
        all_touched=True,
    )
    return Reprojected(array=np.where(reached, result.array, nodata), transform=result.transform, crs=result.crs)


def clip_to_boundary(result: Reprojected, boundary: gpd.GeoDataFrame, nodata: float) -> Reprojected:
    """Clip a reprojected raster to the buffered boundary, filling outside with ``nodata``."""
    height, width = result.array.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": result.crs,
        "transform": result.transform,
        "nodata": nodata,
    }
    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(**profile) as dataset:
            dataset.write(result.array.astype("float32"), 1)
        with memfile.open() as dataset:
            clipped, transform = rasterio.mask.mask(
                dataset, boundary.to_crs(result.crs).geometry, crop=True, nodata=nodata
            )
    return Reprojected(array=clipped[0].astype("float64"), transform=transform, crs=result.crs)


def write_geotiff(path: Path, result: Reprojected, nodata: float) -> Path:
    """Write a single-band float32 GeoTIFF, LZW-compressed and tiled.

    Compressed and tiled because these are country-scale rasters that the pipeline reads by
    sampling scattered points: an untiled file makes every sample read a whole scanline.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=result.array.shape[0],
        width=result.array.shape[1],
        count=1,
        dtype="float32",
        crs=result.crs,
        transform=result.transform,
        nodata=nodata,
        compress="LZW",
        tiled=True,
    ) as dst:
        dst.write(result.array.astype("float32"), 1)
    log.info("wrote %s (%d x %d)", path, result.array.shape[1], result.array.shape[0])
    return path


def output_path(cfg: Config, key: str) -> Path:
    """Where a raster belongs, asked of the config rather than decided here.

    Input paths are declared as extension-less stems, so a workspace saying
    ``elevation: data/raw/srtm`` gets ``srtm.tif``. The script does not name the file.
    """
    declared = cfg.resolve(cfg.paths.get(key))
    return declared if declared.suffix else declared.with_suffix(".tif")


# --------------------------------------------------------------------------- sidecar

SIDECAR_SCHEMA = "landrelease/rasters-provenance/1"
SIDECAR_NAME = "rasters.provenance.json"

DSM_NOTE = (
    "This is a DSM, not a DTM: surface heights including canopy and buildings. Slope is "
    "derived from it, so in built-up or wooded ground it partly measures what is standing "
    "there rather than the ground."
)


def sha256_of(path: Path) -> str:
    """Digest of a file, read in blocks so a country-scale raster is not held in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def write_sidecar(path: Path, document: dict[str, object]) -> Path:
    """Serialise, then write. Strict JSON: a NaN in a total would not survive a round trip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(document, indent=2, sort_keys=False, allow_nan=False, default=str)
    path.write_text(blob + "\n", encoding="utf-8")
    log.info("wrote %s", path)
    return path


def _envelope(extent: Extent, boundary_path: Path) -> dict[str, object]:
    minx, miny, maxx, maxy = extent.bbox_wgs84
    return {
        "schema": SIDECAR_SCHEMA,
        "status": "ok",
        "failure": None,
        "created_utc": _utc_now(),
        "landrelease_version": _package_version(),
        "boundary": {
            "path": str(boundary_path),
            "sha256": sha256_of(boundary_path),
            "margin_m": extent.margin_m,
            "bbox_wgs84": [minx, miny, maxx, maxy],
            "target_crs": extent.crs_metric,
        },
        "rasters": {},
        "coverage": {},
    }


def _package_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("landrelease")
    except PackageNotFoundError:  # pragma: no cover - an editable install always resolves
        return "unknown"


def _written_fields(path: Path) -> dict[str, object]:
    return {"written": str(path), "sha256": sha256_of(path), "size_bytes": path.stat().st_size}


# --------------------------------------------------------------------------- the two rasters


def build_elevation(
    extent: Extent, cfg: Config, workdir: Path, fetch: Callable[[str], bytes] = read_url
) -> tuple[Path, dict[str, object]]:
    """Fetch, mosaic, reproject, clip and write the elevation model."""
    selection = select_tiles(extent.bbox_wgs84, fetch=fetch)
    paths, urls = download_tiles(selection, workdir)
    array, transform = mosaic_tiles(paths, selection.tiles)

    reprojected = reproject_raster(array, transform, "EPSG:4326", extent.crs_metric, Resampling.bilinear)
    clipped = clip_to_boundary(reprojected, extent.boundary, ELEVATION_NODATA)
    written = write_geotiff(output_path(cfg, "elevation"), clipped, ELEVATION_NODATA)

    entry = {
        **_written_fields(written),
        "source": "Copernicus DEM",
        "product": selection.product,
        "unit": "m",
        "nodata": ELEVATION_NODATA,
        "version": f"COG, tileList.txt fetched {dt.datetime.now(dt.UTC).date().isoformat()}",
        "urls": urls,
        "tiles": list(selection.tiles),
        "fallback": (
            {"preferred": "GLO-30", "missing": list(selection.missing_from_preferred)} if selection.fell_back else None
        ),
        "downloaded_utc": _utc_now(),
        "notes": [DSM_NOTE],
    }
    return written, entry


def build_population(
    extent: Extent,
    cfg: Config,
    workdir: Path,
    iso3: str,
    variant: str,
    year: int,
    release: str = WORLDPOP_RELEASE,
) -> tuple[Path, dict[str, object], dict[str, float]]:
    """Fetch, verify, reproject, check conservation, convert to density and write population.

    Returns the written path, the raster's sidecar entry, and its coverage figures, which the
    sidecar keeps at envelope level (``coverage.population``).

    The order is not interchangeable. Nodata becomes zero **before** the sum, because the source
    sentinel is a large negative number. Conservation is measured on the counts **before** the
    division by cell area, because dividing by a constant per cell would make the figure a
    statement about arithmetic rather than about the reprojection.
    """
    url = worldpop_url(iso3, variant=variant, year=year, release=release)
    source = download(url, workdir / Path(url).name)
    coverage = verify_population(source, extent)

    with rasterio.open(source) as src:
        counts = src.read(1).astype("float64")
        transform = src.transform
        nodata = src.nodata
    counts = np.where(counts == nodata, 0.0, counts)

    reprojected = reproject_raster(counts, transform, "EPSG:4326", extent.crs_metric, Resampling.sum)
    window = check_window_conservation(counts, transform, "EPSG:4326", reprojected)
    boundary_pair = boundary_conservation(counts, transform, "EPSG:4326", reprojected, extent.boundary)

    density = Reprojected(
        array=to_density(reprojected.array, reprojected.cell_area_m2),
        transform=reprojected.transform,
        crs=reprojected.crs,
    )
    density = fill_unreached(density, rasterio.transform.array_bounds(*counts.shape, transform), POPULATION_NODATA)
    clipped = clip_to_boundary(density, extent.boundary, POPULATION_NODATA)
    written = write_geotiff(output_path(cfg, "population"), clipped, POPULATION_NODATA)

    entry = {
        **_written_fields(written),
        "source": "WorldPop",
        "product": worldpop_product(variant, year, release),
        "unit": "persons/km2",
        "nodata": POPULATION_NODATA,
        "version": f"{WORLDPOP_FILE_VERSION}, year {year}",
        "urls": [url],
        "tiles": None,
        "fallback": None,
        "downloaded_utc": _utc_now(),
        "conservation": {
            "checked": "window",
            "bound": CONSERVATION_BOUND,
            "window": window,
            "boundary": boundary_pair,
        },
        "notes": [
            (
                "Source values are counts per 3-arcsec cell; written as persons/km2 after an "
                f"area-weighted sum into the target grid. Variant: {variant} - see "
                "docs/rasters-provenance.md for what that does to cells with no mapped buildings."
            )
        ],
    }
    return written, entry, coverage


# --------------------------------------------------------------------------- command line


def dry_run(
    extent: Extent,
    iso3: str,
    variant: str,
    year: int,
    release: str = WORLDPOP_RELEASE,
    fetch: Callable[[str], bytes] = read_url,
) -> list[str]:
    """Enumerate and validate without fetching a raster, returning the lines printed.

    How an operator sees the cost before paying it. The tile list is fetched - it is a text
    file, and without it there is nothing to validate against - but no raster is.
    """
    selection = select_tiles(extent.bbox_wgs84, fetch=fetch)
    lines = [
        f"target CRS     {extent.crs_metric}",
        f"margin         {extent.margin_m:.0f} m",
        (
            f"bbox (WGS84)   {extent.bbox_wgs84[0]:.3f} {extent.bbox_wgs84[1]:.3f} "
            f"{extent.bbox_wgs84[2]:.3f} {extent.bbox_wgs84[3]:.3f}"
        ),
        f"elevation      {selection.product}, {len(selection.tiles)} tile(s)",
    ]
    if selection.fell_back:
        lines.append(f"  fell back from GLO-30, which is missing: {', '.join(selection.missing_from_preferred)}")
    lines += [f"    {tile_url(tile, selection.product)}" for tile in selection.tiles]
    lines += [
        f"population     {worldpop_product(variant, year, release)}",
        f"    {worldpop_url(iso3, variant=variant, year=year, release=release)}",
        "",
        "Nothing was downloaded. Drop --dry-run to fetch.",
    ]
    return lines


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="fetch_rasters.py",
        description=__doc__.strip().splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "--variant and --year are required and have no default. Which variant to use is a "
            "domain decision, not an acquisition one, and the release publishes projections "
            "beside observations. See docs/rasters-provenance.md."
        ),
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="workspace config (supplies boundary and crs_metric)"
    )
    parser.add_argument("--country", required=True, help="ISO 3166-1 alpha-3 code, e.g. PLACE")
    parser.add_argument("--variant", required=True, choices=sorted(WORLDPOP_VARIANTS), help="WorldPop 100 m variant")
    parser.add_argument(
        "--year", type=int, required=True, help=f"WorldPop year, {WORLDPOP_YEARS.start}-{WORLDPOP_YEARS.stop - 1}"
    )
    parser.add_argument("--release", default=WORLDPOP_RELEASE, help=f"WorldPop release (default: {WORLDPOP_RELEASE})")
    parser.add_argument(
        "--boundary",
        type=Path,
        default=None,
        help="boundary layer to use instead of the configured one, for trying an extent",
    )
    parser.add_argument("--margin-m", type=float, default=None, help="buffer in metres (default: one grid cell)")
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="where the sidecar goes (default: beside the rasters)"
    )
    parser.add_argument("--dry-run", action="store_true", help="enumerate and validate, download nothing")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _record_failure(document: dict[str, object], sidecar_path: Path, exc: Exception) -> int:
    """Mark the run failed, write the evidence gathered so far, and return the exit code."""
    document["status"] = "failed"
    document["failure"] = str(exc)
    write_sidecar(sidecar_path, document)
    log.error("%s", exc)
    log.error("evidence written to %s", sidecar_path)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    cfg = load_config(args.config)
    extent = buffered_extent(cfg, margin_m=args.margin_m, boundary_path=args.boundary)

    try:
        validate_release(args.release)
    except (RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        return 1

    if args.dry_run:
        try:
            lines = dry_run(extent, args.country, args.variant, args.year, args.release)
        except (RuntimeError, ValueError) as exc:
            log.error("%s", exc)
            return 1
        for line in lines:
            print(line)
        return 0

    boundary_path = args.boundary or cfg.path("boundary")
    out_dir = args.out_dir or output_path(cfg, "elevation").parent
    sidecar_path = out_dir / SIDECAR_NAME
    document = _envelope(extent, boundary_path)

    with tempfile.TemporaryDirectory(prefix="landrelease-rasters-") as tmp:
        workdir = Path(tmp)
        try:
            _, document["rasters"]["elevation"] = build_elevation(extent, cfg, workdir)
            _, entry, coverage = build_population(
                extent, cfg, workdir, args.country, args.variant, args.year, args.release
            )
            document["rasters"]["population"] = entry
            document["coverage"]["population"] = coverage
        except CoverageError as exc:
            document["coverage"]["population"] = exc.coverage
            return _record_failure(document, sidecar_path, exc)
        except (RuntimeError, ValueError) as exc:
            return _record_failure(document, sidecar_path, exc)

    write_sidecar(sidecar_path, document)
    return 0


if __name__ == "__main__":
    sys.exit(main())

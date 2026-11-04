# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Vector and raster I/O helpers.

Thin, dependency-isolating wrappers around geopandas and rasterio so the rest of the
pipeline never touches those libraries directly. Every reader can optionally reproject to a
target CRS, which keeps all downstream geometry in the metric CRS declared in the config.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from pyproj import CRS
from rasterio.transform import Affine
from rasterio.windows import Window

log = logging.getLogger(__name__)

#: File extensions a vector layer may arrive as: GeoPackage and GeoJSON, nothing else (D14). **One definition,
#: imported everywhere.** Every other vector format - Shapefile, KML, GML, FlatGeobuf, ... - is converted to
#: GeoPackage before it is used. An allowlist, never a denylist: anything not listed here is not a layer.
#:
#: Comparison is always against ``path.suffix.lower()``: macOS is case-insensitive and Linux is
#: not, so a ``.GeoJSON`` that works on one machine must work on the other.
VECTOR_SUFFIXES = frozenset({".gpkg", ".geojson"})

#: Raster extensions, kept apart because a raster carries no attribute table: probing one for a
#: field would only log a failed read.
RASTER_SUFFIXES = frozenset({".tif", ".tiff"})

#: The one GDAL driver an input raster is opened with, matching :data:`RASTER_SUFFIXES`. GDAL picks a driver by a
#: file's content, not its name: without this, a ``.tif`` holding VRT XML would open as VRT and read whatever its
#: sources name - another file, or a URL.
RASTER_DRIVER = "GTiff"

#: Path prefix of GDAL's virtual file systems (``/vsicurl/``, ``/vsis3/``, ``/vsizip/``, ...).
_GDAL_VIRTUAL_PREFIX = "/vsi"


#: What a vector input's content must start with. GDAL picks a vector driver by content - OGR VRT claims any file
#: whose first kilobyte holds ``<OGRVRTDataSource``, even valid GeoJSON - so the content is checked here and the
#: driver is then forced (:func:`vector_source`).
_SQLITE_HEADER = b"SQLite format 3\x00"
#: GeoPackage's ``application_id`` at byte offset 68 of the SQLite header: 1.2 and later, 1.0, 1.1.
_GPKG_APPLICATION_IDS = (b"GPKG", b"GP10", b"GP11")
_UTF8_BOM = b"\xef\xbb\xbf"
#: Bytes read to find a GeoJSON file's first non-whitespace character.
_SNIFF_BYTES = 4096

_ACCEPTED_VECTORS = "vector inputs are GeoPackage (.gpkg) or GeoJSON (.geojson)"


class InputPathError(ValueError):
    """Raised for an input path that is not a local file in an accepted format.

    A GDAL virtual file system or URL, a directory, a vector format other than GeoPackage or GeoJSON, or a file
    whose content does not match its extension.
    """


class MissingCRSError(ValueError):
    """Raised for an input without a CRS that the config declares none for (``paths.crs``): a CRS is never guessed."""


class CRSMismatchError(ValueError):
    """Raised for an input in another CRS than the expected one, or whose CRS contradicts its ``paths.crs`` entry."""


def require_local_file(path: str | Path) -> Path:
    """``path`` as a :class:`Path`, after checking that it names a local regular file.

    The guard every input reader applies before GDAL sees a path. A config path such as
    ``/vsicurl/http://host/x.gpkg`` would otherwise make GDAL fetch it; inputs are local files only.
    Raises :class:`InputPathError` for a GDAL virtual path or a directory, and :class:`FileNotFoundError` for a
    path that does not exist, each naming the path.
    """
    path = Path(path)
    if str(path).startswith(_GDAL_VIRTUAL_PREFIX):
        raise InputPathError(
            f"{path}: GDAL virtual file systems and URLs are not accepted as inputs; name a local file instead"
        )
    if not path.exists():
        raise FileNotFoundError(f"input not found: {path}")
    if not path.is_file():
        raise InputPathError(f"{path}: not a regular file (a directory?); inputs are single files")
    return path


def vector_source(path: str | Path) -> str:
    """What to hand GDAL for a vector input: ``"GPKG:<path>"`` or ``"GeoJSON:<path>"``, after every check.

    The one way a vector file reaches GDAL. :func:`require_local_file` first; then the extension must be an
    accepted one and the content must match it (:func:`_signature_problem`); then the driver is forced by the
    prefix, so GDAL never chooses one by content. Raises :class:`InputPathError` naming the path otherwise.
    """
    path = require_local_file(path)
    driver = _DRIVERS.get(path.suffix.lower())
    if driver is None:
        raise InputPathError(
            f"{path}: {_ACCEPTED_VECTORS}; convert other vector formats (Shapefile, KML, GML, FlatGeobuf, ...) "
            "to GeoPackage first"
        )
    name = _quoted_gpkg_name(path) if driver == "GPKG" else f"{driver}:{path}"
    problem = _signature_problem(path, driver)
    if problem is not None:
        raise InputPathError(f"{path}: {problem}; {_ACCEPTED_VECTORS}")
    return name


def _quoted_gpkg_name(path: Path) -> str:
    """``GPKG:"<path>"``: GDAL splits a ``GPKG:`` name on ``:`` into file and table unless the file is quoted.

    Unquoted, ``GPKG:/data/run:2026/x.gpkg`` opens ``/data/run``, and ``GPKG:C:/x.gpkg`` opens ``C``. A path
    holding a double quote or a backslash could break or escape the quoting, so it is refused.
    """
    posix = path.as_posix()
    if '"' in posix or "\\" in posix:
        raise InputPathError(f"{path}: a GeoPackage path may not contain a double quote or a backslash; rename it")
    return f'GPKG:"{posix}"'


def _signature_problem(path: Path, driver: str) -> str | None:
    """Why ``path``'s first bytes are not those of ``driver``'s format, or ``None`` when they are."""
    with path.open("rb") as handle:
        head = handle.read(_SNIFF_BYTES)
    if driver == "GPKG":
        if not head.startswith(_SQLITE_HEADER):
            return "the content is not a GeoPackage (no SQLite header)"
        if head[68:72] not in _GPKG_APPLICATION_IDS:
            return f"the content is an SQLite database but not a GeoPackage (application_id {head[68:72]!r})"
        return None
    if not head.removeprefix(_UTF8_BOM).lstrip(b" \t\r\n").startswith(b"{"):
        return "the content is not GeoJSON (its first non-whitespace character is not '{')"
    return None


def matches_stem(candidate: Path, stem: str) -> bool:
    """True when ``candidate`` is ``stem`` plus **exactly one** extension.

    ``hazards.gpkg`` matches the stem ``hazards``; ``hazards.import.json`` does not, even
    though its suffix is ``.json`` and ``.json`` is an allowed extension. The importer writes
    that manifest beside every hazard layer it produces, so the distinction is not academic:
    without it the shipped configs refuse to load on this project's own data, and a reader is
    advised to rename or convert a file that is not a layer at all.

    One definition, two callers - ``landrelease.config.resolve_stem`` deciding what a path
    means, and ``landrelease.check.near_misses`` deciding what to tell a person about a folder.
    The rule was wrong in one of them once already; two copies would drift again.
    """
    return candidate.stem == stem


# --------------------------------------------------------------------------- vectors


def repair_geometries(gdf: gpd.GeoDataFrame, label: str = "layer") -> gpd.GeoDataFrame:
    """Drop null/empty geometries and repair invalid ones.

    Hazard polygons digitised over decades by many different organisations routinely contain
    self-intersections. GEOS refuses to union such a layer - it raises ``TopologyException`` -
    which would take down the whole sampling stage, so invalid rings are rebuilt with
    ``make_valid`` before anything else touches them.
    """
    if len(gdf) == 0:
        return gdf
    geoms = gdf.geometry
    # Tested through shapely rather than GeoSeries.notna(), which warns whenever the series
    # holds empty geometries. An empty ring is just as unusable here as a missing one.
    array = geoms.to_numpy()
    usable = ~shapely.is_missing(array) & ~shapely.is_empty(array)
    if not bool(usable.all()):
        log.warning("%s: dropping %d null/empty geometr(ies)", label, int((~usable).sum()))
        gdf = gdf[usable]
        geoms = gdf.geometry
    invalid = ~geoms.is_valid
    if invalid.any():
        log.warning("%s: repairing %d invalid geometr(ies)", label, int(invalid.sum()))
        repaired = geoms.to_numpy().copy()
        repaired[invalid.to_numpy()] = shapely.make_valid(geoms[invalid].to_numpy())
        gdf = gdf.set_geometry(gpd.GeoSeries(repaired, index=gdf.index, crs=gdf.crs))
        still_empty = gdf.geometry.is_empty
        if still_empty.any():
            log.warning("%s: dropping %d geometr(ies) that could not be repaired", label, int(still_empty.sum()))
            gdf = gdf[~still_empty]
    return gdf


def read_vec(
    path: str | Path, crs: str | None = None, repair: bool = True, assume_crs: str | None = None
) -> gpd.GeoDataFrame:
    """Read a vector file, repairing invalid geometry and optionally reprojecting to ``crs``.

    ``assume_crs`` is the CRS the config declares for this file (``paths.crs``), ``None`` when it declares none. A
    file without a CRS is read in it, and raises :class:`MissingCRSError` without one; a declaration contradicting
    the file's own CRS raises :class:`CRSMismatchError`. The CRS is never taken from ``crs``: reading lon/lat as
    metres, or one UTM zone as another, moves every geometry without an error.
    """
    path = Path(path)
    gdf = gpd.read_file(vector_source(path))
    own = _input_crs(path, gdf.crs, assume_crs)
    if gdf.crs is None:
        gdf = gdf.set_crs(own)
    if repair:
        gdf = repair_geometries(gdf, label=path.name)
    if crs is not None and str(gdf.crs) != str(crs):
        gdf = gdf.to_crs(crs)
    return gdf


def _crs_text(crs: object) -> str:
    """A CRS as its authority code where it has one (``EPSG:32642``), for messages."""
    return CRS.from_user_input(crs).to_string()


def _same_crs(a: object, b: object) -> bool:
    """Whether two CRSs are the same, compared by pyproj rather than by their spelling."""
    return CRS.from_user_input(a).equals(CRS.from_user_input(b), ignore_axis_order=True)


def _input_crs(path: Path, own: object | None, assume_crs: str | None) -> object:
    """The CRS an input is read in: its own, else the one ``paths.crs`` declares for it; never a guess."""
    if own is None and assume_crs is None:
        raise MissingCRSError(
            f"{path} has no CRS; declare it in the config as paths.crs: {{<key>: <EPSG code>}}, <key> being the "
            f"path key or paths.rasters name this file is configured under"
        )
    if own is None:
        return assume_crs
    if assume_crs is not None and not _same_crs(own, assume_crs):
        raise CRSMismatchError(
            f"{path} is in {_crs_text(own)}, but paths.crs declares {_crs_text(assume_crs)} for it: "
            f"remove that paths.crs entry or correct it"
        )
    return own


def read_field_values(path: str | Path, field: str) -> list | None:
    """Values of a single attribute, or ``None`` when the layer has no such field.

    Reads one column and no geometry, which is what makes it cheap enough to run as a
    pre-flight check rather than a full load. ``None`` and ``[]`` mean different things: no
    such field, versus a field that is present and empty.

    Returns ``None`` for anything that cannot be opened at all. The callers are guards
    deciding whether a file is safe to overwrite, and an unreadable file carries no claim
    worth honouring - the alternative, refusing on any read error, would wedge the generator
    behind a truncated leftover with no way out but a manual delete.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        source = vector_source(path)
    except (InputPathError, OSError) as exc:
        log.warning("%s is not read while checking for %r: %s", path.name, field, exc)
        return None
    try:
        frame = gpd.read_file(source, columns=[field], ignore_geometry=True)
    except (TypeError, ValueError):
        # An engine that does not accept `columns=`; fall back to a full read.
        try:
            frame = gpd.read_file(source)
        except Exception:  # noqa: BLE001 - see docstring: unreadable means "no claim"
            log.warning("%s could not be read while checking for %r", path.name, field)
            return None
    except Exception:  # noqa: BLE001 - see docstring
        log.warning("%s could not be read while checking for %r", path.name, field)
        return None
    if field not in frame.columns:
        return None
    return frame[field].tolist()


def write_vec(gdf: gpd.GeoDataFrame, path: str | Path, **kwargs) -> Path:
    """Write a GeoDataFrame, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    driver = kwargs.pop("driver", _driver_for(path))
    gdf.to_file(path, driver=driver, **kwargs)
    return path


#: GDAL driver per extension: the driver a vector file is written with, and the one forced when it is read
#: (:func:`vector_source`). Every key here must be an allowed suffix, which a test asserts, so a new suffix cannot
#: arrive with no driver behind it.
_DRIVERS = {".gpkg": "GPKG", ".geojson": "GeoJSON"}


def _driver_for(path: Path) -> str:
    """GDAL driver for a path's extension, defaulting to GeoPackage for anything unlisted."""
    return _DRIVERS.get(path.suffix.lower(), "GPKG")


# --------------------------------------------------------------------------- rasters


def write_raster(path: str | Path, array: np.ndarray, transform: Affine, crs: str, nodata: float | None = None) -> Path:
    """Write a single-band float32 raster."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(array, dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(array, 1)
    return path


@contextmanager
def open_raster(
    path: str | Path, expected_crs: str | None = None, assume_crs: str | None = None
) -> Iterator[rasterio.io.DatasetReader]:
    """Open an input raster with the rules every raster reader applies: the input guard and :data:`RASTER_DRIVER`.

    One place for those rules, shared by the readers below and by ``check``, so ``check`` refuses exactly what a
    run would refuse. A file that is not a GeoTIFF - whatever its name - raises ``RasterioIOError``.

    With ``expected_crs`` (the working CRS) the raster's CRS must equal it, compared by pyproj:
    :class:`CRSMismatchError` otherwise, since working-CRS coordinates sampled from another CRS read the wrong
    place, or nothing. A raster without a CRS is taken to be in ``assume_crs`` (its ``paths.crs`` entry) and raises
    :class:`MissingCRSError` without one. Without ``expected_crs`` nothing is compared.
    """
    path = require_local_file(path)
    with rasterio.open(path, driver=RASTER_DRIVER) as src:
        if expected_crs is not None:
            own = _input_crs(path, src.crs, assume_crs)
            if not _same_crs(own, expected_crs):
                raise CRSMismatchError(
                    f"{path} is in {_crs_text(own)}, the working CRS is {_crs_text(expected_crs)}: "
                    f"re-run fetch_rasters or reproject the raster"
                )
        yield src


def sample_raster(
    path: str | Path,
    xy: Sequence[tuple[float, float]],
    expected_crs: str | None = None,
    assume_crs: str | None = None,
) -> np.ndarray:
    """Sample band-1 raster values at the given ``(x, y)`` coordinates.

    Points outside the raster (or on nodata) are returned as ``np.nan``. The raster is opened, and so checked,
    even when there is nothing to sample; ``expected_crs`` and ``assume_crs`` as for :func:`open_raster`.
    """
    coords: list[tuple[float, float]] = [(float(x), float(y)) for x, y in xy]
    with open_raster(path, expected_crs, assume_crs) as src:
        if not coords:
            return np.empty(0, dtype="float64")
        nodata = src.nodata
        values = np.array([v[0] for v in src.sample(coords)], dtype="float64")
    if nodata is not None:
        values = np.where(values == nodata, np.nan, values)
    return values


def read_raster(path: str | Path) -> tuple[np.ndarray, Affine, str | None]:
    """Read band-1 of a raster as ``(array, transform, crs)`` with nodata as NaN."""
    with open_raster(path) as src:
        array = src.read(1).astype("float64")
        if src.nodata is not None:
            array = np.where(array == src.nodata, np.nan, array)
        crs = str(src.crs) if src.crs is not None else None
        return array, src.transform, crs


def raster_grid(
    path: str | Path, expected_crs: str | None = None, assume_crs: str | None = None
) -> tuple[int, int, Affine]:
    """``(height, width, transform)`` of a raster, without reading its pixels.

    CRS keywords as for :func:`open_raster`.
    """
    with open_raster(path, expected_crs, assume_crs) as src:
        return src.height, src.width, src.transform


def read_band_rows(
    path: str | Path, start: int, stop: int, expected_crs: str | None = None, assume_crs: str | None = None
) -> np.ndarray:
    """Rows ``[start, stop)`` of band 1 as float64 with nodata as NaN: :func:`read_raster`'s rule on a window.

    CRS keywords as for :func:`open_raster`.
    """
    with open_raster(path, expected_crs, assume_crs) as src:
        array = src.read(1, window=Window(0, start, src.width, stop - start)).astype("float64")
        if src.nodata is not None:
            array = np.where(array == src.nodata, np.nan, array)
        return array


def transform_from_bounds(bounds: Iterable[float], width: int, height: int) -> Affine:
    """Build an affine transform mapping pixel indices to ``(minx, miny, maxx, maxy)``."""
    minx, miny, maxx, maxy = (float(b) for b in bounds)
    return rasterio.transform.from_bounds(minx, miny, maxx, maxy, width, height)

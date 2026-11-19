# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest fixtures.

Adds the ``src`` layout to ``sys.path`` so the tests run without an editable install, and
builds a small, fast configuration whose artifacts live entirely inside a temp directory.
The scene is written in a real UTM zone (as the shipped config is), so the tests exercise the
same CRS-resolution path as production rather than a flat-plane special case.

No test reaches the network: a guard fails any test that connects off this machine or asks DNS for a name, GDAL's
libcurl, which bypasses Python sockets, is sent to a loopback port nothing listens on, and PROJ's network is off.
"""

from __future__ import annotations

import functools
import ipaddress
import json
import os
import socket
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pyproj.network
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from landrelease.config import Config

#: The inherited pilot repository under `inherited/` (unpublished, PROVENANCE.md), named here and nowhere else. The
#: folder name is neutral on purpose; a checkout that holds the material renames its local folder to match.
INHERITED_PILOT = ROOT / "inherited" / "chm_pilot"

#: The pilot's script paths and the file names and marker columns of its fabricated corpus are CHM's (publication
#: plan, item 2): they are read from the private JSON file this variable names, as `LANDRELEASE_GUARD_TERMS` is read.
INHERITED_NAMES_ENV = "LANDRELEASE_INHERITED_NAMES"
#: The keys of that file: the two pilot scripts (relative to its `scripts/` folder), the corpus as
#: `{file name: [geometry type, [marker columns]]}`, the merge script's inputs as `{name it expects: corpus file}`, and
#: the corpus file each script's guarded read is tried on.
INHERITED_NAMES_KEYS = (
    "merge_script",
    "inventory_script",
    "fixture_shapes",
    "merge_sources",
    "merge_read",
    "inventory_read",
)


def inherited_names() -> dict | None:
    """The names file's content, or `None` when `INHERITED_NAMES_ENV` is unset. A file that is named but missing or
    incomplete is an error, not a skip: whoever set the variable asked for these tests to run."""
    name = os.environ.get(INHERITED_NAMES_ENV)
    if not name:
        return None
    path = Path(name).expanduser()
    if not path.is_file():
        raise ValueError(f"{INHERITED_NAMES_ENV} names a file that does not exist")
    names = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in INHERITED_NAMES_KEYS if not isinstance(names, dict) or key not in names]
    if missing:
        raise ValueError(f"{INHERITED_NAMES_ENV}: the file lacks {', '.join(missing)}")
    return names


#: A 20 x 20 km scene over central Afghanistan, large enough for the 2000 m hard buffers.
SCENE_CRS = "EPSG:32642"
SCENE_BOUNDS = [400000.0, 3700000.0, 420000.0, 3720000.0]

#: Where GDAL's libcurl is sent in a test: TCP 9 (discard) on loopback, a port nothing listens on.
CLOSED_LOOPBACK_PROXY = "http://127.0.0.1:9"
LOOPBACK_NAMES = frozenset({"localhost", "localhost."})


def _ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _stays_on_this_machine(family: int, address: object) -> bool:
    """False for an internet address off this machine, and for a host name, which would be resolved first."""
    if family not in (socket.AF_INET, socket.AF_INET6):
        return True
    host = address[0]
    ip = _ip_literal(host)
    return host.lower() in LOOPBACK_NAMES if ip is None else ip.is_loopback


def _needs_no_dns(host: str | bytes | None) -> bool:
    """True for no host at all, a loopback name and an IP literal: none of them is a question for a name server."""
    if not host:
        return True
    name = host.decode("ascii", "replace") if isinstance(host, bytes) else host
    return name.lower() in LOOPBACK_NAMES or _ip_literal(name) is not None


def _refuse(refused: list[str], target: object, what: str) -> None:
    refused.append(str(target))
    pytest.fail(f"a test opened {what} {target}")


def _guarded_connect(connect: Callable, refused: list[str]) -> Callable:
    @functools.wraps(connect)
    def guarded(sock: socket.socket, address: object) -> object:
        if not _stays_on_this_machine(sock.family, address):
            _refuse(refused, address, "a non-loopback connection to")
        return connect(sock, address)

    return guarded


def _guarded_lookup(lookup: Callable, refused: list[str]) -> Callable:
    @functools.wraps(lookup)
    def guarded(host: str | bytes | None, *args: object, **kwargs: object) -> object:
        if not _needs_no_dns(host):
            _refuse(refused, host, "a DNS lookup of")
        return lookup(host, *args, **kwargs)

    return guarded


@pytest.fixture(scope="session", autouse=True)
def _refused_connections() -> Iterator[list[str]]:
    """Refuse every non-loopback connection and DNS lookup for the whole session, and hold what was refused.

    A proxy from the environment is removed: Python would connect to it on loopback and pass the guard. The refusal is
    `pytest.fail`, a `BaseException`, so the `except OSError` around a fetch cannot turn it into an expected failure.
    """
    refused: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        for name in [name for name in os.environ if name.lower().endswith("_proxy")]:
            patch.delenv(name)
        patch.setenv("GDAL_HTTP_PROXY", CLOSED_LOOPBACK_PROXY)
        patch.setenv("GDAL_HTTPS_PROXY", CLOSED_LOOPBACK_PROXY)
        patch.setenv("PROJ_NETWORK", "OFF")  # for child processes; this one has read the variable already (measured)
        pyproj.network.set_network_enabled(active=False)
        for method in ("connect", "connect_ex"):
            patch.setattr(socket.socket, method, _guarded_connect(getattr(socket.socket, method), refused))
        for lookup in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
            patch.setattr(socket, lookup, _guarded_lookup(getattr(socket, lookup), refused))
        yield refused


@pytest.fixture(autouse=True)
def refused_connections(_refused_connections: list[str]) -> Iterator[list[str]]:
    """Fail the test after the fact as well, for a refusal raised in a thread or caught by a bare handler."""
    yield _refused_connections
    if _refused_connections:
        targets = ", ".join(_refused_connections)
        _refused_connections.clear()
        pytest.fail(f"a test reached for the network: {targets}")


def _small_config_dict() -> dict:
    """A miniature but complete config for fast tests."""
    return {
        "project": {"name": "test", "seed": 7, "crs_metric": "auto"},
        "paths": {
            "boundary": "data/raw/boundary.gpkg",
            "hazards": "data/raw/hazards.gpkg",
            "roads": "data/raw/roads.gpkg",
            "waterways": "data/raw/waterways.gpkg",
            "buildings": "data/raw/buildings.gpkg",
            "financial": "data/raw/financial.gpkg",
            "education": "data/raw/education.gpkg",
            "airports": "data/raw/airports.gpkg",
            "health": "data/raw/health.gpkg",
            "control_areas": "data/raw/control_areas.gpkg",
            "conflicts": "data/raw/conflicts.gpkg",
            "elevation": "data/raw/elevation.tif",
            "population": "data/raw/population.tif",
            "samples": "data/processed/samples.parquet",
            "features": "data/processed/features.parquet",
            "models": "data/outputs/models",
            "predictions": "data/outputs/predictions.gpkg",
            "metrics": "data/outputs/metrics.json",
            "experiments": "data/outputs/experiments.json",
        },
        "sampling": {
            "positives_per_polygon": 4,
            "negatives_per_positive": 2,
            "strategy": "hybrid",
            "hard_buffers_m": [100, 500, 2000],
            "hard_mode": "ring_line",
            "ring_spacing_m": 25,
            "random_fraction": 0.3,
            "exclusion_buffer_m": 25,
        },
        "features": {
            "feature_set": "expanded",
            "compute_slope": True,
            "slope_units": "percent",
            "layers": {
                "buildings": {"base": True},
                "roads": {"base": True},
                "waterways": {"base": True},
                "border": {"path_key": "boundary", "geometry": "boundary", "base": True},
                "financial": {"optional": True},
                "education": {"type_field": "amenity", "optional": True},
                "airports": {"type_field": "aeroway", "optional": True},
                "health": {"type_field": "amenity", "optional": True},
                "control_areas": {"type_field": "authority", "optional": True},
                "conflicts": {"value_fields": {"conflict_deaths": "best"}, "optional": True},
            },
            "rasters": {"elevation": {"base": True}, "population": {"base": True}},
        },
        "graph": {"k": 5, "weight": "inverse", "weight_scale_m": 500},
        "models": {
            "enabled": ["random_forest"],
            "random_forest": {
                "n_estimators": 60,
                "max_depth": None,
                "min_samples_leaf": 2,
                "n_jobs": 1,
                "class_weight": "balanced",
            },
            "logistic_regression": {"max_iter": 500, "class_weight": "balanced"},
            "fnn": {"hidden": [16, 8], "epochs": 40, "patience": 10, "batch_size": 32},
            "gnn": {"hidden_pre": [16], "gcn_hidden": 16, "hidden_post": [8], "epochs": 40, "patience": 10},
            "gnn_weighted": {"hidden_pre": [16], "gcn_hidden": 16, "hidden_post": [8], "epochs": 40, "patience": 10},
        },
        "evaluation": {
            "n_splits": 3,
            "block_size_m": 2000,
            "strategy_matrix": True,
            "risk_thresholds": [0.1, 0.2, 0.4, 0.6],
        },
        "predict": {"grid_resolution_m": 2000, "chunk_size": 200},
        "synthetic": {
            "crs": SCENE_CRS,
            "bounds": SCENE_BOUNDS,
            "n_hazards": 12,
            "n_roads": 5,
            "n_waterways": 3,
            "n_buildings": 60,
            "n_pois": 12,
            "n_conflicts": 25,
            "n_control_areas": 6,
            "raster_size": 80,
        },
    }


@pytest.fixture
def cfg(tmp_path) -> Config:
    """A fresh :class:`Config` rooted in a temp directory (no data generated yet)."""
    return Config.from_dict(_small_config_dict(), root=tmp_path)


@pytest.fixture
def scene(cfg) -> Config:
    """A config whose synthetic raw layers have already been generated."""
    from landrelease import synthetic

    synthetic.generate(cfg)
    return cfg


@pytest.fixture
def featured(scene):
    """A scene taken through sampling and feature generation, returning ``(cfg, features)``."""
    from landrelease import features as F
    from landrelease import sampling

    samples = sampling.build_samples(scene)
    return scene, F.build_features(scene, samples)


@pytest.fixture
def disguised_vrt():
    """A factory writing GDAL VRT XML that points at ``source`` under ``path`` - a `.tif` name, VRT content.

    GDAL picks a driver by content, not by extension, so without a driver restriction such a file opens as VRT and
    reads whatever its source names. ``source`` must be a real GeoTIFF; the VRT copies its grid and CRS.
    """
    import rasterio

    def write(path: Path, source: Path) -> Path:
        with rasterio.open(source) as src:
            transform = ",".join(repr(v) for v in src.transform.to_gdal())
            width, height, crs = src.width, src.height, src.crs.to_string()
        path.write_text(
            f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}"><SRS>{crs}</SRS>'
            f"<GeoTransform>{transform}</GeoTransform>"
            '<VRTRasterBand dataType="Float32" band="1"><SimpleSource>'
            f'<SourceFilename relativeToVRT="0">{source}</SourceFilename><SourceBand>1</SourceBand>'
            "</SimpleSource></VRTRasterBand></VRTDataset>"
        )
        return path

    return write


@pytest.fixture
def stem_cfg(tmp_path) -> Config:
    """The same scene, declared by extension-less stem instead of by filename.

    Kept beside the suffixed `cfg`/`scene` fixtures rather than replacing them: those now prove
    that a config naming a file still gets exactly that file, and this one exercises resolution.
    """
    from landrelease.config import INPUT_KEYS

    data = _small_config_dict()
    # Inputs only. Stripping an output's extension would have `predictions` written as a
    # GeoPackage named `predictions`, which GDAL warns about and no reader would find.
    data["paths"] = {
        key: str(Path(value).with_suffix("")) if key in INPUT_KEYS else value for key, value in data["paths"].items()
    }
    return Config.from_dict(data, root=tmp_path)


def skip_unless_readable(path: Path, what: str) -> None:
    """Skip the calling test unless ``path`` exists and can be read, naming which of the two it is not.

    For tests that read the checkout's own unpublished data. ``Path.exists`` answers False both
    for a missing path and for one a permission denies, so a denied read would skip as "not
    present"; and a path that stats but cannot be opened would error rather than skip.
    """
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        pytest.skip(f"{what} not present at {path}")
    except PermissionError as exc:
        pytest.skip(f"{what} at {path} cannot be read: {exc.strerror}")
    try:
        if stat.S_ISDIR(mode):
            os.listdir(path)
        else:
            path.open("rb").close()
    except PermissionError as exc:
        pytest.skip(f"{what} at {path} exists but cannot be read: {exc.strerror}")

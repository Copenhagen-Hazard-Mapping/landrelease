# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The raster script's guards: a tile cap, source digests, its own TLS context and relative sidecar paths.

**Nothing here touches the network.** Tile lists, downloads and ``urlopen`` are stubs; sources are small local
rasters written into ``tmp_path``. Kept apart from ``test_fetch_rasters.py``, which is past the test-module length
limit.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import socket
import ssl
import sys
from pathlib import Path

import certifi
import geopandas as gpd
import numpy as np
import pyogrio.errors
import pytest
import rasterio
import yaml
from rasterio.transform import from_bounds
from shapely.geometry import box

from landrelease import io
from landrelease.paths import shown

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "fetch_rasters.py"
NINE_TILE_BBOX = (44.2, 34.8, 46.3, 36.4)
POPULATION_ARGS = ["--country", "XAA", "--variant", "constrained", "--year", "2020"]


@pytest.fixture(scope="module")
def fr():
    """The script as a module, loaded by path as `tests/test_fetch_rasters.py` loads it."""
    spec = importlib.util.spec_from_file_location("fetch_rasters", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fetch_rasters"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _no_cached_tile_lists(fr):
    fr.forget_tile_lists()
    yield
    fr.forget_tile_lists()


def _config_path(cfg) -> Path:
    """The fixture config on disk, so `main` loads it the way an operator would."""
    directory = cfg.root / "configs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.yaml"
    payload = {
        "project": dataclasses.asdict(cfg.project),
        "paths": {
            key: {name: str(path) for name, path in value.items()} if isinstance(value, dict) else str(value)
            for key, value in dataclasses.asdict(cfg.paths).items()
        },
        "predict": dataclasses.asdict(cfg.predict),
    }
    path.write_text(yaml.safe_dump(payload))
    return path


def _write_raster(path: Path, bounds, size: int, value: float, nodata: float | None = None) -> Path:
    array = np.full((size, size), value, dtype="float32")
    profile = {"driver": "GTiff", "height": size, "width": size, "count": 1, "dtype": "float32"}
    profile |= {"crs": "EPSG:4326", "transform": from_bounds(*bounds, size, size), "nodata": nodata}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)
    return path


def _tile_square(tile: str) -> tuple[int, int, int, int]:
    token_lat, token_lon = tile.split("_")[4], tile.split("_")[6]
    lat = int(token_lat[1:]) * (1 if token_lat[0] == "N" else -1)
    lon = int(token_lon[1:]) * (1 if token_lon[0] == "E" else -1)
    return (lon, lat, lon + 1, lat + 1)


def _local_tiles(fr, written: dict[str, bytes]):
    """A `download_tiles` writing each tile as a small local raster and remembering its bytes."""

    def download_tiles(selection, destination):
        paths, urls = [], []
        for tile in selection.tiles:
            path = _write_raster(destination / f"{tile}.tif", _tile_square(tile), 120, 100.0)
            written[fr.tile_url(tile, selection.product)] = path.read_bytes()
            paths.append(path)
            urls.append(fr.tile_url(tile, selection.product))
        return paths, urls

    return download_tiles


def _local_population(fr, extent, written: dict[str, bytes]):
    """A `download` writing a 3-arcsec count raster over the extent, padded, and remembering its bytes."""
    minx, miny, maxx, maxy = extent.bbox_wgs84
    bounds = (minx - 0.05, miny - 0.05, minx - 0.05 + 0.4, miny - 0.05 + 0.4)
    assert bounds[2] > maxx and bounds[3] > maxy

    def download(url, destination):
        path = _write_raster(destination, bounds, 480, 2.0, nodata=-99999.0)
        written[url] = path.read_bytes()
        return path

    return download


def _fetchable_scene(fr, scene, monkeypatch) -> dict[str, bytes]:
    """Stub every network seam of an elevation and population run over the scene; returns the bytes written."""
    extent = fr.buffered_extent(scene)
    written: dict[str, bytes] = {}
    wanted = frozenset(fr.enumerate_tiles(extent.bbox_wgs84, "GLO-30"))
    monkeypatch.setattr(fr, "validate_release", lambda release: (release,))
    monkeypatch.setattr(fr, "tile_list", lambda product="GLO-30", fetch=None: wanted)
    monkeypatch.setattr(fr, "download_tiles", _local_tiles(fr, written))
    monkeypatch.setattr(fr, "download", _local_population(fr, extent, written))
    return written


# --------------------------------------------------------------------------- 7a. tile cap (L-12)


def _large_run(fr, scene, tmp_path, monkeypatch) -> tuple[list[str], list[str]]:
    """A `main` argv over an 18 x 12 degree box whose every tile the stubbed list publishes."""
    large = tmp_path / "large.geojson"
    io.write_vec(gpd.GeoDataFrame(geometry=[box(60.0, 25.0, 78.0, 37.0)], crs="EPSG:4326"), large)
    wanted = fr.enumerate_tiles(fr.buffered_extent(scene, boundary_path=large).bbox_wgs84, "GLO-30")
    monkeypatch.setattr(fr, "validate_release", lambda release: (release,))
    monkeypatch.setattr(fr, "tile_list", lambda product="GLO-30", fetch=None: frozenset(wanted))
    argv = ["--config", str(_config_path(scene)), *POPULATION_ARGS, "--boundary", str(large)]
    return [*argv, "--out-dir", str(tmp_path / "out")], wanted


def test_a_selection_above_the_cap_fails_before_any_download(fr, scene, tmp_path, monkeypatch):
    argv, wanted = _large_run(fr, scene, tmp_path, monkeypatch)
    assert len(wanted) > fr.MAX_TILES_DEFAULT == 150

    def must_not_download(*args, **kwargs):  # pragma: no cover - asserts it is not reached
        raise AssertionError("downloaded despite a selection above the cap")

    monkeypatch.setattr(fr, "download_tiles", must_not_download)
    monkeypatch.setattr(fr, "download", must_not_download)

    assert fr.main(argv) == 1
    document = json.loads((tmp_path / "out" / fr.SIDECAR_NAME).read_text())
    assert document["status"] == "failed" and document["rasters"] == {}
    failure = document["failure"]
    assert f"{len(wanted)} tiles" in failure and "GLO-30" in failure, failure
    assert "cap of 150" in failure and "--max-tiles" in failure, failure


@pytest.mark.parametrize("extra", [0, 1], ids=["cap-equal-to-the-count", "cap-above-the-count"])
def test_max_tiles_at_or_above_the_count_lets_the_download_start(fr, scene, tmp_path, monkeypatch, extra):
    argv, wanted = _large_run(fr, scene, tmp_path, monkeypatch)
    started = []

    def download_tiles(selection, destination):
        started.append(len(selection.tiles))
        raise RuntimeError("stub: the download started")

    monkeypatch.setattr(fr, "download_tiles", download_tiles)

    assert fr.main([*argv, "--max-tiles", str(len(wanted) + extra)]) == 1
    assert started == [len(wanted)]
    document = json.loads((tmp_path / "out" / fr.SIDECAR_NAME).read_text())
    assert document["failure"] == "stub: the download started"


@pytest.mark.parametrize("value", ["0", "-3", "1.5", "many"])
def test_max_tiles_must_be_a_positive_integer(fr, value):
    with pytest.raises(SystemExit):
        fr._parse_args(["--config", "run.yaml", *POPULATION_ARGS, "--max-tiles", value])


def test_max_tiles_defaults_to_the_cap(fr):
    assert fr._parse_args(["--config", "run.yaml", *POPULATION_ARGS]).max_tiles == fr.MAX_TILES_DEFAULT


def _nine_tile_dry_run(fr, max_tiles: int) -> str:
    extent = fr.Extent(crs_metric="EPSG:32638", margin_m=250.0, boundary=None, bbox_wgs84=NINE_TILE_BBOX)
    listing = "\n".join(fr.enumerate_tiles(NINE_TILE_BBOX, "GLO-30")).encode()
    lines = fr.dry_run(extent, "XAA", "constrained", 2020, fetch=lambda url: listing, max_tiles=max_tiles)
    return "\n".join(lines)


def test_a_dry_run_prints_the_count_against_the_cap(fr):
    within = _nine_tile_dry_run(fr, 150)
    assert "GLO-30, 9 tile(s), cap 150" in within and "above the cap" not in within
    above = _nine_tile_dry_run(fr, 8)
    assert "GLO-30, 9 tile(s), cap 8" in above
    assert "above the cap: a fetch would refuse; raise it with --max-tiles" in above


# --------------------------------------------------------------------------- 7b. source digests (L-12)


def test_the_sidecar_lists_the_sha256_of_every_downloaded_source(fr, scene, tmp_path, monkeypatch):
    written = _fetchable_scene(fr, scene, monkeypatch)
    out = tmp_path / "out"
    assert fr.main(["--config", str(_config_path(scene)), *POPULATION_ARGS, "--out-dir", str(out)]) == 0

    rasters = json.loads((out / fr.SIDECAR_NAME).read_text())["rasters"]
    for name in ("elevation", "population"):
        sources = rasters[name]["sources"]
        assert [source["url"] for source in sources] == rasters[name]["urls"], name
        for source in sources:
            blob = written[source["url"]]
            assert source == {"url": source["url"], "sha256": hashlib.sha256(blob).hexdigest(), "size_bytes": len(blob)}
    assert len(rasters["elevation"]["sources"]) == len(rasters["elevation"]["tiles"]) == 2
    assert len(rasters["population"]["sources"]) == 1


# --------------------------------------------------------------------------- 7c. own TLS context (L-13)


@pytest.fixture
def tls(fr, monkeypatch):
    """The builder with an empty cache and no `SSL_CERT_FILE` from the caller's environment."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    fr._tls_context.cache_clear()
    yield fr._tls_context
    fr._tls_context.cache_clear()


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = [body, b""]

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body.pop(0) if self._body else b""


def _recording_urlopen(fr, monkeypatch) -> list[dict]:
    calls: list[dict] = []

    def urlopen(url, **kwargs):
        calls.append(kwargs)
        return _Response(b"body")

    monkeypatch.setattr(fr.urllib.request, "urlopen", urlopen)
    return calls


def test_read_url_passes_the_modules_own_context(fr, tls, monkeypatch):
    calls = _recording_urlopen(fr, monkeypatch)
    assert fr.read_url("https://example.invalid/list.txt") == b"body"
    assert len(calls) == 1 and calls[0]["context"] is tls()


def test_download_passes_the_modules_own_context(fr, tls, monkeypatch, tmp_path):
    calls = _recording_urlopen(fr, monkeypatch)
    fr.download("https://example.invalid/tile.tif", tmp_path / "tile.tif")
    assert (tmp_path / "tile.tif").read_bytes() == b"body"
    assert len(calls) == 1 and calls[0]["context"] is tls()


_NOT_HTTPS = ["http://example.invalid/x", "file:///etc/hosts", "ftp://example.invalid/x", "example.invalid/x"]


@pytest.mark.parametrize("url", _NOT_HTTPS)
def test_read_url_refuses_a_scheme_other_than_https_before_urlopen(fr, monkeypatch, url):
    calls = _recording_urlopen(fr, monkeypatch)
    with pytest.raises(ValueError, match="only https"):
        fr.read_url(url)
    assert calls == []


@pytest.mark.parametrize("url", _NOT_HTTPS)
def test_download_refuses_a_scheme_other_than_https_before_urlopen(fr, monkeypatch, tmp_path, url):
    calls = _recording_urlopen(fr, monkeypatch)
    with pytest.raises(ValueError, match="only https"):
        fr.download(url, tmp_path / "out" / "tile.tif")
    assert calls == []
    assert not (tmp_path / "out").exists(), "refused before the destination directory is made"


def _common_names(context: ssl.SSLContext) -> set[str]:
    return {
        value for cert in context.get_ca_certs() for rdn in cert["subject"] for key, value in rdn if key == "commonName"
    }


def test_without_ssl_cert_file_the_context_trusts_certifi_and_not_the_withdrawn_root(fr, tls):
    context = tls()
    bundle = Path(certifi.where()).read_text(encoding="ascii")
    assert len(context.get_ca_certs()) == bundle.count("-----BEGIN CERTIFICATE-----")
    assert "emSign ECC Root CA - G3" not in _common_names(context)
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert tls() is context, "built once and cached"


def test_ssl_cert_file_wins_when_set(fr, tls, monkeypatch, tmp_path):
    bundle = Path(certifi.where()).read_text(encoding="ascii")
    end = "-----END CERTIFICATE-----"
    first = bundle[bundle.index("-----BEGIN CERTIFICATE-----") : bundle.index(end) + len(end)]
    own = tmp_path / "own-bundle.pem"
    own.write_text(first + "\n", encoding="ascii")
    monkeypatch.setenv("SSL_CERT_FILE", str(own))

    certs = tls().get_ca_certs()
    expected = ssl.create_default_context(cafile=str(own)).get_ca_certs()
    assert len(certs) == 1 and certs == expected


# --------------------------------------------------------------------------- 7d. relative sidecar paths (L-14)


def _absolute_forms(path: Path) -> set[str]:
    return {str(path), str(path.resolve()), path.as_posix(), path.resolve().as_posix()}


def test_a_sidecar_written_in_a_workspace_holds_no_absolute_path_of_it(fr, scene, monkeypatch):
    _fetchable_scene(fr, scene, monkeypatch)
    assert fr.main(["--config", str(_config_path(scene)), *POPULATION_ARGS]) == 0

    sidecar = fr.output_path(scene, "elevation").parent / fr.SIDECAR_NAME
    text = sidecar.read_text()
    assert not [form for form in _absolute_forms(scene.root) if form in text]
    document = json.loads(text)
    assert document["boundary"]["path"] == shown(scene.path("boundary"), scene.root)
    assert not document["boundary"]["path"].startswith(("/", "<outside>"))
    for entry in document["rasters"].values():
        assert (scene.root / entry["written"]).is_file(), entry["written"]


def test_a_boundary_outside_the_workspace_is_recorded_by_name_only(fr, scene, tmp_path_factory):
    elsewhere = tmp_path_factory.mktemp("elsewhere") / "province.geojson"
    io.write_vec(io.read_vec(scene.path("boundary")), elsewhere)
    document = fr._envelope(fr.buffered_extent(scene, boundary_path=elsewhere), elsewhere, scene.root)
    assert document["boundary"]["path"] == "<outside>/province.geojson"


# --------------------------------------------------------------------------- 0.4: config and extent errors (L-12)


def test_a_missing_config_returns_1(fr, tmp_path):
    assert fr.main(["--config", str(tmp_path / "configs" / "absent.yaml"), *POPULATION_ARGS]) == 1


def test_a_config_with_a_bounds_error_returns_1_with_the_config_s_message(fr, tmp_path, caplog):
    path = tmp_path / "configs" / "run.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("predict: {grid_resolution_m: 5}\n")
    assert fr.main(["--config", str(path), *POPULATION_ARGS]) == 1
    assert "predict.grid_resolution_m must be >= 10" in caplog.text


def test_a_boundary_that_does_not_exist_returns_1(fr, scene, tmp_path):
    argv = ["--config", str(_config_path(scene)), *POPULATION_ARGS, "--boundary", str(tmp_path / "absent.gpkg")]
    assert fr.main(argv) == 1


@pytest.mark.parametrize(
    "text",
    ["graph: &g {k: 7}\npredict: *g\n", "predict: {grid_resolution_m: [\n"],
    ids=["alias", "syntax-error"],
)
def test_a_config_with_an_alias_or_a_yaml_syntax_error_returns_1(fr, tmp_path, text):
    path = tmp_path / "configs" / "run.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    assert fr.main(["--config", str(path), *POPULATION_ARGS]) == 1


# --------------------------------------------------------------------------- the network guards of conftest.py

#: TEST-NET-1 (RFC 5737): an address that is never in use, so a guard that failed would reach no real host.
UNROUTABLE = "192.0.2.1"


def test_a_non_loopback_connection_fails_the_test_and_loopback_does_not(fr, refused_connections):
    """`read_url` catches `OSError`: the refusal has to pass through that handler, or a fetch would just "fail"."""
    with pytest.raises(pytest.fail.Exception, match="non-loopback"):
        socket.create_connection((UNROUTABLE, 443), timeout=1)
    with pytest.raises(pytest.fail.Exception, match="non-loopback"):
        fr.read_url(f"https://{UNROUTABLE}/tileList.txt")
    assert len(refused_connections) == 2
    refused_connections.clear()

    with pytest.raises(OSError):  # past the guard: nothing listens there, or the sandbox denies it
        socket.create_connection(("127.0.0.1", 9), timeout=1)
    assert refused_connections == []


def test_a_dns_lookup_of_a_name_fails_the_test_and_loopback_names_and_ip_literals_do_not(fr, refused_connections):
    """`.invalid` (RFC 6761) never resolves. Through `read_url` the refusal again has to pass its `OSError` handler."""
    name = "guard-probe.invalid"
    for lookup in (socket.getaddrinfo, socket.gethostbyname_ex):
        with pytest.raises(pytest.fail.Exception, match="DNS lookup"):
            lookup(name, *([443] if lookup is socket.getaddrinfo else []))
    with pytest.raises(pytest.fail.Exception, match="DNS lookup"):
        fr.read_url(f"https://{name}/tileList.txt")
    assert refused_connections == [name] * 3
    refused_connections.clear()

    for allowed in ("localhost", "127.0.0.1", "::1", UNROUTABLE):
        assert socket.getaddrinfo(allowed, 9)
    assert refused_connections == []


def test_every_gdal_read_keeps_tls_verification_on_whatever_the_environment_says(fr, monkeypatch):
    """The index goes through pyogrio's own GDAL, the tiles through rasterio's: each has to get the options itself."""
    monkeypatch.setenv("GDAL_HTTP_UNSAFESSL", "YES")
    seen = []

    def read_file(_url, bbox):
        seen.extend(pyogrio.get_gdal_config_option(key) for key in ("GDAL_HTTP_UNSAFESSL", "AWS_HTTPS"))
        return bbox

    monkeypatch.setattr(fr.gpd, "read_file", read_file)
    assert fr.read_ndvi_index((0.0, 0.0, 1.0, 1.0)) == (0.0, 0.0, 1.0, 1.0)
    assert seen == ["NO", "YES"]
    assert pyogrio.get_gdal_config_option("GDAL_HTTP_UNSAFESSL") == "YES"  # back to the environment: scoped to the read

    with rasterio.Env(**fr._S3_ENV):
        assert rasterio.env.getenv()["GDAL_HTTP_UNSAFESSL"] == "NO"


def test_the_three_gdal_reads_end_at_the_closed_loopback_proxy(fr, monkeypatch, capfd):
    """libcurl bypasses the socket guard. The error names the proxy it dialled; port 443 shows the reads are https."""
    with rasterio.Env(**fr._S3_ENV, AWS_REGION=fr.LULC_REGION):
        for open_tile in (fr.open_lulc_tile, fr.open_ndvi_tile):
            with pytest.raises(rasterio.errors.RasterioIOError, match=r"port 443 via 127\.0\.0\.1"):
                open_tile("absent.tif")

    monkeypatch.setenv("CPL_DEBUG", "ON")
    monkeypatch.setenv("CPL_CURL_VERBOSE", "YES")
    with pytest.raises(pyogrio.errors.DataSourceError):
        fr.read_ndvi_index((0.0, 0.0, 1.0, 1.0))
    assert "port 443 via 127.0.0.1" in capfd.readouterr().err

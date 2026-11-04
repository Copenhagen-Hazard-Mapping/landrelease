# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Acquisition of the remote-sensing rasters: land-cover class shares and NDVI percentiles.

Nothing here touches the network. Bucket listings, the NDVI grid index and the tiles themselves are
stubs: small synthetic rasters in ``tmp_path`` handed out under the real keys' names.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_xy
from shapely.geometry import box

from landrelease import grid_aggregate as G
from landrelease.heatmap import Lattice

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "fetch_rasters.py"
UTM37, UTM38 = "EPSG:32637", "EPSG:32638"
STEP = 250.0


@pytest.fixture(scope="module")
def fr():
    """The script as a module, loaded by path as `tests/test_fetch_rasters.py` loads it."""
    spec = importlib.util.spec_from_file_location("fetch_rasters", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fetch_rasters"] = module
    spec.loader.exec_module(module)
    return module


def _boundary(west: float, south: float, east: float, north: float) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[box(west, south, east, north)], crs="EPSG:4326")


def _extent(fr, boundary: gpd.GeoDataFrame, crs: str = UTM38):
    metric = boundary.to_crs(crs)
    return fr.Extent(crs_metric=crs, margin_m=0.0, boundary=metric, bbox_wgs84=tuple(boundary.total_bounds))


def _lattice_over(boundary: gpd.GeoDataFrame, crs: str = UTM38) -> Lattice:
    minx, miny, maxx, maxy = boundary.to_crs(crs).total_bounds
    xs = np.arange(minx + STEP / 2, maxx, STEP)
    ys = np.arange(miny + STEP / 2, maxy, STEP)
    return Lattice(xs, ys, STEP, crs)


def _write(path: Path, bands: np.ndarray, transform, crs: str, nodata: float) -> Path:
    profile = {"driver": "GTiff", "height": bands.shape[1], "width": bands.shape[2], "count": bands.shape[0]}
    profile |= {"dtype": bands.dtype.name, "crs": crs, "transform": transform, "nodata": nodata, "tiled": True}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)
    return path


def _listing_of(paths: dict[str, Path]):
    """A bucket listing stub: every key under the prefix, with its size and a made-up ETag."""

    def listing(prefix: str) -> dict[str, dict]:
        return {k: {"size": p.stat().st_size, "etag": f"etag-{k}"} for k, p in paths.items() if k.startswith(prefix)}

    return listing


def _opener_of(paths: dict[str, Path]):
    return lambda key: rasterio.open(paths[key])


# --------------------------------------------------------------------------- 9: land-cover keys


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ((44.2, 33.2, 44.8, 33.8), ["38S_2018.tif"]),
        ((41.5, 33.2, 42.5, 33.8), ["37S_2018.tif", "38S_2018.tif"]),
        ((44.2, 31.5, 44.8, 32.5), ["38R_2018.tif", "38S_2018.tif"]),
        ((2.2, 50.2, 2.8, 50.8), ["31U_2018.tif"]),
        ((-171.0, -10.0, -170.5, -9.5), ["02L_2018.tif"]),
    ],
    ids=["one-zone", "zone-edge", "band-edge", "two-digit-zone", "zero-padded-zone"],
)
def test_land_cover_keys_follow_utm_zones_and_latitude_bands(fr, bounds, expected):
    assert fr.lulc_keys(_boundary(*bounds), 2018) == expected


def test_a_land_cover_key_names_its_nominal_box(fr):
    assert fr.lulc_footprint("37S_2018.tif") == (36.0, 32.0, 42.0, 40.0)
    assert fr.lulc_footprint("38R_2018.tif") == (42.0, 24.0, 48.0, 32.0)


# --------------------------------------------------------------------------- 10: NDVI keys, listing


def _index(year: int = 2020) -> gpd.GeoDataFrame:
    tiles = ["N33E044", "N33E045", "N34E044", "N40E010"]
    geometry = [box(int(t[4:]), int(t[1:3]), int(t[4:]) + 1, int(t[1:3]) + 1) for t in tiles]
    keys = [f"s3://esa-worldcover-s2/ndvi/{year}/{t[:3]}/ESA_WorldCover_10m_{year}_v100_{t}_NDVI.tif" for t in tiles]
    return gpd.GeoDataFrame({"tile": tiles, f"s2_ndvi_{year}": keys}, geometry=geometry, crs="EPSG:4326")


def test_ndvi_keys_come_from_the_grid_index_tiles_meeting_the_boundary(fr):
    seen = {}

    def read_index(bbox):
        seen["bbox"] = bbox
        return _index()

    keys = fr.ndvi_keys(_boundary(44.8, 33.2, 45.2, 33.8), 2020, read_index)
    assert keys == [
        "ndvi/2020/N33/ESA_WorldCover_10m_2020_v100_N33E044_NDVI.tif",
        "ndvi/2020/N33/ESA_WorldCover_10m_2020_v100_N33E045_NDVI.tif",
    ]
    assert seen["bbox"] == pytest.approx((44.8, 33.2, 45.2, 33.8))


def test_a_key_missing_from_the_bucket_is_refused_by_name(fr):
    asked = []

    def listing(prefix):
        asked.append(prefix)
        return {"37S_2018.tif": {"size": 10, "etag": "a"}} if prefix == "37S_2018.tif" else {}

    found = fr.confirm_keys(["37S_2018.tif"], listing)
    assert found == {"37S_2018.tif": {"size": 10, "etag": "a"}}
    with pytest.raises(fr.MissingTilesError, match="38S_2018.tif"):
        fr.confirm_keys(["37S_2018.tif", "38S_2018.tif"], listing)
    assert asked == ["37S_2018.tif", "37S_2018.tif", "38S_2018.tif"], "each key listed under its own name"


def test_an_anonymous_listing_follows_continuation_tokens(fr):
    ns = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'
    pages = {
        None: f"<ListBucketResult {ns}><IsTruncated>true</IsTruncated>"
        "<NextContinuationToken>t/2+</NextContinuationToken>"
        '<Contents><Key>37S_2018.tif</Key><ETag>"e1-3"</ETag><Size>11</Size></Contents></ListBucketResult>',
        "t/2+": f"<ListBucketResult {ns}><IsTruncated>false</IsTruncated>"
        '<Contents><Key>37S_2019.tif</Key><ETag>"e2"</ETag><Size>22</Size></Contents></ListBucketResult>',
    }
    urls = []

    def fetch(url: str) -> bytes:
        urls.append(url)
        token = None if "continuation-token" not in url else "t/2+"
        return pages[token].encode()

    listing = fr.s3_listing("io-10m-annual-lulc", "us-west-2", "37S_", fetch=fetch)
    assert listing == {"37S_2018.tif": {"size": 11, "etag": "e1-3"}, "37S_2019.tif": {"size": 22, "etag": "e2"}}
    assert urls[0].startswith("https://io-10m-annual-lulc.s3.us-west-2.amazonaws.com/?")
    assert "prefix=37S_" in urls[0] and "continuation-token=t%2F2%2B" in urls[1]


# --------------------------------------------------------------------------- 11: build_lulc


def _lulc_tile(path: Path, crs: str, boundary: gpd.GeoDataFrame, east: bool, rng) -> Path:
    """Random classes on its side of 42 E and 25 m past it, as the real tiles carry; nodata beyond."""
    west, south, east_, north = boundary.to_crs(crs).total_bounds
    left, top = np.floor(west / 10) * 10 - 300, np.ceil(north / 10) * 10 + 300
    width, height = int((east_ - left) / 10) + 60, int((top - south) / 10) + 60
    transform = from_origin(left, top, 10.0, 10.0)
    cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    lon = np.asarray(warp_xy(crs, "EPSG:4326", *(transform * (cols.ravel(), rows.ravel())))[0]).reshape(height, width)
    mine = lon >= 42.0 - 0.00027 if east else lon < 42.0 + 0.00027
    classes = rng.choice([1, 2, 5, 8, 10, 11], size=(height, width)).astype("uint8")
    return _write(path, np.where(mine, classes, 0)[None].astype("uint8"), transform, crs, 0)


@pytest.fixture
def lulc_scene(fr, tmp_path):
    boundary = _boundary(41.985, 33.0, 42.015, 33.02)
    rng = np.random.default_rng(6)
    paths = {
        "37S_2018.tif": _lulc_tile(tmp_path / "w.tif", UTM37, boundary, east=False, rng=rng),
        "38S_2018.tif": _lulc_tile(tmp_path / "e.tif", UTM38, boundary, east=True, rng=rng),
    }
    return boundary, paths


def test_build_lulc_writes_one_share_raster_per_class_on_the_lattice(fr, lulc_scene, tmp_path):
    boundary, paths = lulc_scene
    lattice = _lattice_over(boundary)
    out = tmp_path / "rs"
    written, entry = fr.build_lulc(
        _extent(fr, boundary),
        lattice,
        2018,
        out,
        listing=_listing_of(paths),
        open_tile=_opener_of(paths),
        root=tmp_path,
    )

    names = [f"lulc2018_{slug}.tif" for slug in fr.LULC_CLASSES.values()] + ["lulc2018_observed.tif"]
    assert sorted(p.name for p in written) == sorted(names)
    block = next(G.blocks(lattice, 10_000))
    boxes = [fr.lulc_footprint(k) for k in paths]
    with rasterio.open(paths["37S_2018.tif"]) as w, rasterio.open(paths["38S_2018.tif"]) as e:
        counts = G.block_class_counts([w, e], list(fr.LULC_CLASSES), block, footprints=boxes)
    share, observed = G.shares(counts)
    for i, slug in enumerate(fr.LULC_CLASSES.values()):
        with rasterio.open(out / f"lulc2018_{slug}.tif") as src:
            assert src.transform.almost_equals(lattice.transform) and src.crs.to_string() == UTM38
            assert src.shape == (len(lattice.ys), len(lattice.xs)) and src.dtypes[0] == "float32"
            assert src.nodata == fr.RS_NODATA and src.tags()["source_year"] == "2018"
            values = src.read(1, masked=True).filled(np.nan)
        np.testing.assert_allclose(values, share[i], rtol=1e-6, atol=1e-7)
    with rasterio.open(out / "lulc2018_observed.tif") as src:
        np.testing.assert_allclose(src.read(1), observed / (STEP / 10.0) ** 2, rtol=1e-6)
    assert set(entry["keys"]) == set(paths)


# --------------------------------------------------------------------------- 12: build_ndvi


def _ndvi_tile(path: Path, lon0: float, lat0: float, holes: float, rng) -> Path:
    """A 3-band geographic tile clipped to a small extent: p90 DN 200, p50 DN 150, p10 DN 100."""
    res = 1 / 12000
    width, height = 600, 400
    dn = np.stack([np.full((height, width), v, dtype="uint8") for v in (200, 150, 100)])
    dn[1][rng.random((height, width)) < holes] = 255
    _write(path, dn, from_origin(lon0, lat0 + height * res, res, res), "EPSG:4326", 255)
    with rasterio.open(path, "r+") as dst:  # as the real tiles declare them
        dst.scales, dst.offsets = (0.008,) * 3, (-1.0,) * 3
    return path


@pytest.fixture
def ndvi_scene(tmp_path):
    def make(holes: float):
        rng = np.random.default_rng(7)
        paths = {
            "ndvi/2020/N33/ESA_WorldCover_10m_2020_v100_N33E044_NDVI.tif": _ndvi_tile(
                tmp_path / f"a{holes}.tif", 45.0 - 0.05, 33.48, holes, rng
            ),
            "ndvi/2020/N33/ESA_WorldCover_10m_2020_v100_N33E045_NDVI.tif": _ndvi_tile(
                tmp_path / f"b{holes}.tif", 45.0, 33.48, holes, rng
            ),
        }
        return _boundary(44.99, 33.49, 45.01, 33.505), paths

    return make


def test_build_ndvi_writes_p10_p50_p90_from_bands_3_2_1(fr, ndvi_scene, tmp_path):
    boundary, paths = ndvi_scene(holes=0.002)
    lattice = _lattice_over(boundary)
    out = tmp_path / "rs"
    written, entry = fr.build_ndvi(
        _extent(fr, boundary), lattice, 2020, out, listing=_listing_of(paths),
        read_index=lambda bbox: _index(), open_tile=_opener_of(paths), root=tmp_path,
    )  # fmt: skip

    assert sorted(p.name for p in written) == ["ndvi2020_p10.tif", "ndvi2020_p50.tif", "ndvi2020_p90.tif"]
    expected = {"p90": 0.008 * 200 - 1, "p50": 0.008 * 150 - 1, "p10": 0.008 * 100 - 1}
    for name, value in expected.items():
        with rasterio.open(out / f"ndvi2020_{name}.tif") as src:
            assert src.transform.almost_equals(lattice.transform) and src.tags()["source_year"] == "2020"
            np.testing.assert_allclose(src.read(1), value, rtol=1e-6)
    assert entry["coverage"]["valid_share"] >= 0.99
    assert entry["coverage"]["threshold"] == 0.99


def test_build_ndvi_stops_below_the_coverage_threshold_and_writes_no_raster(fr, ndvi_scene, tmp_path):
    boundary, paths = ndvi_scene(holes=0.05)
    out = tmp_path / "rs"
    with pytest.raises(fr.CoverageError) as caught:
        fr.build_ndvi(
            _extent(fr, boundary), _lattice_over(boundary), 2020, out, listing=_listing_of(paths),
            read_index=lambda bbox: _index(), open_tile=_opener_of(paths), root=tmp_path,
        )  # fmt: skip
    assert caught.value.coverage["valid_share"] < 0.99
    assert "0.99" in str(caught.value) and f"{caught.value.coverage['valid_share']:.4f}" in str(caught.value)
    assert not list(out.glob("ndvi*.tif"))


# --------------------------------------------------------------------------- 13, 14: through main


def _config_path(cfg) -> Path:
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


def _scene_lulc(fr, scene, tmp_path) -> dict[str, Path]:
    """One 10 m tile under the scene's land-cover key, covering the scene's boundary."""
    boundary = gpd.read_file(scene.path("boundary")).to_crs("EPSG:4326")
    (key,) = fr.lulc_keys(boundary, 2018)
    crs = f"EPSG:326{key[:2]}"
    west, south, east, north = boundary.to_crs(crs).total_bounds
    transform = from_origin(np.floor(west / 10) * 10 - 3000, np.ceil(north / 10) * 10 + 3000, 10.0, 10.0)
    height, width = int((north - south) / 10) + 600, int((east - west) / 10) + 600
    classes = np.random.default_rng(8).choice([1, 5, 8, 11], size=(1, height, width)).astype("uint8")
    return {key: _write(tmp_path / "scene_lulc.tif", classes, transform, crs, 0)}


def test_an_rs_run_writes_its_own_sidecar_and_leaves_the_raster_one_alone(fr, scene, tmp_path, monkeypatch):
    paths = _scene_lulc(fr, scene, tmp_path)
    monkeypatch.setattr(fr, "lulc_listing", _listing_of(paths))
    monkeypatch.setattr(fr, "open_lulc_tile", _opener_of(paths))
    elevation_dir = fr.output_path(scene, "elevation").parent
    old = elevation_dir / fr.SIDECAR_NAME
    old.write_text('{"untouched": true}\n')

    code = fr.main(["--config", str(_config_path(scene)), "--rasters", "lulc", "--lulc-year", "2018"])

    assert code == 0
    assert old.read_text() == '{"untouched": true}\n'
    text = (elevation_dir / fr.RS_DIR_NAME / fr.RS_SIDECAR_NAME).read_text()
    assert str(scene.root) not in text and str(scene.root.resolve()) not in text, "paths are relative (L-14)"
    document = json.loads(text)
    assert document["status"] == "ok" and document["schema"] == fr.SIDECAR_SCHEMA
    entry = document["rasters"]["lulc2018"]
    assert entry["source"] == fr.LULC_SOURCE and entry["licence"] == "CC BY 4.0" and entry["year"] == 2018
    assert entry["keys"] == {k: {"size": p.stat().st_size, "etag": f"etag-{k}"} for k, p in paths.items()}
    assert len(entry["files"]) == len(fr.LULC_CLASSES) + 1
    for item in entry["files"]:
        assert (scene.root / item["written"]).exists() and len(item["sha256"]) == 64


def test_a_dry_run_lists_the_keys_and_opens_no_tile(fr, scene, tmp_path, monkeypatch, capsys):
    paths = _scene_lulc(fr, scene, tmp_path)

    def refuse(key):
        raise AssertionError(f"a dry run opened {key}")

    monkeypatch.setattr(fr, "lulc_listing", _listing_of(paths))
    monkeypatch.setattr(fr, "open_lulc_tile", refuse)
    code = fr.main(["--config", str(_config_path(scene)), "--rasters", "lulc", "--lulc-year", "2018", "--dry-run"])

    assert code == 0
    printed = capsys.readouterr().out
    assert all(key in printed for key in paths) and "Nothing was read" in printed
    assert not list(fr.output_path(scene, "elevation").parent.glob(f"{fr.RS_DIR_NAME}/*.tif"))


# --------------------------------------------------------------------------- the command line


def test_the_rs_selection_needs_its_year_but_not_the_population_arguments(fr):
    args = fr._parse_args(
        ["--config", "run.yaml", "--rasters", "lulc,ndvi", "--lulc-year", "2018", "--ndvi-year", "2020"]
    )
    assert args.rasters == ("lulc", "ndvi") and args.country is None
    with pytest.raises(SystemExit):
        fr._parse_args(["--config", "run.yaml", "--rasters", "lulc"])
    with pytest.raises(SystemExit):
        fr._parse_args(["--config", "run.yaml", "--rasters", "elevation,lulc", "--lulc-year", "2018"])


def test_the_default_selection_is_still_elevation_and_population(fr):
    args = fr._parse_args(["--config", "run.yaml", "--country", "PLACE", "--variant", "constrained", "--year", "2020"])
    assert args.rasters == ("elevation", "population")

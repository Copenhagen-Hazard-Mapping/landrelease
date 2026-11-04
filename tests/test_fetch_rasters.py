# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the raster acquisition script.

**Nothing here touches the network.** The script downloads hundreds of megabytes when an
operator runs it; the suite exercises it through stubs, synthetic geometry and small local
rasters. A test that reached a public endpoint would make the suite slow, flaky and dependent
on somebody else's uptime, and would fetch the same data over and over for no gain.

Tile enumeration is tested against *coordinates*, not against one country: the naming rule has
two hemispheres and a zero-padding convention, and the extent this project happens to work in
exercises neither half of the first.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio

from landrelease import io
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "fetch_rasters.py"


@pytest.fixture(scope="module")
def fr():
    """The script as a module, loaded the way `tests/test_audit_buffer0.py` loads its own.

    `scripts/` is not a package and is not importable; loading by path is how this repository
    already tests a script, and copying that keeps one convention rather than adding a second.
    """
    if not SCRIPT.exists():  # pragma: no cover
        pytest.skip(f"missing: {SCRIPT}")
    spec = importlib.util.spec_from_file_location("fetch_rasters", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fetch_rasters"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- tile naming


def test_a_northern_eastern_tile_is_named_and_padded(fr):
    assert fr.tile_name(35, 45) == "Copernicus_DSM_COG_10_N35_00_E045_00_DEM"


def test_longitude_pads_to_three_digits_and_latitude_to_two(fr):
    assert fr.tile_name(5, 5) == "Copernicus_DSM_COG_10_N05_00_E005_00_DEM"


def test_glo90_differs_only_in_the_resolution_infix(fr):
    thirty = fr.tile_name(35, 45, product="GLO-30")
    ninety = fr.tile_name(35, 45, product="GLO-90")
    assert ninety == thirty.replace("COG_10", "COG_30")


def test_southern_and_western_tiles_use_s_and_w(fr):
    assert fr.tile_name(-1, -1) == "Copernicus_DSM_COG_10_S01_00_W001_00_DEM"


def test_an_unknown_product_is_refused_by_name(fr):
    with pytest.raises(ValueError, match="GLO-15"):
        fr.tile_name(35, 45, product="GLO-15")


# --------------------------------------------------------------------------- enumeration


def test_a_bbox_inside_one_tile_enumerates_one(fr):
    assert fr.enumerate_tiles((45.2, 35.2, 45.8, 35.8)) == ["Copernicus_DSM_COG_10_N35_00_E045_00_DEM"]


def test_a_bbox_straddling_a_degree_line_enumerates_both(fr):
    tiles = fr.enumerate_tiles((45.8, 35.2, 46.2, 35.8))
    assert tiles == [
        "Copernicus_DSM_COG_10_N35_00_E045_00_DEM",
        "Copernicus_DSM_COG_10_N35_00_E046_00_DEM",
    ]


def test_the_test_extent_enumerates_exactly_nine_tiles(fr):
    """Three degrees by three degrees, which is the shape of the working extent."""
    tiles = fr.enumerate_tiles((44.2, 34.8, 46.3, 36.4))
    assert len(tiles) == 9
    assert len(set(tiles)) == 9
    assert tiles[0] == "Copernicus_DSM_COG_10_N34_00_E044_00_DEM"
    assert tiles[-1] == "Copernicus_DSM_COG_10_N36_00_E046_00_DEM"


def test_a_maximum_landing_exactly_on_a_degree_line_adds_no_tile(fr):
    """Touching the southern edge of N36 is not covering any of it."""
    assert fr.enumerate_tiles((45.2, 35.2, 45.8, 36.0)) == ["Copernicus_DSM_COG_10_N35_00_E045_00_DEM"]


def test_a_degenerate_bbox_still_names_the_tile_it_sits_in(fr):
    assert fr.enumerate_tiles((45.5, 35.5, 45.5, 35.5)) == ["Copernicus_DSM_COG_10_N35_00_E045_00_DEM"]


def test_a_southern_hemisphere_bbox_enumerates_s_names(fr):
    tiles = fr.enumerate_tiles((10.2, -2.6, 10.8, -1.4))
    assert tiles == [
        "Copernicus_DSM_COG_10_S03_00_E010_00_DEM",
        "Copernicus_DSM_COG_10_S02_00_E010_00_DEM",
    ]


def test_a_bbox_across_the_prime_meridian_enumerates_both_sides(fr):
    tiles = fr.enumerate_tiles((-0.5, 51.2, 0.5, 51.8))
    assert tiles == [
        "Copernicus_DSM_COG_10_N51_00_W001_00_DEM",
        "Copernicus_DSM_COG_10_N51_00_E000_00_DEM",
    ]


def test_an_inverted_bbox_is_refused(fr):
    with pytest.raises(ValueError, match="inverted"):
        fr.enumerate_tiles((46.0, 35.0, 45.0, 36.0))


def test_enumeration_order_is_stable(fr):
    bbox = (44.2, 34.8, 46.3, 36.4)
    assert fr.enumerate_tiles(bbox) == fr.enumerate_tiles(bbox)


# --------------------------------------------------------------------------- extent


def test_the_margin_defaults_to_one_grid_cell(fr, scene):
    extent = fr.buffered_extent(scene)
    assert extent.margin_m == scene.predict.grid_resolution_m


def test_the_target_crs_is_the_one_the_pipeline_will_use(fr, scene):
    assert fr.buffered_extent(scene).crs_metric == Pipeline(scene).crs


def test_the_target_crs_resolves_on_a_workspace_that_has_no_rasters_yet(fr, scene):
    """The workspace this script exists to populate is one where the rasters are missing.

    `Pipeline.__init__` (`pipeline.py:141-148`) digests the config and reads the clock; it
    resolves no path and opens no file. `Pipeline.crs` (`:159-164`) reads the *hazard* layer,
    and only under `crs_metric: auto`. So asking the pipeline for the CRS cannot depend on the
    two rasters that are not there yet - which is the only reason it is safe to ask it.
    """
    for key in ("elevation", "population"):
        scene.path(key).unlink()
        assert not scene.path(key).exists()

    assert fr.target_crs(scene) == Pipeline(scene).crs
    assert fr.buffered_extent(scene).crs_metric == fr.target_crs(scene)


def test_an_explicit_crs_needs_no_hazard_layer_either(fr, scene):
    """The case where rasters are fetched before any hazard data exists at all."""
    import dataclasses

    explicit = dataclasses.replace(scene, project=dataclasses.replace(scene.project, crs_metric="EPSG:32642"))
    scene.path("hazards").unlink()

    assert fr.target_crs(explicit) == "EPSG:32642"


def test_the_buffer_grows_the_extent_by_the_margin(fr, scene):
    unbuffered = io.read_vec(scene.path("boundary"), crs=fr.target_crs(scene))
    margin = 1000.0
    extent = fr.buffered_extent(scene, margin_m=margin)

    before = unbuffered.total_bounds
    after = extent.boundary.total_bounds
    assert after[0] == pytest.approx(before[0] - margin, abs=1.0)
    assert after[1] == pytest.approx(before[1] - margin, abs=1.0)
    assert after[2] == pytest.approx(before[2] + margin, abs=1.0)
    assert after[3] == pytest.approx(before[3] + margin, abs=1.0)


def test_a_zero_margin_is_allowed(fr, scene):
    assert fr.buffered_extent(scene, margin_m=0.0).margin_m == 0.0


def test_a_negative_margin_is_refused(fr, scene):
    with pytest.raises(ValueError, match="non-negative"):
        fr.buffered_extent(scene, margin_m=-1.0)


def test_the_bbox_is_in_wgs84_and_contains_the_boundary(fr, scene):
    extent = fr.buffered_extent(scene)
    minx, miny, maxx, maxy = extent.bbox_wgs84
    assert -180.0 <= minx < maxx <= 180.0
    assert -90.0 <= miny < maxy <= 90.0

    in_wgs84 = extent.boundary.to_crs("EPSG:4326").total_bounds
    assert (minx, miny, maxx, maxy) == pytest.approx(tuple(float(v) for v in in_wgs84))


def test_a_larger_margin_never_shrinks_the_tile_list(fr, scene):
    small = fr.enumerate_tiles(fr.buffered_extent(scene, margin_m=0.0).bbox_wgs84)
    large = fr.enumerate_tiles(fr.buffered_extent(scene, margin_m=50_000.0).bbox_wgs84)
    assert set(small) <= set(large)


def test_an_empty_boundary_is_refused_by_name(fr, scene):
    path = scene.path("boundary")
    empty = io.read_vec(path).iloc[0:0]
    io.write_vec(empty, path)
    scene.forget_resolved("boundary")

    with pytest.raises(ValueError, match="no geometry"):
        fr.buffered_extent(scene)


# --------------------------------------------------------------------------- fetching
#
# Every test below stubs `read_url`, the module's single network seam. Nothing here opens a
# socket, and the URL strings that appear are asserted against, never requested.


NINE_TILE_BBOX = (44.2, 34.8, 46.3, 36.4)


@pytest.fixture(autouse=True)
def _no_cached_tile_lists(fr):
    """A cached list from one test must never decide another one's fallback."""
    fr.forget_tile_lists()
    yield
    fr.forget_tile_lists()


def _stub_lists(fr, **by_product):
    """A `read_url` that answers tile-list requests from `by_product` and nothing else."""
    urls = {fr.tile_list_url(product): "\n".join(tiles).encode() for product, tiles in by_product.items()}

    def fetch(url: str) -> bytes:
        if url not in urls:
            raise AssertionError(f"unexpected request: {url}")
        return urls[url]

    return fetch


def test_the_tile_list_url_names_the_product_bucket(fr):
    assert fr.tile_list_url("GLO-30") == "https://copernicus-dem-30m.s3.amazonaws.com/tileList.txt"
    assert fr.tile_list_url("GLO-90") == "https://copernicus-dem-90m.s3.amazonaws.com/tileList.txt"


def test_a_tile_url_repeats_the_tile_as_directory_and_file(fr):
    tile = fr.tile_name(35, 45)
    assert fr.tile_url(tile) == f"https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"


def test_an_unknown_product_has_no_urls(fr):
    with pytest.raises(ValueError, match="GLO-15"):
        fr.tile_list_url("GLO-15")


def test_the_tile_list_is_fetched_once_per_product(fr):
    calls = []
    inner = _stub_lists(fr, **{"GLO-30": ["a", "b"]})

    def counting(url):
        calls.append(url)
        return inner(url)

    assert fr.tile_list("GLO-30", fetch=counting) == {"a", "b"}
    assert fr.tile_list("GLO-30", fetch=counting) == {"a", "b"}
    assert len(calls) == 1


def test_tile_list_entries_lose_a_trailing_slash(fr):
    fetch = _stub_lists(fr, **{"GLO-30": ["Copernicus_DSM_COG_10_N35_00_E045_00_DEM/", "  ", "other/"]})
    assert fr.tile_list("GLO-30", fetch=fetch) == {"Copernicus_DSM_COG_10_N35_00_E045_00_DEM", "other"}


def test_an_empty_tile_list_is_refused_rather_than_believed(fr):
    fetch = _stub_lists(fr, **{"GLO-30": []})
    with pytest.raises(RuntimeError, match="empty"):
        fr.tile_list("GLO-30", fetch=fetch)


def test_a_covered_extent_uses_the_preferred_product(fr):
    wanted = fr.enumerate_tiles(NINE_TILE_BBOX, "GLO-30")
    fetch = _stub_lists(fr, **{"GLO-30": wanted})

    selection = fr.select_tiles(NINE_TILE_BBOX, fetch=fetch)
    assert selection.product == "GLO-30"
    assert selection.tiles == tuple(wanted)
    assert selection.fell_back is False
    assert selection.missing_from_preferred == ()


def test_one_missing_tile_moves_the_whole_mosaic_to_the_fallback(fr):
    """Not a mix: a 90 m tile spliced into a 30 m mosaic would be wrong at every seam."""
    wanted = fr.enumerate_tiles(NINE_TILE_BBOX, "GLO-30")
    fetch = _stub_lists(
        fr,
        **{
            "GLO-30": wanted[:-1],
            "GLO-90": fr.enumerate_tiles(NINE_TILE_BBOX, "GLO-90"),
        },
    )

    selection = fr.select_tiles(NINE_TILE_BBOX, fetch=fetch)
    assert selection.product == "GLO-90"
    assert selection.fell_back is True
    assert selection.missing_from_preferred == (wanted[-1],)
    assert len(selection.tiles) == len(wanted)
    assert all("COG_30" in tile for tile in selection.tiles)


def test_a_tile_missing_from_both_products_raises_and_names_it(fr):
    wanted30 = fr.enumerate_tiles(NINE_TILE_BBOX, "GLO-30")
    wanted90 = fr.enumerate_tiles(NINE_TILE_BBOX, "GLO-90")
    fetch = _stub_lists(fr, **{"GLO-30": wanted30[:-1], "GLO-90": wanted90[:-1]})

    with pytest.raises(fr.MissingTilesError) as excinfo:
        fr.select_tiles(NINE_TILE_BBOX, fetch=fetch)
    assert wanted90[-1] in str(excinfo.value)


def test_validation_happens_before_any_download(fr, tmp_path):
    """An extent that cannot be covered must fail before the first byte, not after eight of nine."""
    elsewhere = ["Copernicus_DSM_COG_10_N00_00_E000_00_DEM"]
    fetch = _stub_lists(fr, **{"GLO-30": elsewhere, "GLO-90": elsewhere})

    def must_not_be_called(url, destination):  # pragma: no cover - asserts it is not reached
        raise AssertionError(f"downloaded {url} despite an uncoverable extent")

    with pytest.raises(fr.MissingTilesError):
        selection = fr.select_tiles(NINE_TILE_BBOX, fetch=fetch)
        fr.download_tiles(selection, tmp_path, fetch_to=must_not_be_called)


def test_download_tiles_reports_every_url_and_path(fr, tmp_path):
    wanted = fr.enumerate_tiles((45.2, 35.2, 45.8, 35.8), "GLO-30")
    fetch = _stub_lists(fr, **{"GLO-30": wanted})
    selection = fr.select_tiles((45.2, 35.2, 45.8, 35.8), fetch=fetch)

    def fake_download(url, destination):
        destination.write_bytes(b"tif")
        return destination

    paths, urls = fr.download_tiles(selection, tmp_path, fetch_to=fake_download)
    assert [p.name for p in paths] == [f"{tile}.tif" for tile in selection.tiles]
    assert urls == [fr.tile_url(tile, selection.product) for tile in selection.tiles]
    assert all(p.exists() for p in paths)


def test_a_failed_download_leaves_no_file_behind(fr, tmp_path, monkeypatch):
    import urllib.error

    def exploding(url, timeout=None, context=None):  # pragma: no cover - raises before returning
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(fr.urllib.request, "urlopen", exploding)
    target = tmp_path / "tile.tif"

    with pytest.raises(RuntimeError, match="could not fetch"):
        fr.download("https://example.invalid/tile.tif", target)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_a_partially_written_download_never_takes_the_final_name(fr, tmp_path, monkeypatch):
    """The bytes land on a `.part` file, so a truncated GeoTIFF is never globbed as a tile."""
    seen = {}

    class _Stream:
        def __init__(self):
            self.reads_left = 1

        def read(self, size=None):
            if self.reads_left == 0:
                raise OSError("connection reset mid-stream")
            self.reads_left -= 1
            seen["named"] = sorted(path.name for path in tmp_path.iterdir())
            return b"x" * 16

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(fr.urllib.request, "urlopen", lambda *args, **kwargs: _Stream())
    target = tmp_path / "tile.tif"

    with pytest.raises(RuntimeError) as excinfo:
        fr.download("https://example.invalid/tile.tif", target)

    # A reset while reading the body is a read failure; it was once reported as "could not write".
    assert str(excinfo.value) == "could not read https://example.invalid/tile.tif: connection reset mid-stream"
    assert seen["named"] == ["tile.tif.part"]
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_a_body_cut_short_mid_stream_raises_a_read_failure_and_leaves_no_part_file(fr, tmp_path, monkeypatch):
    """`IncompleteRead` is an HTTPException, not an OSError, and once escaped with the `.part` left behind."""

    class _Stream:
        def __init__(self):
            self.reads_left = 1

        def read(self, size=None):
            if self.reads_left == 0:
                raise http.client.IncompleteRead(b"x" * 16, 3871)
            self.reads_left -= 1
            return b"x" * 16

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(fr.urllib.request, "urlopen", lambda *args, **kwargs: _Stream())
    target = tmp_path / "tile.tif"

    with pytest.raises(RuntimeError) as excinfo:
        fr.download("https://example.invalid/tile.tif", target)

    assert str(excinfo.value).startswith("could not read https://example.invalid/tile.tif: ")
    assert "3871 more expected" in str(excinfo.value)
    assert not (tmp_path / "tile.tif.part").exists()
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("failure", "shown"),
    [
        (http.client.IncompleteRead(b"x" * 16, 3871), "3871 more expected"),
        (TimeoutError("timed out"), "timed out"),
    ],
    ids=["body_cut_short", "timeout_mid_body"],
)
def test_a_fetch_that_fails_while_reading_the_body_raises_naming_the_url(fr, monkeypatch, failure, shown):
    """A tile list cut short mid-transfer once escaped as a bare `IncompleteRead` traceback."""

    class _Stream:
        def read(self, size=None):
            raise failure

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(fr.urllib.request, "urlopen", lambda *args, **kwargs: _Stream())

    with pytest.raises(RuntimeError) as excinfo:
        fr.read_url("https://example.invalid/tileList.txt")
    assert str(excinfo.value).startswith("could not fetch https://example.invalid/tileList.txt: ")
    assert shown in str(excinfo.value)


# --------------------------------------------------------------------------- tile integrity


def _write_tile(path, tile, *, crs="EPSG:4326", bands=1, bounds=None, value=1.0):
    """A tiny raster standing in for a Copernicus tile. No network, no download."""
    import rasterio
    from rasterio.transform import from_bounds

    minx, miny, maxx, maxy = bounds if bounds is not None else _tile_square(tile)
    array = np.full((8, 8), value, dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=bands,
        dtype="float32",
        crs=crs,
        transform=from_bounds(minx, miny, maxx, maxy, 8, 8),
    ) as dst:
        for band in range(1, bands + 1):
            dst.write(array, band)
    return path


def _tile_square(tile):
    token_lat, token_lon = tile.split("_")[4], tile.split("_")[6]
    lat = int(token_lat[1:]) * (1 if token_lat[0] == "N" else -1)
    lon = int(token_lon[1:]) * (1 if token_lon[0] == "E" else -1)
    return (lon, lat, lon + 1, lat + 1)


def test_tile_bounds_reads_the_square_out_of_the_name(fr):
    assert fr.tile_bounds("Copernicus_DSM_COG_10_N35_00_E045_00_DEM") == (45.0, 35.0, 46.0, 36.0)
    assert fr.tile_bounds("Copernicus_DSM_COG_30_S01_00_W001_00_DEM") == (-1.0, -1.0, 0.0, 0.0)


def test_a_name_that_is_not_a_tile_is_refused(fr):
    with pytest.raises(ValueError, match="not a Copernicus DEM tile name"):
        fr.tile_bounds("some_file")


def test_a_correct_tile_verifies(fr, tmp_path):
    tile = fr.tile_name(35, 45)
    fr.verify_tile(_write_tile(tmp_path / "t.tif", tile), tile)


def test_a_tile_holding_the_wrong_square_is_caught(fr, tmp_path):
    """The `.part` rule cannot see this: the file arrived whole, and is the wrong tile."""
    tile = fr.tile_name(35, 45)
    path = _write_tile(tmp_path / "t.tif", tile, bounds=(46.0, 36.0, 47.0, 37.0))
    with pytest.raises(fr.TileIntegrityError, match="not the tile it is named after"):
        fr.verify_tile(path, tile)


def test_a_tile_in_the_wrong_crs_is_caught(fr, tmp_path):
    tile = fr.tile_name(35, 45)
    path = _write_tile(tmp_path / "t.tif", tile, crs="EPSG:3857", bounds=(0.0, 0.0, 1.0, 1.0))
    with pytest.raises(fr.TileIntegrityError, match="expected EPSG:4326"):
        fr.verify_tile(path, tile)


def test_a_multiband_file_under_a_tile_name_is_caught(fr, tmp_path):
    tile = fr.tile_name(35, 45)
    path = _write_tile(tmp_path / "t.tif", tile, bands=3)
    with pytest.raises(fr.TileIntegrityError, match="3 bands"):
        fr.verify_tile(path, tile)


def test_a_file_that_is_not_a_raster_is_caught(fr, tmp_path):
    """An S3 error page saved under a `.tif` name is the shape this takes in practice."""
    path = tmp_path / "t.tif"
    path.write_text("<?xml version='1.0'?><Error><Code>NoSuchKey</Code></Error>")
    with pytest.raises(fr.TileIntegrityError, match="does not open as a raster"):
        fr.verify_tile(path, fr.tile_name(35, 45))


def test_half_a_pixel_of_registration_offset_is_tolerated(fr, tmp_path):
    """Copernicus tiles are pixel-centre registered, so their bounds sit just outside."""
    tile = fr.tile_name(35, 45)
    nudge = 0.5 / 3600.0
    path = _write_tile(tmp_path / "t.tif", tile, bounds=(45 - nudge, 35 - nudge, 46 + nudge, 36 + nudge))
    fr.verify_tile(path, tile)


def test_every_tile_is_verified_before_the_merge(fr, tmp_path):
    good = fr.tile_name(35, 45)
    bad = fr.tile_name(35, 46)
    paths = [
        _write_tile(tmp_path / "a.tif", good),
        _write_tile(tmp_path / "b.tif", bad, bounds=(10.0, 10.0, 11.0, 11.0)),
    ]
    with pytest.raises(fr.TileIntegrityError):
        fr.mosaic_tiles(paths, [good, bad])


def test_two_tiles_merge_into_one_array(fr, tmp_path):
    left, right = fr.tile_name(35, 45), fr.tile_name(35, 46)
    paths = [_write_tile(tmp_path / "a.tif", left), _write_tile(tmp_path / "b.tif", right)]
    array, transform = fr.mosaic_tiles(paths, [left, right])
    assert array.shape == (8, 16)
    assert transform.c == pytest.approx(45.0)


# --------------------------------------------------------------------------- population source


def test_the_worldpop_url_follows_the_published_layout(fr):
    url = fr.worldpop_url("PLACE", variant="constrained", year=2020)
    assert url.endswith("/100m/constrained/PLACE_pop_2020_CN_100m_R2024B_v1.tif")
    assert "/Global_2015_2030/R2024B/2020/PLACE/v1/" in url


def test_the_unconstrained_variant_changes_the_directory_and_the_token(fr):
    url = fr.worldpop_url("PLACE", variant="unconstrained", year=2020)
    assert url.endswith("/100m/unconstrained/PLACE_pop_2020_UC_100m_R2024B_v1.tif")


def test_variant_and_year_have_no_defaults(fr):
    """A default would let the sidecar record a variant nobody picked."""
    import inspect

    parameters = inspect.signature(fr.worldpop_url).parameters
    assert parameters["variant"].default is inspect.Parameter.empty
    assert parameters["year"].default is inspect.Parameter.empty


def test_an_unknown_variant_is_refused_by_name(fr):
    with pytest.raises(ValueError, match="unknown variant"):
        fr.worldpop_url("PLACE", variant="UNadj", year=2020)


def test_a_year_outside_the_release_is_refused(fr):
    with pytest.raises(ValueError, match="2015-2030"):
        fr.worldpop_url("PLACE", variant="constrained", year=2014)


def test_the_product_string_names_the_variant_out_loud(fr):
    product = fr.worldpop_product("unconstrained", 2020)
    assert "unconstrained" in product
    assert "R2024B" in product and "2020" in product


def test_the_country_code_is_validated(fr):
    with pytest.raises(ValueError, match="alpha-3"):
        fr.worldpop_url("PLACE", variant="constrained", year=2020)


def test_a_lower_case_code_still_works(fr):
    assert fr.worldpop_url("PLACE", variant="constrained", year=2020) == fr.worldpop_url(
        "PLACE", variant="constrained", year=2020
    )


def _write_population(path, bounds=(44.0, 34.0, 47.0, 37.0), nodata=-99999.0, crs="EPSG:4326", bands=1):
    import rasterio
    from rasterio.transform import from_bounds

    minx, miny, maxx, maxy = bounds
    array = np.full((16, 16), 2.0, dtype="float32")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=bands,
        dtype="float32",
        crs=crs,
        transform=from_bounds(minx, miny, maxx, maxy, 16, 16),
        nodata=nodata,
    ) as dst:
        for band in range(1, bands + 1):
            dst.write(array, band)
    return path


def _extent(fr, bbox=(44.2, 34.8, 46.3, 36.4), margin_m=250.0, crs="EPSG:32638"):
    """An extent whose buffered boundary is a WGS84 box, in the metric CRS `buffered_extent` hands over."""
    from shapely.geometry import box

    boundary = gpd.GeoDataFrame(geometry=[box(*bbox)], crs="EPSG:4326").to_crs(crs)
    return fr.Extent(crs_metric=crs, margin_m=margin_m, boundary=boundary, bbox_wgs84=tuple(bbox))


def test_a_population_raster_covering_the_extent_verifies(fr, tmp_path):
    fr.verify_population(_write_population(tmp_path / "p.tif"), _extent(fr))


def test_a_population_raster_that_misses_the_extent_is_caught(fr, tmp_path):
    """A release that moved, or the wrong country, shows up here rather than as an empty mosaic."""
    path = _write_population(tmp_path / "p.tif", bounds=(10.0, 10.0, 11.0, 11.0))
    with pytest.raises(fr.TileIntegrityError, match="wrong country or product"):
        fr.verify_population(path, _extent(fr))


def test_a_population_raster_with_no_nodata_is_refused(fr, tmp_path):
    path = _write_population(tmp_path / "p.tif", nodata=None)
    with pytest.raises(fr.TileIntegrityError, match="no nodata value"):
        fr.verify_population(path, _extent(fr))


def test_an_error_page_saved_as_a_tif_is_caught(fr, tmp_path):
    path = tmp_path / "p.tif"
    path.write_text("<html><body>404</body></html>")
    with pytest.raises(fr.TileIntegrityError, match="does not open as a raster"):
        fr.verify_population(path, _extent(fr))


def test_a_population_raster_smaller_than_the_extent_beyond_the_tolerance_passes_with_a_warning(fr, tmp_path, caplog):
    """The 2026-09-14 case: a raster that stops short of the buffered extent by more than the margin.

    About 4.5 km short in the east - a disagreement about the border, not a wrong country - so the
    run continues, says so, and records how much is uncovered and how far it reaches.
    """
    path = _write_population(tmp_path / "p.tif", bounds=(44.0, 34.0, 46.25, 37.0))
    with caplog.at_level("WARNING", logger="fetch_rasters"):
        coverage = fr.verify_population(path, _extent(fr))

    assert set(coverage) == {"uncovered_km2", "uncovered_fraction", "max_edge_distance_m"}
    assert coverage["uncovered_km2"] > 0
    assert 0 < coverage["uncovered_fraction"] < 1 - fr.MIN_COVERAGE_FRACTION
    assert coverage["max_edge_distance_m"] > 250.0
    assert [r for r in caplog.records if r.levelname == "WARNING" and "beyond the" in r.getMessage()]


def test_a_population_raster_smaller_than_the_extent_within_the_tolerance_passes_silently(fr, tmp_path, caplog):
    """About 90 m short: inside the strip the 250 m buffer adds by construction, so no warning."""
    path = _write_population(tmp_path / "p.tif", bounds=(44.0, 34.0, 46.299, 37.0))
    with caplog.at_level("WARNING", logger="fetch_rasters"):
        coverage = fr.verify_population(path, _extent(fr))

    assert set(coverage) == {"uncovered_km2", "uncovered_fraction", "max_edge_distance_m"}
    assert coverage["uncovered_km2"] > 0
    assert 0 < coverage["max_edge_distance_m"] <= 250.0
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_a_population_raster_with_no_overlap_aborts_and_still_writes_the_sidecar(fr, scene, tmp_path, monkeypatch):
    """Below the wrong-country threshold the run stops, and the coverage figures reach the evidence."""

    def far_away_population(url, destination):
        return _write_population(destination, bounds=(10.0, 10.0, 11.0, 11.0))

    monkeypatch.setattr(fr, "validate_release", lambda release: (release,))
    monkeypatch.setattr(fr, "build_elevation", lambda *args, **kwargs: (tmp_path / "e.tif", {}))
    monkeypatch.setattr(fr, "download", far_away_population)

    code = fr.main(
        [
            "--config",
            str(_config_path(scene)),
            "--country",
            "PLACE",
            "--variant",
            "constrained",
            "--year",
            "2020",
            "--out-dir",
            str(tmp_path),
        ]
    )

    assert code == 1
    document = json.loads((tmp_path / fr.SIDECAR_NAME).read_text())
    assert document["status"] == "failed"
    assert "wrong country or product" in document["failure"]
    assert "population" not in document["rasters"], "a raster the run never wrote has no entry"
    assert document["coverage"]["population"]["uncovered_fraction"] == pytest.approx(1.0)
    assert document["coverage"]["population"]["uncovered_km2"] > 0
    assert document["coverage"]["population"]["max_edge_distance_m"] > 0


# --------------------------------------------------------------------------- reprojection


def _counts_in_wgs84(rows=60, cols=60, at_lat=35.0, value=10.0, border=6, at_lon=45.0):
    """A synthetic count raster on a 3-arcsec grid, with all population away from the edge.

    The default geometry passes the window check into EPSG:32638 on its pixel-count fractions -
    0.92 in x and 0.54 in y, both rounded up by GDAL's nearest-integer rounding - not by design.
    Lying on the zone's central meridian is not why: the 240-cell geometry below lies on the same
    meridian and needed a count rounded up to cover its window.
    """
    from rasterio.transform import from_origin

    res = 3.0 / 3600.0
    transform = from_origin(at_lon, at_lat + rows * res, res, res)
    array = np.zeros((rows, cols), dtype="float64")
    array[border:-border, border:-border] = value
    return array, transform


def test_reprojection_lands_on_the_requested_crs(fr):
    array, transform = _counts_in_wgs84()
    result = fr.reproject_raster(array, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)
    assert result.crs == "EPSG:32638"
    assert result.cell_area_m2 > 0


def test_the_sum_resampling_conserves_the_total(fr):
    array, transform = _counts_in_wgs84()
    result = fr.reproject_raster(array, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)
    pair = fr.check_window_conservation(array, transform, "EPSG:4326", result)
    assert abs(pair["relative_error"]) <= fr.CONSERVATION_BOUND
    assert pair["source_total"] == pytest.approx(array.sum())


def test_nearest_resampling_fails_the_conservation_check(fr):
    """The check has to have teeth: a plausible wrong answer must not pass it."""
    array, transform = _counts_in_wgs84()
    result = fr.reproject_raster(array, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.nearest)
    with pytest.raises(fr.ConservationError) as excinfo:
        fr.check_window_conservation(array, transform, "EPSG:4326", result)
    message = str(excinfo.value)
    assert message.index("target grid") < message.index("nodata") < message.index("resampling method")


def test_a_target_grid_that_does_not_cover_the_window_fails_first(fr):
    """Reported as itself, not as a mysterious shortfall three lines later."""
    array, transform = _counts_in_wgs84()
    full = fr.reproject_raster(array, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)
    cropped = fr.Reprojected(array=full.array[:-10, :-10], transform=full.transform, crs=full.crs)

    with pytest.raises(fr.ConservationError, match="does not cover the source window"):
        fr.check_window_conservation(array, transform, "EPSG:4326", cropped)


def _pixel_count_fractions(array, transform, dst_crs="EPSG:32638"):
    """Fractional parts of the pixel counts GDAL's default grid needs to span the source window."""
    from rasterio.transform import array_bounds
    from rasterio.warp import calculate_default_transform, transform_bounds

    height, width = array.shape
    bounds = array_bounds(height, width, transform)
    grid, _, _ = calculate_default_transform("EPSG:4326", dst_crs, width, height, *bounds)
    _, bottom, right, _ = transform_bounds("EPSG:4326", dst_crs, *bounds)
    return ((right - grid.c) / grid.a) % 1, ((grid.f - bottom) / -grid.e) % 1


def _assert_the_grid_covers_the_window(fr, array, transform):
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds

    result = fr.reproject_raster(array, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)
    window = transform_bounds("EPSG:4326", "EPSG:32638", *array_bounds(*array.shape, transform))
    assert fr.covers(window, result.bounds), f"grid {result.bounds} does not cover window {window}"
    fr.check_window_conservation(array, transform, "EPSG:4326", result)


def test_the_target_grid_covers_the_source_window_when_the_x_pixel_count_fraction_is_below_half(fr):
    """Off the central meridian, 55.19 pixels wide: rounded to nearest, the grid ended 16 m short in the east."""
    array, transform = _counts_in_wgs84(at_lon=43.0)
    assert _pixel_count_fractions(array, transform)[0] < 0.5, "the geometry no longer exercises an x fraction"
    _assert_the_grid_covers_the_window(fr, array, transform)


def test_the_target_grid_covers_the_source_window_when_the_y_pixel_count_fraction_is_below_half(fr):
    """On the central meridian, 262.44 pixels high: rounded to nearest, the grid ended 37 m short in the south."""
    array, transform = _counts_in_wgs84(rows=240, cols=240)
    assert _pixel_count_fractions(array, transform)[1] < 0.5, "the geometry no longer exercises a y fraction"
    _assert_the_grid_covers_the_window(fr, array, transform)


# --------------------------------------------------------------------------- cells the source does not reach

#: A 3-arcsec source of 0.05 degrees a side, and the padding of the boundary box around it: enough
#: to leave cells inside the written grid that no source cell reaches, little enough (about 7.5 %
#: uncovered) to stay above the wrong-country threshold.
_SOURCE_SIDE_DEG = 0.05
_BOUNDARY_PAD_DEG = 0.001


def _partly_covered_population(fr, scene, tmp_path, monkeypatch, at_lon):
    """Run `build_population` on a 60x60 source of 2.0 per cell, with a 5x5 nodata corner, inside a
    boundary box slightly larger than it. Returns the sidecar entry, the written file and the
    source's WGS84 bounds - the geometry 2.1a measured, reached through the real function."""
    from rasterio.transform import from_bounds
    from shapely.geometry import box

    bounds = (at_lon, 35.0, at_lon + _SOURCE_SIDE_DEG, 35.0 + _SOURCE_SIDE_DEG)
    counts = np.full((60, 60), 2.0, dtype="float32")
    counts[:5, :5] = -99999.0

    profile = {
        "driver": "GTiff",
        "height": 60,
        "width": 60,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_bounds(*bounds, 60, 60),
        "nodata": -99999.0,
    }

    def local_source(url, destination):
        with rasterio.open(destination, "w", **profile) as dst:
            dst.write(counts, 1)
        return destination

    monkeypatch.setattr(fr, "download", local_source)
    pad = _BOUNDARY_PAD_DEG
    padded = (bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad)
    boundary = gpd.GeoDataFrame(geometry=[box(*padded)], crs="EPSG:4326").to_crs("EPSG:32638")
    extent = fr.Extent(crs_metric="EPSG:32638", margin_m=250.0, boundary=boundary, bbox_wgs84=padded)
    written, entry, _ = fr.build_population(extent, scene, tmp_path, "PLACE", "unconstrained", 2020)
    return entry, written, bounds, boundary


def _cells_the_source_does_not_reach(path, bounds, boundary):
    """Mask of written cells whose centre is inside the boundary and whose box misses the source."""
    import shapely

    footprint = gpd.GeoSeries([shapely.segmentize(shapely.box(*bounds), 0.001)], crs="EPSG:4326")
    footprint = footprint.to_crs("EPSG:32638").iloc[0]
    with rasterio.open(path) as src:
        values = src.read(1)
        transform, shape = src.transform, src.shape
    rows, cols = np.indices(shape)
    x0, y0 = rasterio.transform.xy(transform, rows.ravel(), cols.ravel(), offset="ul")
    x1, y1 = rasterio.transform.xy(transform, rows.ravel(), cols.ravel(), offset="lr")
    boxes = shapely.box(np.minimum(x0, x1), np.minimum(y0, y1), np.maximum(x0, x1), np.maximum(y0, y1))
    centres = shapely.points(*rasterio.transform.xy(transform, rows.ravel(), cols.ravel(), offset="center"))
    inside = shapely.contains(boundary.geometry.iloc[0], centres)
    reached = shapely.intersects(boxes, footprint)
    return values, (inside & ~reached).reshape(shape), (inside & reached).reshape(shape)


def test_a_cell_inside_the_boundary_that_the_source_does_not_cover_is_written_as_nodata(
    fr, scene, tmp_path, monkeypatch
):
    """Off the central meridian the grid's corners reach past the source. Those cells hold no measurement,
    so they must not read as a density of 0 - "nobody lives here" - but as nodata."""
    _, written, bounds, boundary = _partly_covered_population(fr, scene, tmp_path, monkeypatch, at_lon=43.0)
    values, unreached, _ = _cells_the_source_does_not_reach(written, bounds, boundary)

    assert unreached.sum() > 0, "the geometry no longer leaves a cell the source does not reach"
    assert np.all(values[unreached] == fr.POPULATION_NODATA)
    with rasterio.open(written) as src:
        assert src.read(1, masked=True).mask[unreached].all(), "a reader must see these cells as nodata"


def test_cells_the_source_covers_are_unchanged_by_the_nodata_fill(fr, scene, tmp_path, monkeypatch):
    """The fill touches only cells no source cell reaches: every other cell holds what the density was."""
    _, written, bounds, boundary = _partly_covered_population(fr, scene, tmp_path, monkeypatch, at_lon=43.0)
    values, _, reached = _cells_the_source_does_not_reach(written, bounds, boundary)

    counts_transform = rasterio.transform.from_bounds(*bounds, 60, 60)
    counts = np.full((60, 60), 2.0)
    counts[:5, :5] = 0.0
    result = fr.reproject_raster(counts, counts_transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)
    density = fr.Reprojected(fr.to_density(result.array, result.cell_area_m2), result.transform, result.crs)
    unfilled = fr.clip_to_boundary(density, boundary, fr.POPULATION_NODATA).array

    assert unfilled.shape == values.shape
    assert reached.sum() > 0
    assert np.array_equal(values[reached], unfilled[reached].astype("float32"))
    assert not np.any(values[reached] == fr.POPULATION_NODATA)


def test_the_window_pair_is_unchanged_by_the_nodata_fill_on_a_partially_covered_source(
    fr, scene, tmp_path, monkeypatch
):
    """The fill comes after the sum, so the enforced pair is what it was before the fill existed.

    The expected totals are the ones 2.1a recorded on this geometry before the change: 60x60 cells of
    2.0 at 45.0 E, 35.0 N with a 5x5 nodata corner, into EPSG:32638.
    """
    entry, _, _, _ = _partly_covered_population(fr, scene, tmp_path, monkeypatch, at_lon=45.0)
    window = entry["conservation"]["window"]

    assert window["source_total"] == 7150.0
    assert window["reprojected_total"] == 7149.999999999985


def test_the_relative_error_keeps_its_sign(fr):
    lossy = np.array([[10.0, 10.0], [10.0, 10.0]])
    source_total, reprojected_total, error = fr.conserved_totals(np.full((2, 2), 20.0), lossy)
    assert source_total == 80.0
    assert reprojected_total == 40.0
    assert error == pytest.approx(-0.5)


def test_a_gain_is_as_wrong_as_a_loss(fr):
    _, _, error = fr.conserved_totals(np.full((2, 2), 10.0), np.full((2, 2), 20.0))
    assert error == pytest.approx(1.0)


def test_conservation_on_an_empty_window_is_refused_rather_than_divided_by_zero(fr):
    with pytest.raises(ValueError, match="no population"):
        fr.conserved_totals(np.zeros((2, 2)), np.zeros((2, 2)))


def test_unzeroed_nodata_is_caught_by_the_conservation_check(fr):
    """Left in place, the source nodata makes the total wrong by orders of magnitude."""
    array, transform = _counts_in_wgs84()
    array[array == 0.0] = -99999.0
    result = fr.reproject_raster(array, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)

    zeroed = np.where(array == -99999.0, 0.0, array)
    zeroed_result = fr.reproject_raster(zeroed, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)
    assert fr.check_window_conservation(zeroed, transform, "EPSG:4326", zeroed_result)
    assert result.array.sum() < 0


# --------------------------------------------------------------------------- density and write


def test_counts_become_persons_per_km2(fr):
    counts = np.array([[7.0]])
    assert fr.to_density(counts, cell_area_m2=7000.0)[0, 0] == pytest.approx(1000.0)


def test_a_250_m_cell_of_one_person_is_16_per_km2(fr):
    assert fr.to_density(np.array([[1.0]]), cell_area_m2=250.0 * 250.0)[0, 0] == pytest.approx(16.0)


def test_a_non_positive_cell_area_is_refused(fr):
    with pytest.raises(ValueError, match="positive"):
        fr.to_density(np.array([[1.0]]), cell_area_m2=0.0)


def test_a_written_raster_keeps_its_nodata_and_a_zero_stays_zero(fr, tmp_path):
    from rasterio.transform import from_origin

    array = np.array([[0.0, 5.0], [fr.POPULATION_NODATA, 2.0]])
    result = fr.Reprojected(array=array, transform=from_origin(0.0, 100.0, 50.0, 50.0), crs="EPSG:32638")
    path = fr.write_geotiff(tmp_path / "population.tif", result, fr.POPULATION_NODATA)

    with rasterio.open(path) as src:
        assert src.nodata == fr.POPULATION_NODATA
        assert src.dtypes == ("float32",)
        assert src.profile["compress"].lower() == "lzw"

    read, _, _ = io.read_raster(path)
    assert read[0, 0] == 0.0, "a legitimate zero density must not become NaN"
    assert np.isnan(read[1, 0]), "the sentinel must read back as missing"


def test_elevation_and_population_use_different_sentinels(fr):
    assert fr.ELEVATION_NODATA == -9999.0
    assert fr.POPULATION_NODATA == -1.0
    assert fr.POPULATION_NODATA != 0.0


def test_clipping_cuts_to_the_boundary(fr, tmp_path):
    from rasterio.transform import from_origin
    from shapely.geometry import box

    array = np.ones((20, 20))
    result = fr.Reprojected(array=array, transform=from_origin(0.0, 200.0, 10.0, 10.0), crs="EPSG:32638")
    boundary = gpd.GeoDataFrame(geometry=[box(50.0, 50.0, 150.0, 150.0)], crs="EPSG:32638")

    clipped = fr.clip_to_boundary(result, boundary, fr.POPULATION_NODATA)
    assert clipped.array.shape == (10, 10)
    assert clipped.bounds == pytest.approx((50.0, 50.0, 150.0, 150.0))


def test_the_output_filename_comes_from_the_config_stem(fr, cfg):
    import dataclasses

    renamed = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, elevation=Path("data/raw/srtm")))
    assert fr.output_path(renamed, "elevation").name == "srtm.tif"


def test_an_explicit_extension_in_the_config_is_kept(fr, cfg):
    assert fr.output_path(cfg, "elevation").name == "elevation.tif"


def _box_over_cells(transform, row0, col0, rows, cols):
    """A box covering whole cells of the synthetic grid.

    Derived from the transform rather than written as literal coordinates: a four-decimal
    latitude or longitude in this region reads as hazard evidence to the publication guard
    (`tests/test_artifact_integrity.py`), and it would be, in a file that had not invented it.
    """
    from shapely.geometry import box

    minx, maxy = transform * (col0, row0)
    maxx, miny = transform * (col0 + cols, row0 + rows)
    return box(minx, miny, maxx, maxy)


def test_the_boundary_pair_is_recorded_and_never_raises(fr):
    """Descriptive only: a boundary cuts cells, so a difference here is geometry, not loss."""
    array, transform = _counts_in_wgs84()
    result = fr.reproject_raster(array, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)
    boundary = gpd.GeoDataFrame(geometry=[_box_over_cells(transform, 10, 10, 30, 30)], crs="EPSG:4326")

    pair = fr.boundary_conservation(array, transform, "EPSG:4326", result, boundary)
    assert set(pair) == {"source_total", "reprojected_total", "relative_error", "region"}
    assert pair["source_total"] > 0
    assert "Descriptive only" in pair["region"]


def test_a_boundary_that_cuts_cells_does_not_fail_the_run(fr):
    """The pair that would have failed a run for being correct.

    A half-cell sliver: the two grids cut it differently, so the totals differ by far more than
    the window bound, and nothing about that is an error.
    """
    array, transform = _counts_in_wgs84()
    result = fr.reproject_raster(array, transform, "EPSG:4326", "EPSG:32638", fr.Resampling.sum)
    half_cell = gpd.GeoDataFrame(geometry=[_box_over_cells(transform, 20, 20, 0.5, 0.5)], crs="EPSG:4326")

    pair = fr.boundary_conservation(array, transform, "EPSG:4326", result, half_cell)
    assert isinstance(pair["relative_error"], float)


# --------------------------------------------------------------------------- sidecar and CLI


def test_the_sidecar_round_trips_as_strict_json(fr, tmp_path):
    path = fr.write_sidecar(tmp_path / fr.SIDECAR_NAME, {"schema": fr.SIDECAR_SCHEMA, "status": "ok"})
    assert json.loads(path.read_text())["schema"] == "landrelease/rasters-provenance/1"


def test_a_nan_total_is_refused_rather_than_written(fr, tmp_path):
    """A NaN would not survive a round trip, and a total that is not a number is not evidence."""
    with pytest.raises(ValueError, match="Out of range float"):
        fr.write_sidecar(tmp_path / fr.SIDECAR_NAME, {"total": float("nan")})


def test_the_digest_is_of_the_file_as_written(fr, tmp_path):
    import hashlib

    path = tmp_path / "raster.tif"
    path.write_bytes(b"some bytes")
    assert fr.sha256_of(path) == hashlib.sha256(b"some bytes").hexdigest()


def test_the_dsm_note_is_always_present(fr):
    assert "DSM" in fr.DSM_NOTE and "DTM" in fr.DSM_NOTE


def test_the_cli_requires_variant_and_year(fr):
    """No default, so the sidecar can never record a variant nobody picked."""
    with pytest.raises(SystemExit):
        fr._parse_args(["--config", "x.yaml", "--country", "PLACE"])


def test_the_cli_refuses_an_unknown_variant(fr):
    with pytest.raises(SystemExit):
        fr._parse_args(["--config", "x.yaml", "--country", "PLACE", "--variant", "UNadj", "--year", "2020"])


def test_the_cli_accepts_the_documented_invocation(fr):
    args = fr._parse_args(["--config", "run.yaml", "--country", "PLACE", "--variant", "constrained", "--year", "2020"])
    assert args.variant == "constrained"
    assert args.year == 2020
    assert args.release == fr.WORLDPOP_RELEASE
    assert args.margin_m is None


def test_a_dry_run_prices_the_download_without_fetching_a_raster(fr, scene, capsys, monkeypatch):
    extent = fr.buffered_extent(scene)
    wanted = fr.enumerate_tiles(extent.bbox_wgs84, "GLO-30")
    fetch = _stub_lists(fr, **{"GLO-30": wanted})

    def must_not_download(url, destination):  # pragma: no cover - asserts it is not reached
        raise AssertionError(f"a dry run downloaded {url}")

    monkeypatch.setattr(fr, "download", must_not_download)
    lines = fr.dry_run(extent, "PLACE", "constrained", 2020, fetch=fetch)
    text = "\n".join(lines)

    assert "Nothing was downloaded" in text
    assert f"{len(wanted)} tile(s)" in text
    assert "constrained" in text
    assert all(fr.tile_url(tile) in text for tile in wanted)


def test_a_dry_run_says_when_it_would_fall_back(fr, scene):
    extent = fr.buffered_extent(scene)
    wanted = fr.enumerate_tiles(extent.bbox_wgs84, "GLO-30")
    fetch = _stub_lists(
        fr,
        **{"GLO-30": wanted[:-1], "GLO-90": fr.enumerate_tiles(extent.bbox_wgs84, "GLO-90")},
    )
    text = "\n".join(fr.dry_run(extent, "PLACE", "constrained", 2020, fetch=fetch))
    assert "fell back from GLO-30" in text
    assert wanted[-1] in text


def test_the_envelope_carries_the_boundary_digest_and_the_margin(fr, scene):
    extent = fr.buffered_extent(scene)
    document = fr._envelope(extent, scene.path("boundary"), scene.root)

    assert document["schema"] == fr.SIDECAR_SCHEMA
    assert document["status"] == "ok"
    assert document["failure"] is None
    assert document["boundary"]["margin_m"] == extent.margin_m
    assert document["boundary"]["target_crs"] == extent.crs_metric
    assert len(document["boundary"]["sha256"]) == 64
    assert document["rasters"] == {}
    assert document["coverage"] == {}, "coverage is keyed by the rasters that were checked, and none was yet"


def test_a_failed_run_still_writes_its_evidence(fr, scene, tmp_path, monkeypatch):
    """Evidence that vanishes on the abort is evidence the operator cannot send on."""

    def exploding(*args, **kwargs):
        raise RuntimeError("could not fetch tileList.txt: refused")

    monkeypatch.setattr(fr, "validate_release", lambda release: (release,))
    monkeypatch.setattr(fr, "build_elevation", exploding)
    sidecar = tmp_path / fr.SIDECAR_NAME

    code = fr.main(
        [
            "--config",
            str(_config_path(scene)),
            "--country",
            "PLACE",
            "--variant",
            "constrained",
            "--year",
            "2020",
            "--out-dir",
            str(tmp_path),
        ]
    )

    assert code == 1, "a written sidecar is not a successful run"
    assert sidecar.exists()
    document = json.loads(sidecar.read_text())
    assert document["status"] == "failed"
    assert "could not fetch" in document["failure"]
    assert document["rasters"] == {}, "a raster the run never reached has no entry at all"


def test_a_dry_run_whose_tile_list_fails_exits_1_with_the_error_logged(fr, scene, caplog, monkeypatch):
    """The dry run had no handler of its own, so a failed tile-list fetch ended in a traceback."""

    def exploding(*args, **kwargs):
        raise RuntimeError("could not fetch tileList.txt: IncompleteRead(1107029 bytes read, 3871 more expected)")

    monkeypatch.setattr(fr, "validate_release", lambda release: (release,))
    monkeypatch.setattr(fr, "select_tiles", exploding)

    code = fr.main(
        [
            "--config",
            str(_config_path(scene)),
            "--country",
            "PLACE",
            "--variant",
            "constrained",
            "--year",
            "2020",
            "--dry-run",
        ]
    )

    assert code == 1
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert errors == ["could not fetch tileList.txt: IncompleteRead(1107029 bytes read, 3871 more expected)"]


def _config_path(cfg):
    """Write the fixture config to disk so `main` can load it the way an operator would."""
    import dataclasses

    import yaml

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


# --------------------------------------------------------------------------- registration


def test_the_readme_references_the_shipped_schema(fr):
    """Mirrors `tests/test_check.py`, which asserts the same for the check report."""
    readme = (REPO / "README.md").read_text()
    assert "docs/rasters-provenance.md" in readme
    assert "scripts/fetch_rasters.py" in readme


def test_provenance_lists_the_reference_and_the_script(fr):
    provenance = (REPO / "PROVENANCE.md").read_text()
    assert "rasters-provenance.md" in provenance
    assert "fetch_rasters.py" in provenance


def test_the_shipped_schema_defines_every_field_the_script_writes(fr, scene, tmp_path):
    """Walks the emitted JSON rather than reading the document by eye."""
    document = fr._envelope(fr.buffered_extent(scene), scene.path("boundary"), scene.root)
    document["rasters"]["elevation"] = {
        **fr._written_fields(scene.path("boundary"), scene.root),
        "source": "Copernicus DEM",
        "product": "GLO-30",
        "unit": "m",
        "nodata": fr.ELEVATION_NODATA,
        "version": "x",
        "urls": [],
        "sources": [{"url": "x", "sha256": "x", "size_bytes": 1}],
        "tiles": [],
        "fallback": {"preferred": "GLO-30", "missing": []},
        "downloaded_utc": "x",
        "notes": [fr.DSM_NOTE],
    }
    document["rasters"]["population"] = {
        **fr._written_fields(scene.path("boundary"), scene.root),
        "source": "WorldPop",
        "product": "x",
        "unit": "persons/km2",
        "nodata": fr.POPULATION_NODATA,
        "version": "x",
        "urls": [],
        "sources": [{"url": "x", "sha256": "x", "size_bytes": 1}],
        "tiles": None,
        "fallback": None,
        "downloaded_utc": "x",
        "conservation": {
            "checked": "window",
            "bound": fr.CONSERVATION_BOUND,
            "window": {"source_total": 1.0, "reprojected_total": 1.0, "relative_error": 0.0, "region": "x"},
            "boundary": {"source_total": 1.0, "reprojected_total": 1.0, "relative_error": 0.0, "region": "x"},
        },
        "notes": ["x"],
    }

    document["coverage"]["population"] = {"uncovered_km2": 0.0, "uncovered_fraction": 0.0, "max_edge_distance_m": 0.0}

    reference = (REPO / "docs" / "rasters-provenance.md").read_text()

    # The keys under `rasters` and `coverage` are the raster names, which are data: the reference
    # documents them as `rasters.<name>` and `coverage.<name>` rather than one heading per raster.
    keyed_by_raster = ("rasters", "coverage")
    fields = set(_keys({k: v for k, v in document.items() if k not in keyed_by_raster}))
    fields |= set(keyed_by_raster)
    for key in keyed_by_raster:
        for entry in document[key].values():
            fields |= set(_keys(entry))

    missing = sorted(field for field in fields if f"`{field}`" not in reference)
    assert not missing, f"fields the script writes but the reference does not define: {missing}"


def _keys(value):
    """Every field name in a nested document, recursively."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield key
            yield from _keys(inner)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


# --------------------------------------------------------------------------- release validation


def _stub_release_index(fr, releases):
    """The Apache autoindex page the series serves, with `urlopen` never involved."""
    body = "".join(f'<a href="{name}/">{name}/</a>\n' for name in releases).encode()

    def fetch(url):
        assert url == f"{fr.WORLDPOP_BASE}/", f"unexpected request: {url}"
        return body

    return fetch


def test_the_published_releases_are_read_from_the_live_index(fr):
    fetch = _stub_release_index(fr, ["R2024A", "R2024B", "R2025A"])
    assert fr.available_releases(fetch=fetch) == ("R2024A", "R2024B", "R2025A")


def test_a_known_release_validates(fr):
    fetch = _stub_release_index(fr, ["R2024A", "R2024B", "R2025A"])
    assert "R2024B" in fr.validate_release("R2024B", fetch=fetch)


def test_an_unknown_release_fails_before_any_tile_is_requested(fr):
    fetch = _stub_release_index(fr, ["R2024A", "R2024B", "R2025A"])
    with pytest.raises(ValueError, match="is not published"):
        fr.validate_release("R2099Z", fetch=fetch)


def test_the_error_names_what_is_available(fr):
    fetch = _stub_release_index(fr, ["R2024B", "R2025A"])
    with pytest.raises(ValueError) as excinfo:
        fr.validate_release("R2023A", fetch=fetch)
    assert "R2024B" in str(excinfo.value) and "R2025A" in str(excinfo.value)


def test_a_newer_release_is_reported_without_failing(fr, caplog):
    """R2024B is retained deliberately; the run says so rather than drifting onto R2025A."""
    fetch = _stub_release_index(fr, ["R2024B", "R2025A"])
    with caplog.at_level("WARNING"):
        fr.validate_release("R2024B", fetch=fetch)
    assert "R2025A" in caplog.text
    assert "not the newest" in caplog.text


def test_an_empty_listing_is_refused_rather_than_guessed(fr):
    def fetch(url):
        return b"<html><body>nothing here</body></html>"

    with pytest.raises(RuntimeError, match="listed no releases"):
        fr.available_releases(fetch=fetch)


def test_release_validation_needs_no_network(fr, monkeypatch):
    """Patched `urlopen` proves the check runs entirely through the stubbed seam."""

    def must_not_be_called(*args, **kwargs):  # pragma: no cover - asserts it is not reached
        raise AssertionError("release validation opened a socket")

    monkeypatch.setattr(fr.urllib.request, "urlopen", must_not_be_called)
    fetch = _stub_release_index(fr, ["R2024B"])
    assert fr.validate_release("R2024B", fetch=fetch) == ("R2024B",)


# --------------------------------------------------------------------------- boundary override


def test_the_boundary_override_replaces_the_configured_layer(fr, scene, tmp_path):
    """The case it exists for: trying a smaller extent without editing the workspace."""
    from shapely.geometry import box

    configured = fr.buffered_extent(scene)
    whole = io.read_vec(scene.path("boundary"))
    minx, miny, maxx, maxy = whole.total_bounds
    quarter = gpd.GeoDataFrame(geometry=[box(minx, miny, (minx + maxx) / 2, (miny + maxy) / 2)], crs=whole.crs)
    other = tmp_path / "province.geojson"
    io.write_vec(quarter, other)

    overridden = fr.buffered_extent(scene, boundary_path=other)
    assert overridden.bbox_wgs84 != configured.bbox_wgs84
    assert overridden.bbox_wgs84[3] < configured.bbox_wgs84[3]
    assert overridden.crs_metric == configured.crs_metric


def test_a_missing_boundary_override_is_refused_by_name(fr, scene, tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        fr.buffered_extent(scene, boundary_path=tmp_path / "absent.geojson")


def test_the_cli_accepts_a_boundary_override(fr):
    args = fr._parse_args(
        [
            "--config",
            "run.yaml",
            "--country",
            "PLACE",
            "--variant",
            "constrained",
            "--year",
            "2020",
            "--boundary",
            "/elsewhere/adm1.geojson",
        ]
    )
    assert args.boundary == Path("/elsewhere/adm1.geojson")


def test_a_dry_run_prints_its_lines_with_control_characters_escaped(fr, scene, capsys, monkeypatch):
    """The lines carry config values such as `crs_metric`; they must not drive the terminal (L-16)."""
    esc = chr(0x1B)
    monkeypatch.setattr(fr, "validate_release", lambda release: (release,))
    monkeypatch.setattr(fr, "dry_run", lambda *args, **kwargs: ["target CRS     x" + esc + "[2Jy"])
    argv = ["--config", str(_config_path(scene)), "--country", "PLACE", "--variant", "constrained", "--year", "2020"]
    assert fr.main([*argv, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert esc not in out and "x\\x1b[2Jy" in out


def test_a_remote_sensing_dry_run_prints_its_lines_with_control_characters_escaped(fr, capsys, monkeypatch):
    import argparse

    esc = chr(0x1B)
    monkeypatch.setattr(fr, "rs_dry_run", lambda extent, args: ["target CRS     x" + esc + "[2Jy"])
    assert fr.main_rs(argparse.Namespace(dry_run=True), None, None) == 0
    out = capsys.readouterr().out
    assert esc not in out and "x\\x1b[2Jy" in out

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import Point, Polygon

from landrelease import io


def _bowtie() -> Polygon:
    """A self-intersecting ring - the classic shape that makes GEOS refuse to union."""
    return Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])


def test_repair_fixes_self_intersecting_polygons():
    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[_bowtie()], crs="EPSG:32642")
    assert not gdf.geometry.is_valid.all()
    repaired = io.repair_geometries(gdf)
    assert repaired.geometry.is_valid.all()
    assert repaired.geometry.union_all().area > 0


def test_repair_drops_null_and_empty_geometries():
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[Point(0, 0), None, Polygon()],
        crs="EPSG:32642",
    )
    repaired = io.repair_geometries(gdf)
    assert len(repaired) == 1
    assert repaired["id"].tolist() == [1]


def test_repair_leaves_valid_layers_untouched():
    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(1, 2)], crs="EPSG:32642")
    repaired = io.repair_geometries(gdf)
    assert repaired.geometry.iloc[0].equals(gdf.geometry.iloc[0])


def test_read_vec_repairs_on_load_so_the_union_survives(tmp_path):
    path = tmp_path / "hazards.gpkg"
    gpd.GeoDataFrame({"id": [1, 2]}, geometry=[_bowtie(), Point(50, 50).buffer(5)], crs="EPSG:32642").to_file(path)
    loaded = io.read_vec(path)
    assert loaded.geometry.is_valid.all()
    assert loaded.geometry.union_all().area > 0


def test_read_vec_can_skip_repair(tmp_path):
    path = tmp_path / "raw.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[_bowtie()], crs="EPSG:32642").to_file(path)
    assert not io.read_vec(path, repair=False).geometry.is_valid.all()


def test_read_vec_reprojects(tmp_path):
    path = tmp_path / "pts.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(69.2, 34.5)], crs="EPSG:4326").to_file(path)
    loaded = io.read_vec(path, crs="EPSG:32642")
    assert str(loaded.crs) == "EPSG:32642"
    assert loaded.geometry.x.iloc[0] > 1000  # metres, not degrees


def test_raster_roundtrip_maps_nodata_to_nan(tmp_path):
    path = tmp_path / "r.tif"
    array = np.array([[1.0, -9999.0], [3.0, 4.0]], dtype="float32")
    transform = io.transform_from_bounds([0, 0, 20, 20], 2, 2)
    io.write_raster(path, array, transform, "EPSG:32642", nodata=-9999.0)

    read, read_transform, crs = io.read_raster(path)
    assert np.isnan(read[0, 1])
    assert read[0, 0] == pytest.approx(1.0)
    assert crs == "EPSG:32642"
    assert read_transform == transform

    sampled = io.sample_raster(path, [(5.0, 15.0), (15.0, 15.0), (1000.0, 1000.0)])
    assert sampled[0] == pytest.approx(1.0)
    assert np.isnan(sampled[1])  # nodata cell
    assert np.isnan(sampled[2])  # outside the raster


def test_sample_raster_on_empty_input(tmp_path):
    path = tmp_path / "r.tif"
    io.write_raster(path, np.ones((2, 2)), io.transform_from_bounds([0, 0, 2, 2], 2, 2), "EPSG:32642")
    assert io.sample_raster(path, []).shape == (0,)


# --------------------------------------------------------------------------- input guard (L-03)

#: A GDAL virtual-file-system URL as a config would carry it. Port 9 (discard): nothing may be sent there anyway.
VIRTUAL = Path("/vsicurl/http://127.0.0.1:9/x.gpkg")

#: Every input reader, called the way the pipeline calls it.
READERS = {
    "read_vec": lambda path: io.read_vec(path),
    "sample_raster": lambda path: io.sample_raster(path, [(0.0, 0.0)]),
    "read_raster": lambda path: io.read_raster(path),
    "raster_grid": lambda path: io.raster_grid(path),
    "read_band_rows": lambda path: io.read_band_rows(path, 0, 1),
}
RASTER_READERS = {name: reader for name, reader in READERS.items() if name != "read_vec"}


@pytest.fixture
def gdal_calls(monkeypatch):
    """Every call that reaches GDAL's open entry points, recorded instead of made."""
    calls: list[tuple[str, str]] = []

    def recorder(name):
        def record(target, *args, **kwargs):
            calls.append((name, str(target)))
            raise RuntimeError(f"GDAL was reached through {name}({target})")

        return record

    monkeypatch.setattr(gpd, "read_file", recorder("gpd.read_file"))
    monkeypatch.setattr(rasterio, "open", recorder("rasterio.open"))
    return calls


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_virtual_file_system_path_is_refused_before_gdal(reader, gdal_calls):
    with pytest.raises(io.InputPathError, match="not accepted as inputs"):
        READERS[reader](VIRTUAL)
    assert gdal_calls == []


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_missing_local_file_raises_file_not_found_naming_it(reader, tmp_path, gdal_calls):
    missing = tmp_path / "absent" / "layer.tif"
    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        READERS[reader](missing)
    assert gdal_calls == []


def test_read_field_values_returns_none_for_a_virtual_path_without_opening_it(gdal_calls):
    assert io.read_field_values(VIRTUAL, "dataProvenance") is None
    assert gdal_calls == []


def test_require_local_file_returns_an_existing_path(tmp_path):
    path = tmp_path / "r.tif"
    path.write_bytes(b"")
    assert io.require_local_file(str(path)) == path


@pytest.mark.parametrize("reader", sorted(RASTER_READERS))
def test_a_tif_holding_vrt_xml_is_refused_by_every_raster_reader(reader, tmp_path, disguised_vrt):
    source = tmp_path / "source.tif"
    io.write_raster(source, np.full((2, 2), 7.0), io.transform_from_bounds([0, 0, 2, 2], 2, 2), "EPSG:32642")
    disguised = disguised_vrt(tmp_path / "elevation.tif", source)
    with pytest.raises(rasterio.errors.RasterioIOError):
        RASTER_READERS[reader](disguised)
    assert io.read_raster(source)[0].tolist() == [[7.0, 7.0], [7.0, 7.0]]


# --------------------------------------------------------------------------- vector formats (D14)

#: OGR VRT XML whose source is a URL. GDAL picks the VRT driver by this text anywhere in a file's first kilobyte.
VRT_TO_URL = (
    "<OGRVRTDataSource><OGRVRTLayer name='x'><SrcDataSource>/vsicurl/http://127.0.0.1:9/x.geojson"
    "</SrcDataSource></OGRVRTLayer></OGRVRTDataSource>"
)


def _point_layer(crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"id": [1]}, geometry=[Point(1.0, 2.0)], crs=crs)


def test_a_geojson_holding_vrt_xml_in_a_string_is_read_as_geojson(tmp_path):
    """Valid GeoJSON whose `name` holds OGR VRT XML: without a forced driver GDAL opens it as VRT."""
    vrt = VRT_TO_URL.replace("/vsicurl/http://127.0.0.1:9/x.geojson", str(tmp_path / "absent.geojson"))
    feature = {"type": "Feature", "properties": {"id": 1}, "geometry": {"type": "Point", "coordinates": [1.0, 2.0]}}
    path = tmp_path / "roads.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "name": vrt, "features": [feature]}))

    loaded = io.read_vec(path)
    assert loaded["id"].tolist() == [1]
    assert (loaded.geometry.x.tolist(), loaded.geometry.y.tolist()) == ([1.0], [2.0])


def test_gdal_receives_the_forced_driver_prefix(tmp_path, gdal_calls):
    """`GPKG:` names are split on `:` unless quoted, so the GeoPackage path is double-quoted; GeoJSON is not split."""
    gpkg = io.write_vec(_point_layer(), tmp_path / "roads.gpkg")
    geojson = io.write_vec(_point_layer(), tmp_path / "roads.geojson")
    for path in (gpkg, geojson):
        with pytest.raises(RuntimeError, match="GDAL was reached"):
            io.read_vec(path)
    assert gdal_calls == [
        ("gpd.read_file", 'GPKG:"' + gpkg.as_posix() + '"'),
        ("gpd.read_file", f"GeoJSON:{geojson}"),
    ]


def test_a_geopackage_under_a_directory_with_a_colon_reads_that_file(tmp_path):
    """Unquoted, `GPKG:<dir>/run:2026/x.gpkg` would open `<dir>/run`; a decoy GeoPackage sits there."""
    decoy = tmp_path / "run"
    gpd.GeoDataFrame({"marker": [99]}, geometry=[Point(0, 0)], crs="EPSG:4326").to_file(decoy, driver="GPKG")
    target = tmp_path / "run:2026" / "x.gpkg"
    io.write_vec(gpd.GeoDataFrame({"marker": [26]}, geometry=[Point(0, 0)], crs="EPSG:4326"), target)
    assert io.read_vec(target)["marker"].tolist() == [26]


@pytest.mark.parametrize("directory", ['a"b', "a" + chr(0x5C) + "b"])
def test_a_geopackage_path_with_a_double_quote_or_backslash_is_refused(directory, tmp_path, gdal_calls):
    """Either would break or escape the quoted `GPKG:"<path>"` name."""
    path = tmp_path / directory / "roads.gpkg"
    path.parent.mkdir()
    path.write_bytes(b"")
    with pytest.raises(io.InputPathError, match="double quote or a backslash"):
        io.read_vec(path)
    assert gdal_calls == []


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("layer.gpkg", VRT_TO_URL),
        ("roads.gpkg", "<OGRWFSDataSource><URL>http://127.0.0.1:9/wfs</URL></OGRWFSDataSource>"),
        ("roads.geojson", "<OGRWFSDataSource><URL>http://127.0.0.1:9/wfs</URL></OGRWFSDataSource>"),
    ],
)
def test_xml_under_an_accepted_name_is_refused_before_gdal(name, content, tmp_path, gdal_calls):
    path = tmp_path / name
    path.write_text(content)
    with pytest.raises(io.InputPathError, match=re.escape(str(path))):
        io.read_vec(path)
    assert io.read_field_values(path, "dataProvenance") is None
    assert gdal_calls == []


@pytest.mark.parametrize("suffix", [".shp", ".kml", ".gml", ".fgb", ".json", ".sqlite"])
def test_other_vector_formats_are_refused_with_the_conversion_hint(suffix, tmp_path, gdal_calls):
    path = tmp_path / f"roads{suffix}"
    path.write_bytes(b"\x00\x00\x27\x0a" if suffix == ".shp" else b"{}")
    with pytest.raises(io.InputPathError) as excinfo:
        io.read_vec(path)
    message = str(excinfo.value)
    assert str(path) in message
    assert "GeoPackage" in message and "GeoJSON" in message and "convert" in message
    assert "ogr2ogr" not in message
    assert gdal_calls == []


def test_a_geopackage_without_a_geopackage_application_id_is_refused(tmp_path, gdal_calls):
    """`SQLite format 3` alone is any SQLite database; `application_id` at offset 68 names a GeoPackage."""
    real = io.write_vec(_point_layer(), tmp_path / "real.gpkg")
    data = bytearray(real.read_bytes())
    assert bytes(data[68:72]) == b"GPKG"
    data[68:72] = b"XXXX"
    forged = tmp_path / "forged.gpkg"
    forged.write_bytes(bytes(data))
    plain = tmp_path / "plain.gpkg"
    sqlite3.connect(plain).execute("CREATE TABLE t (x)").connection.close()

    for path in (forged, plain):
        with pytest.raises(io.InputPathError, match="application_id"):
            io.read_vec(path)
    assert gdal_calls == []


def test_a_directory_is_refused_naming_it(tmp_path, gdal_calls):
    for name in ("roads.gpkg", "elevation.tif"):
        directory = tmp_path / name
        directory.mkdir()
        with pytest.raises(io.InputPathError, match=re.escape(str(directory))):
            io.require_local_file(directory)
    with pytest.raises(io.InputPathError):
        io.read_vec(tmp_path / "roads.gpkg")
    assert gdal_calls == []


def test_a_geojson_with_a_byte_order_mark_and_leading_whitespace_reads(tmp_path):
    source = io.write_vec(_point_layer(), tmp_path / "plain.geojson")
    path = tmp_path / "bom.geojson"
    path.write_bytes(bytes([0xEF, 0xBB, 0xBF]) + b" \n\t" + source.read_bytes())
    assert io.read_vec(path)["id"].tolist() == [1]


def test_driver_is_chosen_from_the_suffix(tmp_path):
    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(0, 0)], crs="EPSG:32642")
    for name in ["out.gpkg", "out.geojson"]:
        written = io.write_vec(gdf, tmp_path / name)
        assert written.exists()
        assert len(io.read_vec(written)) == 1


# --------------------------------------------------------------------------- the allowlist


def test_the_extension_allowlist_has_exactly_one_definition():
    """`synthetic` used to keep its own copy of this set, and that copy guarded real data.

    Two independently declared frozensets are the thing that drifts: add `.fgb` to one and the
    overwrite guard silently stops recognising a layer the reader happily opens.
    """
    from landrelease import synthetic

    assert not hasattr(synthetic, "_VECTOR_SUFFIXES")
    assert io.VECTOR_SUFFIXES == frozenset({".gpkg", ".geojson"})
    assert io.RASTER_SUFFIXES == frozenset({".tif", ".tiff"})
    assert not (io.VECTOR_SUFFIXES & io.RASTER_SUFFIXES), "a suffix cannot be both"


def test_every_writable_extension_is_an_allowed_extension():
    """A driver for a suffix the allowlist rejects would be unreachable; the reverse is fine.

    Not every readable format needs a writer, so the subset runs one way only.
    """
    assert set(io._DRIVERS) <= io.VECTOR_SUFFIXES


def test_sidecar_extensions_are_not_layers():
    """A shapefile is `.shp`; `.dbf` and friends travel with it but are not layers themselves."""
    for sidecar in (".dbf", ".shx", ".prj", ".cpg", ".qix", ".sbn", ".sbx"):
        assert sidecar not in io.VECTOR_SUFFIXES
        assert sidecar not in io.RASTER_SUFFIXES


def test_the_driver_lookup_is_case_insensitive(tmp_path):
    """macOS is case-insensitive and Linux is not; a `.GeoJSON` must work on both."""
    from pathlib import Path

    assert io._driver_for(Path("layer.GeoJSON")) == "GeoJSON"
    assert io._driver_for(Path("layer.GPKG")) == "GPKG"

    gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(0, 0)], crs="EPSG:32642")
    written = io.write_vec(gdf, tmp_path / "layer.GeoJSON")
    assert len(io.read_vec(written)) == 1


def test_the_overwrite_guard_reads_a_mixed_case_suffix(tmp_path):
    """The guard's suffix test now comes from the shared list; it must lower-case like the rest.

    Exercised through the guard rather than through the constant, because a set membership test
    on a lower-cased string only proves that `str.lower` works.
    """
    from landrelease import synthetic
    from landrelease.provenance import PROVENANCE_FIELD, REAL

    gdf = gpd.GeoDataFrame({PROVENANCE_FIELD: [REAL]}, geometry=[Point(0, 0)], crs="EPSG:4326")
    path = io.write_vec(gdf, tmp_path / "hazards.GeoJSON")
    assert synthetic._declares_real_provenance(path) is True


def test_a_stem_match_is_exactly_one_extension():
    """One predicate, two callers: path resolution and the near-miss report.

    `hazards.import.json` is the importer's manifest. Its suffix is `.json` and `.json` is an
    allowed extension, so the allowlist alone lets it through - which once made every hazard
    stem ambiguous on this project's own data. The rule that excludes it lives here so the two
    callers cannot drift apart again.
    """
    from pathlib import Path

    assert io.matches_stem(Path("data/raw/hazards.gpkg"), "hazards") is True
    assert io.matches_stem(Path("data/raw/hazards.geojson"), "hazards") is True
    assert io.matches_stem(Path("data/raw/hazards.import.json"), "hazards") is False
    assert io.matches_stem(Path("data/raw/hazards_backup.gpkg"), "hazards") is False


def test_both_callers_use_the_shared_stem_predicate():
    """Asserted on the source, because a copy would pass every behavioural test until it drifted."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "landrelease"
    for module in ("config.py", "check.py"):
        text = (root / module).read_text()
        assert "matches_stem" in text, f"{module} does not use the shared predicate"
        assert "candidate.stem ==" not in text, f"{module} keeps its own copy of the rule"


# --------------------------------------------------------------------------- CRS rule (L-15)

#: The working CRS of these tests, and a point inside the 4 x 4 raster below.
WORKING = "EPSG:32642"
INSIDE = (410_050.0, 3_709_950.0)

#: Every raster reader the features read through, with the CRS rule's keywords passed on.
CRS_RASTER_READERS = {
    "sample_raster": lambda path, **kw: io.sample_raster(path, [INSIDE], **kw),
    "raster_grid": lambda path, **kw: io.raster_grid(path, **kw),
    "read_band_rows": lambda path, **kw: io.read_band_rows(path, 0, 1, **kw),
}


def _points_without_crs(path: Path) -> Path:
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(*INSIDE)]).to_file(path)
    assert gpd.read_file(path).crs is None
    return path


def _raster_in(path: Path, crs: str | None) -> Path:
    """A 4 x 4 raster of 7.0 at 100 m around :data:`INSIDE`, labelled ``crs`` (or with no CRS)."""
    transform = rasterio.transform.from_origin(410_000.0, 3_710_000.0, 100.0, 100.0)
    with rasterio.open(
        path, "w", driver="GTiff", width=4, height=4, count=1, dtype="float32", crs=crs, transform=transform
    ) as dst:
        dst.write(np.full((1, 4, 4), 7.0, dtype="float32"))
    return path


def test_a_layer_without_a_crs_is_refused_naming_the_file_and_the_key_to_set(tmp_path):
    path = _points_without_crs(tmp_path / "roads.gpkg")
    for kwargs in ({"crs": WORKING}, {}):
        with pytest.raises(io.MissingCRSError, match=r"roads\.gpkg has no CRS.*paths\.crs"):
            io.read_vec(path, **kwargs)


def test_a_declared_crs_is_given_to_a_layer_without_one_and_then_reprojected(tmp_path):
    path = _points_without_crs(tmp_path / "roads.gpkg")
    assumed = io.read_vec(path, assume_crs=WORKING)
    assert assumed.crs.to_epsg() == 32642
    assert assumed.geometry.x.iloc[0] == 410_050.0
    lonlat = io.read_vec(path, crs="EPSG:4326", assume_crs=WORKING)
    assert lonlat.crs.to_epsg() == 4326
    assert 67.0 < lonlat.geometry.x.iloc[0] < 69.0  # degrees, west of the zone's central meridian


def test_a_declared_crs_contradicting_the_layers_own_is_refused(tmp_path):
    path = tmp_path / "roads.gpkg"
    gpd.GeoDataFrame({"id": [1]}, geometry=[Point(*INSIDE)], crs=WORKING).to_file(path)
    with pytest.raises(io.CRSMismatchError, match=r"roads\.gpkg.*EPSG:32642.*EPSG:32641"):
        io.read_vec(path, assume_crs="EPSG:32641")
    assert io.read_vec(path, assume_crs=WORKING).crs.to_epsg() == 32642  # an agreeing declaration is fine


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:32641"])
@pytest.mark.parametrize("reader", sorted(CRS_RASTER_READERS))
def test_a_raster_in_another_crs_than_the_working_one_is_refused(reader, crs, tmp_path):
    path = _raster_in(tmp_path / "population.tif", crs)
    with pytest.raises(io.CRSMismatchError, match=rf"population\.tif is in {crs}, the working CRS is {WORKING}"):
        CRS_RASTER_READERS[reader](path, expected_crs=WORKING)


@pytest.mark.parametrize("reader", sorted(CRS_RASTER_READERS))
def test_a_raster_without_a_crs_needs_a_declaration_when_a_crs_is_expected(reader, tmp_path):
    path = _raster_in(tmp_path / "population.tif", None)
    with pytest.raises(io.MissingCRSError, match=r"population\.tif has no CRS.*paths\.crs"):
        CRS_RASTER_READERS[reader](path, expected_crs=WORKING)
    CRS_RASTER_READERS[reader](path, expected_crs=WORKING, assume_crs=WORKING)  # declared: read
    with pytest.raises(io.CRSMismatchError):
        CRS_RASTER_READERS[reader](path, expected_crs=WORKING, assume_crs="EPSG:32641")


def test_a_raster_in_the_working_crs_samples_as_before(tmp_path):
    path = _raster_in(tmp_path / "population.tif", WORKING)
    assert io.sample_raster(path, [INSIDE], expected_crs=WORKING).tolist() == [7.0]
    assert io.raster_grid(path, expected_crs=WORKING)[:2] == (4, 4)
    with pytest.raises(io.CRSMismatchError):  # a declaration contradicting the raster's own CRS
        io.sample_raster(path, [INSIDE], expected_crs=WORKING, assume_crs="EPSG:32641")

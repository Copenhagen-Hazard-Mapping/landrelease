# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pre-flight check.

The bar for a pre-flight command is not that it prints something, but that its verdict
matches what a run would actually do: nothing it passes may then fail, and the faults worth
having a check for are the ones a run does *not* raise on.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from shapely.geometry import Point

from landrelease import io
from landrelease.check import ERROR, INFO, WARN, check_config
from landrelease.provenance import PROVENANCE_FIELD


def _messages(report, level, scope=None):
    return [f.message for f in report.of(level) if scope is None or f.scope == scope]


def test_a_complete_scene_passes(scene):
    report = check_config(scene)
    assert report.ok, [str(f) for f in report.of(ERROR)]
    assert report.of(INFO), "a passing report should still state what it found"


def test_a_missing_required_layer_is_an_error_naming_it(scene):
    scene.path("roads").unlink()
    report = check_config(scene)
    assert not report.ok
    messages = _messages(report, ERROR, "roads")
    assert any("not found" in m and "roads" in m for m in messages)
    # and it says what would satisfy it, which the bare path never did
    assert any(".gpkg" in m or ".geojson" in m for m in messages)


def test_a_missing_required_raster_is_an_error(scene):
    scene.path("elevation").unlink()
    report = check_config(scene)
    assert not report.ok
    assert any("required" in m and "raster" in m for m in _messages(report, ERROR, "elevation"))


def test_a_missing_optional_layer_is_only_a_warning(scene):
    scene.path("health").unlink()
    report = check_config(scene)
    assert report.ok, "an optional layer must not block a run"
    messages = _messages(report, WARN, "health")
    assert any("not found" in m and "optional" in m for m in messages)


def test_an_unreadable_layer_is_an_error(scene):
    scene.path("buildings").write_bytes(b"not a geopackage")
    report = check_config(scene)
    assert not report.ok
    assert any("unreadable" in m for m in _messages(report, ERROR, "buildings"))


def test_a_shapefile_layer_is_an_error_with_the_conversion_hint(scene):
    """Vector inputs are GeoPackage or GeoJSON (D14): a shapefile is refused, and the report says what to do."""
    import dataclasses

    shapefile = scene.root / "data" / "raw" / "roads_shp" / "roads.shp"
    shapefile.parent.mkdir()
    io.read_vec(scene.path("roads")).to_file(shapefile, driver="ESRI Shapefile")
    cfg = dataclasses.replace(scene, paths=dataclasses.replace(scene.paths, roads=shapefile))

    report = check_config(cfg)
    assert not report.ok
    errors = _messages(report, ERROR, "roads")
    assert any(str(shapefile) in m and "convert" in m and "GeoPackage" in m for m in errors), errors
    assert not any("ogr2ogr" in m for m in errors)


def test_a_raster_holding_vrt_xml_is_an_error_as_the_run_would_refuse_it(scene, disguised_vrt):
    """`check` opens rasters with the readers' rules (D11): a `.tif` that is VRT XML is refused, not followed."""
    source = scene.root / "elsewhere" / "elevation_source.tif"
    source.parent.mkdir()
    scene.path("elevation").rename(source)
    disguised_vrt(scene.path("elevation"), source)
    report = check_config(scene)
    assert not report.ok
    assert any("unreadable" in m for m in _messages(report, ERROR, "elevation"))


def test_hazards_that_miss_the_boundary_are_an_error(scene):
    """The fault this command exists for: the run completes and the model is meaningless."""
    hazards = io.read_vec(scene.path("hazards"))
    moved = hazards.set_geometry(hazards.geometry.translate(xoff=500_000, yoff=500_000))
    io.write_vec(moved, scene.path("hazards"))

    report = check_config(scene)
    assert not report.ok
    assert any("no hazard polygon intersects the boundary" in m for m in _messages(report, ERROR, "boundary"))


def test_a_declared_type_field_that_is_absent_is_a_warning(scene):
    """`nearest_attributes` falls back to 'unknown' with only a log line."""
    health = io.read_vec(scene.path("health")).drop(columns=["amenity"])
    io.write_vec(health, scene.path("health"))
    report = check_config(scene)
    assert report.ok
    assert any("type_field 'amenity' is absent" in m for m in _messages(report, WARN, "health"))


def test_a_declared_value_field_that_is_absent_is_a_warning(scene):
    conflicts = io.read_vec(scene.path("conflicts")).drop(columns=["best"])
    io.write_vec(conflicts, scene.path("conflicts"))
    report = check_config(scene)
    assert report.ok
    assert any("value field 'best' is absent" in m for m in _messages(report, WARN, "conflicts"))


def test_an_undeclared_provenance_is_flagged(scene):
    """A layer with no provenance is warned about; the generator's own output is not.

    `synth` stamps `dataProvenance: synthetic` on every vector layer it writes, so the warning
    is exercised by stripping the column rather than by relying on the scene lacking it.
    """
    stripped = io.read_vec(scene.path("hazards")).drop(columns=[PROVENANCE_FIELD])
    io.write_vec(stripped, scene.path("hazards"))
    report = check_config(scene)
    assert any(PROVENANCE_FIELD in m for m in _messages(report, WARN, "hazards"))

    hazards = io.read_vec(scene.path("hazards"))
    hazards[PROVENANCE_FIELD] = "real"
    io.write_vec(hazards, scene.path("hazards"))
    report = check_config(scene)
    assert not any(PROVENANCE_FIELD in m for m in _messages(report, WARN, "hazards"))
    assert any("real" in m for m in _messages(report, INFO, "hazards"))


def test_an_all_nodata_raster_is_a_warning(scene):
    _, transform, crs = io.read_raster(scene.path("elevation"))
    io.write_raster(scene.path("elevation"), np.full((40, 40), -9999.0), transform, crs, nodata=-9999.0)
    report = check_config(scene)
    assert report.ok
    assert any("nodata" in m for m in _messages(report, WARN, "elevation"))


def test_hazards_with_no_area_are_an_error(scene):
    points = io.read_vec(scene.path("hazards"))
    io.write_vec(points.set_geometry([Point(p.centroid) for p in points.geometry]), scene.path("hazards"))
    report = check_config(scene)
    assert not report.ok
    assert any("positive area" in m for m in _messages(report, ERROR, "hazards"))


def test_the_report_states_the_scale_the_run_will_have(scene):
    report = check_config(scene)
    text = " ".join(_messages(report, INFO))
    expected = scene.synthetic.n_hazards * scene.sampling.positives_per_polygon
    assert f"~{expected} positive(s)" in text
    assert "block(s)" in text and "metric) CRS resolves to" in text
    assert str(scene.features.feature_set) in text


def test_a_grid_above_predict_max_grid_cells_is_an_error_naming_the_setting(scene):
    """D11: the run would refuse this grid (`heatmap.grid_axes`), so `check` reports it as an ERROR."""
    small = dataclasses.replace(scene, predict=dataclasses.replace(scene.predict, max_grid_cells=10))
    report = check_config(small)
    assert not report.ok
    errors = _messages(report, ERROR, "boundary")
    assert any("predict.max_grid_cells = 10" in m and "cells" in m for m in errors), errors
    assert check_config(scene).ok


def test_the_verdict_matches_what_a_run_actually_does(scene):
    """No false negatives: nothing the check passes may then fail on the same config."""
    from landrelease.pipeline import Pipeline

    report = check_config(scene)
    assert report.ok
    Pipeline(scene).run_all()  # must not raise


def test_cli_exit_code_and_json_report(scene, tmp_path, capsys):
    from landrelease.cli import main

    config = tmp_path / "configs" / "run.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({"root": str(scene.root), **scene.raw}))

    out = tmp_path / "report.json"
    assert main(["check", "--config", str(config), "--json", str(out)]) == 0
    assert "ready to run" in capsys.readouterr().out
    payload = json.loads(out.read_text())
    assert payload["ok"] is True
    assert payload["counts"]["error"] == 0
    assert {"level", "scope", "message"} <= set(payload["findings"][0])

    scene.path("boundary").unlink()
    assert main(["check", "--config", str(config)]) == 1
    assert "NOT ready" in capsys.readouterr().out


# ---------------------------------------------------------------------------- report structure


def test_the_json_report_declares_its_schema_version(scene):
    """The dashboard reads this file; a version is what lets it refuse a shape it cannot read."""
    from landrelease.check import SCHEMA_VERSION

    payload = check_config(scene).to_dict()
    assert payload["schema_version"] == SCHEMA_VERSION
    assert SCHEMA_VERSION.startswith("landrelease/check-report/")


def test_every_pre_a2_json_key_survives(scene):
    """Additive only: a consumer written against the old shape must keep working."""
    payload = check_config(scene).to_dict()

    assert {"ok", "counts", "findings"} <= set(payload)
    assert payload["ok"] is True
    assert set(payload["counts"]) == {ERROR, WARN, INFO}
    assert all({"level", "scope", "message"} <= set(f) for f in payload["findings"])


def test_a_finding_without_a_fix_omits_the_key(scene):
    """Absent, not null: a consumer can test for the key rather than for a value."""
    payload = check_config(scene).to_dict()
    without = [f for f in payload["findings"] if "fix" not in f]
    assert without, "the fixture should produce findings that name no single action"
    assert all(f.get("fix") != "" for f in payload["findings"])


def test_a_fix_is_carried_as_its_own_field_not_appended_to_the_message():
    """A JSON interface that needs a regex to separate action from observation is not one a
    consumer can rely on."""
    from landrelease.check import CheckReport

    report = CheckReport()
    report.add(ERROR, "hazards", "required layer missing", fix="drop hazards.gpkg into data/raw/")

    entry = report.to_dict()["findings"][0]
    assert entry["message"] == "required layer missing"
    assert entry["fix"] == "drop hazards.gpkg into data/raw/"
    # and the human rendering shows it on its own line, indented under the observation
    rendered = report.render()
    assert "fix: drop hazards.gpkg into data/raw/" in rendered
    assert rendered.splitlines()[0].endswith("required layer missing")


def test_the_human_report_keeps_one_layer_together():
    """A reader fixing `hazards` wants everything about `hazards` in one block."""
    from landrelease.check import CheckReport

    report = CheckReport()
    report.add(INFO, "roads", "6 feature(s)")
    report.add(WARN, "hazards", "few positives")
    report.add(INFO, "roads", "CRS EPSG:32642")
    report.add(ERROR, "hazards", "missing")

    scopes = [line.split()[1] for line in report.render().splitlines() if line.strip() and "  " in line][:4]
    assert scopes == ["hazards", "hazards", "roads", "roads"], scopes


def test_scopes_are_ordered_by_their_worst_finding():
    """Whatever is broken belongs at the top, not wherever the checks happened to run."""
    from landrelease.check import CheckReport

    report = CheckReport()
    report.add(INFO, "aaa_first_alphabetically", "fine")
    report.add(ERROR, "zzz_last_alphabetically", "broken")

    first = report.render().splitlines()[0]
    assert "zzz_last_alphabetically" in first


def test_severity_order_within_one_layer():
    from landrelease.check import CheckReport

    report = CheckReport()
    report.add(INFO, "hazards", "an observation")
    report.add(ERROR, "hazards", "a blocker")
    report.add(WARN, "hazards", "a caution")

    levels = [line.split()[0] for line in report.render().splitlines() if line.startswith(("ERROR", "WARN", "INFO"))]
    assert levels == ["ERROR", "WARN", "INFO"]


def test_grouping_did_not_change_the_verdict_or_the_exit_rule(scene):
    """Group 1 rearranges; it decides nothing."""
    report = check_config(scene)
    assert report.ok is (not report.of(ERROR))
    assert report.render().rstrip().endswith("ready to run")


# ---------------------------------------------------------------------------- missing layers


def _missing(key, path, *, level=ERROR, roles="", raster=False):
    """Run the missing-layer reporter on one path and return its findings."""
    from landrelease.check import CheckReport, _missing_layer_findings

    report = CheckReport()
    _missing_layer_findings(report, key, path, level=level, roles=roles, raster=raster)
    return report.findings


def test_a_missing_stem_names_the_accepted_extensions(tmp_path):
    """`data/raw/boundary` alone reads like a file with a lost extension; it is a rule."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    first = _missing("boundary", raw / "boundary")[0]
    assert "a stem" in first.message
    for suffix in (".gpkg", ".geojson"):
        assert suffix in first.message
    assert ".shp" not in first.message
    assert first.fix and "boundary" in first.fix


def test_the_accepted_extensions_come_from_the_shared_allowlist(tmp_path):
    """Never a second hand-kept list - that is the drift 0357afd removed."""
    from landrelease import io

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    vector = _missing("boundary", raw / "boundary")[0].message
    assert all(s in vector for s in io.VECTOR_SUFFIXES)
    assert not any(s in vector for s in io.RASTER_SUFFIXES)

    raster = _missing("elevation", raw / "elevation", raster=True)[0].message
    assert all(s in raster for s in io.RASTER_SUFFIXES)


def test_a_wrong_extension_is_named_with_both_fixes(tmp_path):
    """The real workspace's case: waterways.geojson on disk, waterways.gpkg in the config."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "waterways.geojson").write_text("{}")

    findings = _missing("waterways", raw / "waterways.gpkg")
    near = [f for f in findings if "waterways.geojson" in f.message]
    assert len(near) == 1
    assert near[0].level == WARN
    assert "rename" in near[0].fix and "stem" in near[0].fix


def test_an_unreadable_format_gets_a_conversion_command(tmp_path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "waterways.gdb").write_text("x")

    near = [f for f in _missing("waterways", raw / "waterways.gpkg") if "waterways.gdb" in f.message]
    assert len(near) == 1
    assert "not a format this pipeline reads" in near[0].message
    assert near[0].fix.startswith("convert it: ogr2ogr -f GPKG ")
    assert str(raw / "waterways.gdb") in near[0].fix


def test_the_two_near_miss_findings_are_never_merged(tmp_path):
    """The fixes differ, so a merged message makes the reader work out which half is theirs."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "waterways.geojson").write_text("{}")
    (raw / "waterways.gdb").write_text("x")

    findings = _missing("waterways", raw / "waterways.gpkg")
    assert len(findings) == 3, [f.message for f in findings]
    assert sum("waterways.geojson" in f.message for f in findings) == 1
    assert sum("waterways.gdb" in f.message for f in findings) == 1


def test_an_empty_directory_still_says_what_would_satisfy_the_layer(tmp_path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    findings = _missing("waterways", raw / "waterways")
    assert len(findings) == 1, "nothing is nearby, so nothing may be claimed"
    assert ".gpkg" in findings[0].message


def test_a_directory_that_does_not_exist_is_not_an_error_of_its_own(tmp_path):
    """A workspace where data/raw was never created still gets one clear finding."""
    findings = _missing("waterways", tmp_path / "nowhere" / "waterways")
    assert len(findings) == 1


def test_the_configured_file_itself_is_never_reported_as_a_near_miss(tmp_path):
    """A layer that exists is not missing; a near miss must never name the file we asked for."""
    from landrelease.check import near_misses

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    target = raw / "waterways.gpkg"
    target.write_text("x")
    (raw / "waterways.geojson").write_text("{}")

    names = [m.path.name for m in near_misses(target)]
    assert names == ["waterways.geojson"]


def test_a_double_suffixed_sidecar_is_not_a_near_miss(tmp_path):
    """`hazards.import.json` carries a `.json` suffix but is the importer's manifest.

    Stem resolution ignores it (a candidate must carry exactly one suffix) and so must this:
    advising a reader to rename it to `hazards.gpkg`, or to run ogr2ogr over it, would damage
    the workspace. Same rule, same reason, in both places.
    """
    from landrelease.check import near_misses

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "hazards.import.json").write_text("{}")

    assert near_misses(raw / "hazards.gpkg") == []


def test_missing_optional_layers_stay_warnings(tmp_path):
    """Group 2 rewords; it does not re-grade."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    findings = _missing("financial", raw / "financial", level=WARN, roles="optional")
    assert all(f.level == WARN for f in findings)


# ---------------------------------------------------------------------------- hazard spacing


def _squares(centres, half=5.0):
    """A GeoSeries of small squares at the given centres, in a metric CRS."""
    import geopandas as gpd
    from shapely.geometry import box

    return gpd.GeoSeries([box(x - half, y - half, x + half, y + half) for x, y in centres], crs="EPSG:32642")


def test_the_median_spacing_of_a_lattice_is_its_pitch():
    from landrelease.block_size import centroid_spread

    pitch = 250.0
    centres = [(i * pitch, j * pitch) for i in range(6) for j in range(6)]
    spread = centroid_spread(_squares(centres))

    assert spread.n_polygons == 36
    assert spread.n_unique == 36
    assert spread.n_duplicated == 0
    assert spread.median_m == pytest.approx(pitch)
    assert spread.max_m == pytest.approx(pitch)


def test_duplicates_do_not_move_the_spacing():
    """The reason unique centroids exist: zero-distance pairs would drag p90 to the floor."""
    from landrelease.block_size import centroid_spread

    pitch = 250.0
    centres = [(i * pitch, 0.0) for i in range(10)]
    clean = centroid_spread(_squares(centres))
    duplicated = centroid_spread(_squares(centres + centres))  # every record twice

    assert duplicated.n_polygons == 20
    assert duplicated.n_unique == 10
    assert duplicated.n_duplicated == 20, "every polygon shares its centroid with one other"
    assert duplicated.median_m == pytest.approx(clean.median_m)
    assert duplicated.p90_m == pytest.approx(clean.p90_m)


def test_centroids_within_a_metre_are_one_location():
    """A re-digitised copy sits a few decimetres away; exact equality would miss it."""
    from landrelease.block_size import CENTROID_ROUNDING_M, centroid_spread

    assert CENTROID_ROUNDING_M == 1.0
    near = centroid_spread(_squares([(0.0, 0.0), (0.4, 0.0), (500.0, 0.0)]))
    assert near.n_unique == 2 and near.n_duplicated == 2

    apart = centroid_spread(_squares([(0.0, 0.0), (2.0, 0.0), (500.0, 0.0)]))
    assert apart.n_unique == 3 and apart.n_duplicated == 0, "2 m apart are genuine neighbours"


def test_one_polygon_has_no_nearest_neighbour():
    from landrelease.block_size import centroid_spread

    spread = centroid_spread(_squares([(0.0, 0.0)]))
    assert spread.n_unique == 1
    assert spread.median_m is None and spread.p90_m is None and spread.max_m is None


def test_polygons_all_in_one_place_report_no_spacing_but_do_report_duplicates():
    from landrelease.block_size import centroid_spread

    spread = centroid_spread(_squares([(0.0, 0.0)] * 5))
    assert spread.n_unique == 1
    assert spread.n_duplicated == 5
    assert spread.median_m is None


def test_an_empty_layer_is_not_an_error_of_its_own():
    from landrelease.block_size import centroid_spread

    spread = centroid_spread(_squares([]))
    assert spread == type(spread)(0, 0, 0, None, None, None)


def test_the_spacing_finding_reports_all_three_figures(scene):
    report = check_config(scene)
    spacing = [m for m in _messages(report, INFO, "evaluation") if "hazard spacing" in m]
    assert len(spacing) == 1
    for phrase in ("median", "90th percentile", "at most"):
        assert phrase in spacing[0]


def test_the_duplicates_finding_is_advisory_and_names_a_later_step(scene):
    """`check` observes duplicates; removing them is a later step, and neither blocks a run."""
    hazards = io.read_vec(scene.path("hazards"))
    io.write_vec(gpd_concat(hazards), scene.path("hazards"))

    report = check_config(scene)
    duplicates = [f for f in report.findings if "share a centroid" in f.message]
    assert len(duplicates) == 1
    assert duplicates[0].level == WARN
    assert "a later step" in duplicates[0].fix
    assert "A4" not in duplicates[0].fix
    assert "1 m" in duplicates[0].message
    assert report.ok, "a duplicate record must not block a run"


def gpd_concat(frame):
    """The same layer twice, as a duplicate-laden export would arrive."""
    import geopandas as gpd
    import pandas as pd

    return gpd.GeoDataFrame(pd.concat([frame, frame], ignore_index=True), crs=frame.crs)


def test_a_clean_layer_reports_no_duplicates(scene):
    report = check_config(scene)
    assert not [f for f in report.findings if "share a centroid" in f.message]


# ---------------------------------------------------------------------- block-size advice


@pytest.mark.parametrize(
    ("p90_m", "expected"),
    [
        (16_493.0, 16_500.0),  # rounds up to the next 500
        (1_840.0, 2_000.0),
        (2_000.0, 2_000.0),  # already on a step, stays put
        (501.0, 1_000.0),
        (500.0, 500.0),
        (100.0, 500.0),  # the floor
        (0.0, 500.0),
    ],
)
def test_the_recommendation_rule(p90_m, expected):
    """max(500, ceil(p90 / 500) * 500), pinned on known inputs including both edges."""
    from landrelease.block_size import recommend_block_size

    assert recommend_block_size(p90_m).value_m == expected


def test_the_value_and_its_reasoning_are_returned_together():
    """A caller must not be able to print the number without the sentence behind it."""
    from landrelease.block_size import recommend_block_size

    advice = recommend_block_size(1_840.0)
    assert advice.value_m == 2_000.0
    assert "90th percentile" in advice.rule and "1,840" in advice.rule
    assert "rounded up" in advice.rule


def test_the_floor_case_says_it_was_floored():
    from landrelease.block_size import recommend_block_size

    assert "floored" in recommend_block_size(100.0).rule
    assert "floored" not in recommend_block_size(2_000.0).rule


def test_the_recommendation_finding_carries_all_four_numbers(scene):
    """Recommendation, rule, the configured value, and what it would cost in blocks."""
    report = check_config(scene)
    found = [m for m in _messages(report, INFO, "evaluation") if "recommended" in m]
    assert len(found) == 1
    message = found[0]

    assert "recommended evaluation.block_size_m" in message
    assert "90th percentile" in message
    assert f"your config says {scene.evaluation.block_size_m:g} m" in message
    assert f"evaluation.n_splits {scene.evaluation.n_splits}" in message
    assert "block(s), against" in message


def test_the_recommendation_states_its_limitation(scene):
    """The number is defensible; it is not a measurement of what it stands in for."""
    from landrelease.block_size import BLOCK_SIZE_CAVEAT

    report = check_config(scene)
    message = next(m for m in _messages(report, INFO, "evaluation") if "recommended" in m)
    assert BLOCK_SIZE_CAVEAT in message
    assert "Roberts et al. 2017" in message
    assert "proxy" in message


def test_the_recommendation_never_gates(scene):
    """A config far from the recommendation is advised, not blocked."""
    import dataclasses

    far = dataclasses.replace(scene, evaluation=dataclasses.replace(scene.evaluation, block_size_m=10.0))
    report = check_config(far)
    assert report.ok
    assert not report.of(ERROR)
    assert any("recommended" in m for m in _messages(report, INFO, "evaluation"))


def test_a_config_already_on_the_recommendation_is_offered_no_fix(scene):
    """Nothing to do is said by saying nothing, not by an instruction to change nothing.

    The recommended value depends on the fixture's generated scene, so it is read from the
    first report rather than hard-coded; the assertion under test is the behaviour when config
    and recommendation agree, not the number they agree on.
    """
    import dataclasses

    from landrelease.block_size import centroid_spread, recommend_block_size

    hazards = io.read_vec(scene.path("hazards")).to_crs("EPSG:32642")
    recommended = recommend_block_size(centroid_spread(hazards.geometry).p90_m).value_m

    before = next(f for f in check_config(scene).findings if "recommended" in f.message)
    assert before.fix is not None, "the fixture should start away from the recommendation"

    aligned = dataclasses.replace(scene, evaluation=dataclasses.replace(scene.evaluation, block_size_m=recommended))
    after = next(f for f in check_config(aligned).findings if "recommended" in f.message)
    assert after.fix is None


def test_no_recommendation_without_a_nearest_neighbour(scene):
    """One distinct location gives no p90, so there is nothing to recommend from."""
    hazards = io.read_vec(scene.path("hazards"))
    io.write_vec(hazards.iloc[[0]], scene.path("hazards"))

    report = check_config(scene)
    assert not [m for m in _messages(report, INFO, "evaluation") if "recommended" in m]
    assert any("cannot be measured" in m for m in _messages(report, INFO, "evaluation"))


# ---------------------------------------------------------------------- label states


def _with_label_states(scene, states):
    """Write `label_state` onto the hazard layer and return the fresh report.

    The layer is trimmed to the number of states given, so the counts asserted below are exact
    literals rather than something that moves if the fixture's polygon count ever changes.
    """
    states = list(states)
    hazards = io.read_vec(scene.path("hazards")).iloc[: len(states)].copy()
    assert len(hazards) == len(states), "the fixture must have at least this many polygons"
    hazards["label_state"] = states
    io.write_vec(hazards, scene.path("hazards"))
    return check_config(scene)


def test_an_absent_column_stays_a_warning_and_says_what_happens_today(scene):
    """Severity is a later step's decision, and CHM's; only the wording is settled here."""
    report = check_config(scene)
    absent = [f for f in report.findings if "no 'label_state' column" in f.message]
    assert len(absent) == 1
    assert absent[0].level == WARN
    assert "admitted as positive evidence today" in absent[0].message
    assert report.ok


def test_the_breakdown_counts_each_state_and_says_what_the_policy_makes_of_it(scene):
    report = _with_label_states(
        scene, ["positive", "positive", "unknown", "zero", "zero", "positive", "positive", "unknown"]
    )
    breakdown = next(m for m in _messages(report, INFO, "labels") if "label_state on" in m)

    assert "positive 4 (admitted)" in breakdown
    assert "unknown 2 (admitted)" in breakdown
    assert "zero 2 (excluded)" in breakdown
    assert "under the configured policy" in breakdown


def test_a_null_and_an_empty_string_are_counted_and_named_separately(scene):
    """They behave oppositely, so one number covering both would be half false.

    A null reads as `undeclared` and is admitted; an empty string matches no state in the
    policy and is excluded. The finding has to say which is which.
    """
    report = _with_label_states(scene, ["positive", "positive", "unknown", "zero", "zero", "", None, "positive"])
    empties = [f for f in report.findings if "null" in f.message and "empty string" in f.message]
    assert len(empties) == 1
    message = empties[0].message

    assert "1 record(s) leave 'label_state' null" in message
    assert "is admitted as positive evidence today" in message
    assert "1 record(s) carry an empty string" in message
    assert "is excluded today" in message
    assert "no 'label_state' column" in message, "and neither is the same as an absent column"
    assert empties[0].level == WARN
    assert report.ok


def test_an_empty_string_state_is_named_not_left_blank(scene):
    """`(blank) 1 (excluded)` reads; a bare space in a list does not."""
    report = _with_label_states(scene, ["positive", "", "", "positive", "positive", "positive", "positive", "positive"])
    breakdown = next(m for m in _messages(report, INFO, "labels") if "label_state on" in m)
    assert "(blank) 2 (excluded)" in breakdown


def test_the_label_findings_describe_and_never_advise(scene):
    """Whether the policy changes is a later step's, and CHM's. `check` reports what it does today.

    The one thing every label finding may say about the policy is where it lives.
    """
    for states in (None, ["positive", "zero", "unknown", "zero", "", None, "positive", "zero"]):
        report = check_config(scene) if states is None else _with_label_states(scene, states)
        for finding in [f for f in report.findings if f.scope == "labels"]:
            text = f"{finding.message} {finding.fix or ''}".lower()
            assert "as negatives" not in text, "suggesting a use for zero records is a later step's call"
            assert "should" not in text
            assert "recommend" not in text
            if finding.fix:
                assert (
                    "policy lives in sampling.positive_label_states" in finding.fix
                    or "mission principle 2" in finding.fix
                ), finding.fix


def test_no_admitted_polygon_is_still_an_error(scene):
    """The one label finding that gates, untouched by this phase."""
    report = _with_label_states(scene, ["zero"] * 8)
    assert not report.ok
    assert any("no hazard polygon is admitted" in m for m in _messages(report, ERROR, "labels"))


def test_a_mostly_unknown_corpus_is_flagged_as_learning_where_survey_happened(scene):
    report = _with_label_states(scene, ["unknown"] * 7 + ["positive"])
    weak = [f for f in report.findings if "learning where survey happened" in f.message]
    assert len(weak) == 1
    assert weak[0].level == WARN
    assert "mission principle 2" in weak[0].fix
    assert report.ok


def _with_findings_evidence(scene):
    """Eight records as the merged layer carries them: state, evidence and the findings count.

    Under `[positive]` six are excluded. Two are part 3 of the CHM decision - `unknown`, evidence
    `none`, no findings value; the other four are excluded for another reason: a findings value of
    0, a contradictory record, and two `zero` records.
    """
    hazards = io.read_vec(scene.path("hazards")).iloc[:8].copy()
    assert len(hazards) == 8, "the fixture must have at least this many polygons"
    rows = [
        ("positive", "finds", 3.0),
        ("positive", "cha_class", None),
        ("unknown", "none", None),
        ("unknown", "none", None),
        ("unknown", "none", 0.0),
        ("unknown", "contradictory", None),
        ("zero", "cancellation", None),
        ("zero", "cleared_no_finds", 0.0),
    ]
    hazards["label_state"] = [r[0] for r in rows]
    hazards["label_evidence"] = [r[1] for r in rows]
    hazards["source_count"] = [np.nan if r[2] is None else r[2] for r in rows]
    io.write_vec(hazards, scene.path("hazards"))


def _strict(scene):
    import dataclasses

    return dataclasses.replace(scene, sampling=dataclasses.replace(scene.sampling, positive_label_states=["positive"]))


def _blank_findings_lines(report):
    return [m for m in _messages(report, INFO, "labels") if "blank or absent findings" in m]


def test_the_blank_findings_share_of_the_exclusion_is_named(scene):
    """Part 3 of the CHM decision is a subset of what `[positive]` excludes, and the report says how much."""
    _with_findings_evidence(scene)
    report = check_config(_strict(scene))
    lines = _blank_findings_lines(report)

    assert len(lines) == 1
    assert "2 of the 6 record(s) excluded as positive evidence" in lines[0]
    assert "the other 4 are excluded for another reason" in lines[0]
    assert report.ok


def test_the_blank_findings_line_counts_only_excluded_records(scene):
    """Under the default policy `unknown` is admitted, so none of the exclusion is for a blank findings field."""
    _with_findings_evidence(scene)
    lines = _blank_findings_lines(check_config(scene))

    assert len(lines) == 1
    assert "0 of the 2 record(s) excluded as positive evidence" in lines[0]
    assert "the other 2 are excluded for another reason" in lines[0]


def test_without_evidence_columns_the_blank_findings_line_is_absent(scene):
    """A layer of plain polygons has no findings field to report on; the line is omitted, not guessed."""
    _with_label_states(scene, ["positive", "unknown", "unknown", "zero", "positive", "positive", "zero", "unknown"])
    report = check_config(_strict(scene))

    assert _blank_findings_lines(report) == []
    assert report.ok


# ------------------------------------------------------------------- the shipped interface


def _check_report_doc() -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parents[1] / "docs" / "check-report.md").read_text()


def test_the_document_names_every_key_the_report_emits(scene):
    """Asserted against a real report, never a hand-written list.

    A schema document that drifts from the artefact is worse than none: a consumer trusts it and
    is wrong. Generating the comparison from an actual run means the document cannot fall behind
    without this failing.
    """
    doc = _check_report_doc()
    payload = check_config(scene).to_dict()

    for key in payload:
        assert f"`{key}`" in doc, f"top-level key {key!r} is undocumented"
    for level in payload["counts"]:
        assert f"`{level}`" in doc, f"level {level!r} is undocumented"

    finding_keys = {k for f in payload["findings"] for k in f}
    for key in finding_keys:
        assert f"`{key}`" in doc, f"finding key {key!r} is undocumented"


def test_the_document_carries_the_schema_version_in_use():
    from landrelease.check import SCHEMA_VERSION

    assert f"`{SCHEMA_VERSION}`" in _check_report_doc()


def test_the_document_states_the_one_metre_rule():
    """The reader cannot interpret the duplicates finding without it."""
    doc = _check_report_doc()
    assert "one metre" in doc or "1 m" in doc
    assert "centroid" in doc
    assert "distinct locations" in doc


def test_the_document_carries_the_block_size_caveat_verbatim():
    """One wording, one constant: two hand-kept copies would drift."""
    from landrelease.block_size import BLOCK_SIZE_CAVEAT

    # Case-insensitive because the document opens a sentence with it; the wording is pinned,
    # the capital letter is not.
    doc = " ".join(_check_report_doc().split()).lower()
    for fragment in BLOCK_SIZE_CAVEAT.split(" - "):
        assert fragment.strip().rstrip(".").lower() in doc, fragment
    assert "roberts et al. 2017" in doc


def test_the_document_says_what_to_do_with_an_unknown_version():
    doc = _check_report_doc()
    assert "does not recognise the version" in doc
    assert "refuse" in doc


def test_the_document_states_the_exit_code_rule():
    """A consumer gating on this file has to know that only an error flips it."""
    doc = _check_report_doc()
    assert "exit code" in doc.lower()
    assert "warnings never do" in doc


def test_the_readme_links_the_document():
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert "docs/check-report.md" in readme


# ------------------------------------------------------------ feature columns with no information


def test_columns_of_missing_optional_layers_are_named_as_carrying_no_information(scene):
    """Without `health` and `conflicts`, four of the 18 `expanded` columns are empty: three
    distances or values with no observed value, one nearest-hub type that is `unknown` everywhere."""
    scene.path("health").unlink()
    scene.path("conflicts").unlink()
    report = check_config(scene)

    empty = [m for m in _messages(report, WARN, "config") if "carry no information" in m]
    assert empty == [
        (
            "feature set 'expanded': 4 of 18 column(s) will carry no information on this deployment - "
            "dist_health (no observed value), dist_conflicts (no observed value), conflict_deaths (no "
            "observed value) and cat_health ('unknown' on every row) - because optional layers "
            "'health', 'conflicts' were not found; they stay in the set and reach the model. 14 column(s) "
            "carry information."
        )
    ]


def test_no_empty_column_finding_when_every_optional_layer_is_present(scene):
    report = check_config(scene)

    assert not [m for m in _messages(report, WARN, "config") if "carry no information" in m]


def test_a_missing_optional_layer_says_its_columns_carry_no_information_not_that_they_are_dropped(scene):
    """The columns stay in the feature set and reach the model; nothing drops them."""
    scene.path("health").unlink()
    messages = _messages(check_config(scene), WARN, "health")

    assert any("its feature columns will carry no information" in m for m in messages)
    assert not any("will be dropped" in m for m in messages)

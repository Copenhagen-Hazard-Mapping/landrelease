# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Guard tests for the inherited ingest/organisation entry points.

These scripts glob a directory by filename. They were inert only because
the hazard data folder does not exist on this machine — the moment real data lands and that
directory is created, they go live. The tests below assert they refuse synthetic input.

Fixtures are generated, not copied from a machine-specific location. An earlier version
pointed at an absolute path in one developer's home directory, which meant these tests - the
ones covering the provenance guard - ran on exactly one machine and skipped silently
everywhere else, and published that developer's username and directory layout with the
repository.

What is reproduced is precisely what the guard keys on: the geometry type, and *which columns
carry the* ``SYN-`` *marker* in each dataset. That mapping is copied from the real fabricated
corpus and includes the datasets that carry **no** marker at all - the UNMAS ones are caught
by their path alone. Giving those a marker would make the staged-clean tests pass for the
wrong reason, so the table is load-bearing and must stay faithful. It and the pilot's script paths are CHM's names,
so they live in the private file ``LANDRELEASE_INHERITED_NAMES`` names; without it the module skips.

Set ``LANDRELEASE_SYNTHETIC_DIR`` to run against the real fabricated tree instead.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from conftest import INHERITED_NAMES_ENV, INHERITED_PILOT, inherited_names
from shapely.geometry import Point, Polygon

from landrelease.provenance import SyntheticDataError

REPO = Path(__file__).resolve().parents[1]
INHERITED = INHERITED_PILOT / "scripts"

#: Every test in this module reads or imports a script under `inherited/`, which is not
#: published - see PROVENANCE.md. Without this the module raises FileNotFoundError in a fresh
#: clone, so the suite fails on material a clone was never given. Skipping is the honest
#: outcome: the guards these tests cover are real, they simply cannot be exercised here.
#: Point this at the real fabricated corpus to test against it instead of the generated
#: stand-ins. Deliberately an environment variable: no machine's layout belongs in the repo.
SYNTHETIC_DIR_ENV = "LANDRELEASE_SYNTHETIC_DIR"

#: Rows per generated fixture, matching the real corpus so row-count assertions still mean
#: something when the two are swapped.
FIXTURE_ROWS = 500

#: The pilot's script paths and its corpus are CHM's names (publication plan, item 2): they come from the private file
#: `INHERITED_NAMES_ENV` names (`conftest.inherited_names`), `None` where it is not set.
NAMES = inherited_names()

#: The pilot's scripts the consolidation test reads: the two generic ones by path, the other two by their key in the
#: names file.
GENERIC_SCRIPTS = {"ingest": "Ingestion/ingest.py", "validate": "preprocessing/General/validate.py"}

#: ``filename -> (geometry type, columns carrying a SYN- marker)``, taken from the real fabricated corpus, in the
#: names file's `fixture_shapes`. An empty column list is not an oversight: those datasets are caught by their path,
#: and the guard's behaviour on them is a different code path worth keeping. `merge_sources` maps the files the merge
#: script expects to the fabricated file that stands in the same place.
FIXTURE_SHAPES = NAMES["fixture_shapes"] if NAMES else {}
MERGE_SOURCES = NAMES["merge_sources"] if NAMES else {}


def _script(key: str) -> str:
    return GENERIC_SCRIPTS.get(key) or NAMES[key]


#: Every test in this module reads or imports a script under `inherited/`, which is not
#: published - see PROVENANCE.md. Without this the module raises FileNotFoundError in a fresh
#: clone, so the suite fails on material a clone was never given. Skipping is the honest
#: outcome: the guards these tests cover are real, they simply cannot be exercised here. The
#: same holds where the names file is not set.
pytestmark = [
    pytest.mark.skipif(
        not INHERITED.exists(),
        reason="inherited/ is not published in this repository; see PROVENANCE.md",
    ),
    pytest.mark.skipif(
        NAMES is None,
        reason=f"{INHERITED_NAMES_ENV} is not set - the inherited pilot's file names are not available here",
    ),
]


def _write_fixture(path: Path, geometry: str, syn_columns) -> None:
    """One fabricated dataset with the marker in the columns the real one carries it in."""
    rng = np.random.default_rng(abs(hash(path.name)) % (2**32))
    lon = rng.uniform(43.0, 45.0, FIXTURE_ROWS)
    lat = rng.uniform(35.0, 37.0, FIXTURE_ROWS)
    if geometry == "point":
        geoms = [Point(x, y) for x, y in zip(lon, lat)]
    else:
        d = 0.001
        geoms = [Polygon([(x, y), (x + d, y), (x + d, y + d), (x, y + d)]) for x, y in zip(lon, lat)]
    data = {col: [f"SYN-{col[:3].upper()}-{i:04d}" for i in range(FIXTURE_ROWS)] for col in syn_columns}
    # Plain columns so the frame is never marker-only, as the real datasets are not.
    data["Province"] = rng.choice(["Province-1", "Province-2", "Province-3"], FIXTURE_ROWS)
    data["quantity"] = rng.integers(0, 9, FIXTURE_ROWS)
    gpd.GeoDataFrame(data, geometry=geoms, crs="EPSG:4326").to_file(path, driver="GeoJSON")


def _generate_corpus(directory: Path) -> Path:
    for name, (geometry, syn_columns) in FIXTURE_SHAPES.items():
        _write_fixture(directory / name, geometry, syn_columns)
    return directory


def _load(relative: str, name: str):
    """Import a script by path — these live outside any package."""
    path = INHERITED / relative
    if not path.exists():  # pragma: no cover - guards a broken checkout
        pytest.skip(f"inherited script missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def synthetic_dir(tmp_path_factory):
    """The fabricated corpus: generated by default, or the real tree if one is pointed at.

    An override that is set but wrong fails rather than skips - a developer who asked for the
    real corpus and silently got stand-ins would draw the wrong conclusion from a green run.
    """
    override = os.environ.get(SYNTHETIC_DIR_ENV)
    if override:
        path = Path(override).expanduser()
        if not path.is_dir():
            pytest.fail(f"{SYNTHETIC_DIR_ENV}={override!r} is not a directory")
        return path
    # "synthetic" in the directory name is deliberate: it is what the path check keys on, and
    # the real corpus lives under a `synthetic/` folder too.
    return _generate_corpus(tmp_path_factory.mktemp("synthetic_hazards"))


@pytest.fixture
def staged_clean(tmp_path, synthetic_dir):
    """Fabricated data copied under *clean* filenames in a *clean* directory.

    This is the exact scenario the guard exists for: the move to ``synthetic/`` and the
    ``_synthetic`` suffix are both undone, so the path check cannot fire and only the record
    IDs give the data away.
    """
    staged = tmp_path / "cleaned" / "hazards"
    staged.mkdir(parents=True)
    for clean_name, synthetic_name in MERGE_SOURCES.items():
        source = synthetic_dir / synthetic_name
        if not source.exists():  # pragma: no cover
            pytest.skip(f"fixture missing: {source}")
        gpd.read_file(source).to_file(staged / clean_name, driver="GeoJSON")
    return staged


# --------------------------------------------------------------------------- merge


def test_merge_reads_are_guarded(synthetic_dir):
    module = _load(_script("merge_script"), "merge_cp")
    with pytest.raises(SyntheticDataError):
        module.read_guarded(synthetic_dir / MERGE_SOURCES[NAMES["merge_read"]])


def test_merge_refuses_fabricated_data_wearing_clean_filenames(staged_clean):
    """The decisive case: renamed back to `_clean`, in a directory called `cleaned/`."""
    module = _load(_script("merge_script"), "merge_cp")
    target = staged_clean / NAMES["merge_read"]
    assert "synthetic" not in str(target).lower(), "fixture must not leak the word into the path"
    with pytest.raises(SyntheticDataError, match=r"\^SYN-"):
        module.read_guarded(target)


def test_merge_explicit_override_permits_it(staged_clean):
    module = _load(_script("merge_script"), "merge_cp")
    gdf = module.read_guarded(staged_clean / NAMES["merge_read"], allow_synthetic=True)
    assert len(gdf) == FIXTURE_ROWS


def test_merge_main_refuses_a_directory_of_fabricated_data(staged_clean, tmp_path, monkeypatch):
    """End-to-end through main(), the way it would actually be invoked."""
    module = _load(_script("merge_script"), "merge_cp")
    out = tmp_path / "pilot_points.geojson"
    monkeypatch.setattr(
        sys,
        "argv",
        [Path(NAMES["merge_script"]).name, "--input-dir", str(staged_clean), "--out", str(out)],
    )
    with pytest.raises(SyntheticDataError):
        module.main()
    assert not out.exists(), "a refused run must not write output"


def test_merge_has_exactly_one_read_and_it_is_the_guarded_one():
    """`gpd.read_file` may appear once — inside `read_guarded`. Anywhere else is a bypass."""
    source = (INHERITED / _script("merge_script")).read_text()
    assert "--allow-synthetic" in source
    assert source.count("gpd.read_file(") == 1, "a second, unguarded read crept back in"
    guarded_body = source[source.index("def read_guarded(") : source.index("# \u2500\u2500 FSD iedType")]
    assert "gpd.read_file(" in guarded_body, "the only read is not the guarded one"


# --------------------------------------------------------------------------- inventory


def test_inventory_reads_are_guarded(synthetic_dir):
    module = _load(_script("inventory_script"), "mk_inv")
    with pytest.raises(SyntheticDataError):
        module.read_guarded(synthetic_dir / NAMES["inventory_read"])


def test_inventory_load_polygons_refuses_fabricated_data(tmp_path, synthetic_dir):
    module = _load(_script("inventory_script"), "mk_inv")
    staged = tmp_path / "cleaned" / "hazards"
    staged.mkdir(parents=True)
    for fname, *_ in module.POLYGON_DATASETS:
        source = synthetic_dir / fname.replace("_clean.geojson", "_synthetic.geojson")
        if source.exists():
            gpd.read_file(source).to_file(staged / fname, driver="GeoJSON")
    if not any(staged.iterdir()):  # pragma: no cover
        pytest.skip("no polygon fixtures matched")
    with pytest.raises(SyntheticDataError, match=r"\^SYN-"):
        module.load_polygons(staged)


def test_inventory_override_permits_it(tmp_path, synthetic_dir):
    module = _load(_script("inventory_script"), "mk_inv")
    staged = tmp_path / "cleaned" / "hazards"
    staged.mkdir(parents=True)
    fname = module.POLYGON_DATASETS[0][0]
    source = synthetic_dir / fname.replace("_clean.geojson", "_synthetic.geojson")
    if not source.exists():  # pragma: no cover
        pytest.skip(f"fixture missing: {source}")
    gpd.read_file(source).to_file(staged / fname, driver="GeoJSON")
    only = [module.POLYGON_DATASETS[0]]
    module.POLYGON_DATASETS = only
    frame = module.load_polygons(staged, allow_synthetic=True)
    assert len(frame) == FIXTURE_ROWS


def test_inventory_has_no_unguarded_read():
    source = (INHERITED / _script("inventory_script")).read_text()
    assert "gpd.read_file(BASE" not in source
    assert "gpd.read_file(base" not in source
    assert "--allow-synthetic" in source


# --------------------------------------------------------------------------- consolidation


@pytest.mark.parametrize("key", ["ingest", "validate", "merge_script", "inventory_script"])
def test_no_script_carries_its_own_copy_of_the_guard(key):
    """One implementation. A second copy is the one that drifts and has no tests."""
    relative = _script(key)
    source = (INHERITED / relative).read_text()
    assert "from landrelease.provenance import" in source, f"{relative} does not import the guard"
    for duplicated in (
        "SYNTHETIC_ID_PATTERN = re.compile",
        "SYNTHETIC_PATH_PATTERN = re.compile",
        "FORBIDDEN_CONFIG_KEYS = (",
        "class SyntheticDataError",
    ):
        assert duplicated not in source, f"{relative} still defines {duplicated!r} locally"

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the artifact- and path-handling guards.

Each control here exists because the input it screens crosses a trust boundary: a CLI flag, a
comment inside a mapping YAML, an id read out of a training log, a filename supplied by a
partner organisation. None of them are hot paths, so nothing else in the suite would notice
if a refactor dropped one - hence a test per control rather than a smoke test over the group.
"""

from __future__ import annotations

import csv
import fnmatch
import functools
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import INHERITED_PILOT

from landrelease.config import PathsCfg
from landrelease.model_store import ModelIntegrityError, _load_model, _model_path, _write_model
from landrelease.models import REGISTRY
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    """Import a standalone script by path - these live outside any package."""
    if not path.exists():  # pragma: no cover - guards a broken checkout
        pytest.skip(f"script missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------- model artifacts


def test_every_registered_model_name_still_resolves(tmp_path):
    """The validation must not narrow the set of models the CLI can actually predict with."""
    for name in REGISTRY:
        assert _model_path(tmp_path, name).parent == tmp_path.resolve()


@pytest.mark.parametrize(
    "name",
    ["../../../../tmp/evil", "/etc/passwd", "a/b", "..", "", "rf;rm -rf /", "rf.joblib"],
)
def test_model_name_cannot_be_a_path(tmp_path, name):
    """``--model`` reaches ``joblib.load``, which executes the file; it may only name a model."""
    with pytest.raises(ValueError):
        _model_path(tmp_path, name)


def test_model_round_trips_through_its_digest(tmp_path):
    path = _write_model({"model": "payload"}, _model_path(tmp_path, "random_forest"))
    assert path.with_suffix(path.suffix + ".sha256").exists()
    assert _load_model(path) == {"model": "payload"}


def test_a_tampered_artifact_is_refused(tmp_path):
    path = _write_model({"model": "payload"}, _model_path(tmp_path, "random_forest"))
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(ModelIntegrityError, match="does not match its recorded digest"):
        _load_model(path)


def test_an_artifact_with_no_digest_is_refused(tmp_path):
    """A bundle that appears in the models directory from elsewhere is not unpickled."""
    path = _model_path(tmp_path, "fnn")
    path.write_bytes(b"\x80\x04N.")
    with pytest.raises(ModelIntegrityError, match="no .sha256"):
        _load_model(path)


def test_training_writes_a_digest_for_every_model(scene):
    from landrelease.pipeline import Pipeline

    pipe = Pipeline(scene)
    result = pipe.run_training(pipe.run_features(pipe.run_sampling()))
    assert result.model_paths
    for path in result.model_paths.values():
        assert path.with_suffix(path.suffix + ".sha256").exists(), path
    # and the round trip the predict stage relies on still works end to end
    assert pipe.run_predict().exists()


# --------------------------------------------------------------- config path keys


def test_path_key_lookup_is_restricted_to_declared_fields():
    paths = PathsCfg()
    # An input default is a stem: the extension is whatever the deployment actually holds.
    assert paths.get("hazards") == Path("data/raw/hazards")
    # An output default is not - the writer picks its driver from the extension.
    assert paths.get("metrics") == Path("data/outputs/metrics.json")
    for attribute in ["get", "has", "keys", "__class__", "__init__"]:
        assert not paths.has(attribute)
        with pytest.raises(KeyError):
            paths.get(attribute)


# --------------------------------------------------------------- inherited scripts


@pytest.fixture(scope="module")
def ingest_all():
    return _load(INHERITED_PILOT / "scripts/Ingestion/ingest_all.py", "ingest_all")


def test_every_shipped_mapping_still_resolves(ingest_all):
    """Containment must not reject any real mapping - all 68 use relative ``cleaned/`` paths."""
    mappings = sorted((INHERITED_PILOT / "mappings").glob("*.yaml"))
    assert mappings, "no mapping YAMLs found"
    for mapping in mappings:
        _, _, cleaned = ingest_all.parse_yaml_header(mapping)
        ingest_all.resolve_geojson(cleaned)


@pytest.mark.parametrize(
    "cleaned",
    ["../../../../etc/passwd", "/etc/passwd", "cleaned/../../../../etc/hosts", "..\\..\\secret"],
)
def test_cleaned_file_comment_cannot_escape_the_project(ingest_all, cleaned):
    """Whatever this names is read and POSTed to the broker, so it must stay inside the repo."""
    with pytest.raises(ValueError):
        ingest_all.resolve_geojson(cleaned)


@pytest.fixture(scope="module")
def fetch_model_jsons():
    return _load(
        INHERITED_PILOT / "scripts/evaluation/Model-evaluation/fetch_model_jsons.py",
        "fetch_model_jsons",
    )


def test_model_urns_still_map_to_the_expected_filename(fetch_model_jsons):
    assert (
        fetch_model_jsons.model_id_to_filename("urn:ngsi-ld:TrainedModel:rf_h3_run17")
        == "TrainedModel_rf_h3_run17.json"
    )


@pytest.mark.parametrize(
    "model_id",
    [
        "urn:ngsi-ld:TrainedModel:../../../../../../etc/cron.d/x",
        "urn:ngsi-ld:TrainedModel:/etc/cron.d/x",
        "urn:ngsi-ld:TrainedModel:a/b",
        "urn:ngsi-ld:TrainedModel:x\\y",
    ],
)
def test_a_model_id_cannot_steer_the_write_out_of_the_output_dir(fetch_model_jsons, model_id):
    with pytest.raises(ValueError):
        fetch_model_jsons.model_id_to_filename(model_id)


# --------------------------------------------------------------- parser CSV report


@pytest.fixture(scope="module")
def parser_module():
    return _load(REPO / "parser/parse_completion_reports.py", "parse_completion_reports")


@pytest.mark.parametrize("cell", ["=cmd|'/c calc'!A1", "+1+1", "-2+3", "@SUM(A1)"])
def test_formula_cells_are_defused(parser_module, cell):
    """``files`` carries partner-supplied filenames; the report is opened in a spreadsheet."""
    assert parser_module.csv_safe(cell) == "'" + cell


def test_the_parser_uses_the_shared_csv_safe(parser_module):
    """One definition of the formula defusing: the parser's report and describe's tables cannot drift apart."""
    from landrelease import safe_text

    assert parser_module.csv_safe is safe_text.csv_safe
    assert not hasattr(parser_module, "_CSV_FORMULA_LEAD")


@pytest.mark.parametrize("cell", ["1 NTS Survey Report.pdf", "HA-A", "self_intersecting"])
def test_ordinary_cells_are_untouched(parser_module, cell):
    assert parser_module.csv_safe(cell) == cell


def test_numeric_columns_are_not_escaped(parser_module):
    """A legitimately negative residual must stay a number, not become a quoted string."""
    assert "areaResidual" not in parser_module.CSV_TEXT_COLUMNS
    for column in ("vertices", "areaComputed", "areaReported", "itemsFound"):
        assert column not in parser_module.CSV_TEXT_COLUMNS
    assert parser_module.csv_safe(-813.2) == -813.2


def test_the_written_report_survives_a_round_trip(parser_module):
    """Escaping changes what a spreadsheet evaluates, not what a CSV reader reads back."""
    row = {"stem": "x", "files": "=evil.pdf", "flags": "self_intersecting", "vertices": 25}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(
        {k: (parser_module.csv_safe(v) if k in parser_module.CSV_TEXT_COLUMNS else v) for k, v in row.items()}
    )
    back = next(iter(csv.DictReader(io.StringIO(buffer.getvalue()))))
    assert back["files"] == "'=evil.pdf"
    assert back["vertices"] == "25"


# --------------------------------------------------------------- what may be published

#: Lines carrying this marker are the guard's own pattern definitions. Only these are
#: exempt - skipping the whole file, as an earlier version did, hid a real record id that had
#: been written into a test in this very module.
_GUARD_EXEMPT = "publication-guard-pattern"

#: Absolute paths and usernames identify a machine and the people who use it. In a repository
#: that is cloned by other organisations they are a disclosure, not a portability wart: the
#: path that prompted this test named a developer, an employer and a client engagement, and
#: pinned a suite of guard tests to one laptop, where they passed while skipping everywhere else.
_IDENTIFYING = re.compile(  # publication-guard-pattern
    r"/Users/|/home/[a-z]|[A-Za-z]:\\\\Users\\\\"  # publication-guard-pattern
    r"|~/(?:Downloads|Documents|Desktop|Library)"  # publication-guard-pattern
)

#: Directories **this scanner alone** does not read. `specs/` is git-ignored, so nothing in it
#: can be committed, and this guard tests exactly that - its name says `is_committed`. Kept out
#: of `_SCAN_SKIP`, which all three content scanners share: the hazard-evidence scanner below
#: still reads `specs/`, because an MGRS pasted into a working note is worth catching wherever it
#: sits, published or not. The precedent for scoping one scanner and not the others is
#: `_PLACE_SCAN_ROOTS`, which reads only the shipped roots.
_HOME_PATH_SCAN_SKIP = ("specs",)

#: Hazard evidence, in the forms it actually leaks in. Each pattern below caught something
#: real: an MGRS lifted from a completion report and used as a docstring "format example", a
#: survey traverse quoted verbatim in a report, and record ids scattered through analysis
#: notes. Coordinates are bounded to the corpus region so ordinary numbers do not trip it.
_HAZARD_EVIDENCE = {
    "MGRS grid reference": re.compile(
        r"\b\d{1,2}\s?[C-HJ-NP-X]\s?[A-HJ-NP-Z]{2}\s?\d{6,10}\b"
    ),  # publication-guard-pattern
    "coordinate in the corpus region": re.compile(r"\b(?:3[2-7]|4[2-8])\.\d{4,}"),  # publication-guard-pattern
    "hazard record id": re.compile(r"(?<![A-Za-z])H[AZ][-_ ]?(?:CI[-_ ]?)?\d{3,6}\b"),
}

#: Values that look like evidence but are invented, and are load-bearing where they appear:
#: the MGRS parsing example and its expected output, pseudonymised letter-coded record ids,
#: and the fabricated ids the provenance guard is tested against.
_INVENTED = re.compile(
    r"38SLE\s?1234567890|3967890|312345"
    r"|38SLE\s?100[0-4]0100[0-4]0"  # an invented survey traverse
    r"|HA-[A-Z](?:\d{2})?\b"  # pseudonymised, letter-coded record ids
    r"|HA-nnnn|H[AZ][-_ ](?:CI[-_ ]|CL[-_ ])?000\d"  # documented invented-id convention
    r"|SYN-"
)

#: Suffixes the content scanners read. `""` covers suffix-less files - `.gitignore`, `LICENSE`,
#: `NOTICE`, `.gitkeep` - and `.lock` covers `uv.lock`, which records resolved URLs and can
#: carry an absolute `file://` path from a local override. `.gitignore` earns its place by
#: being the file most likely to be edited under pressure, and the one whose failure is silent.
_SCAN_SUFFIXES = {
    "",
    ".py",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".json",
    ".jsonl",
    ".cfg",
    ".txt",
    ".ipynb",
    ".lock",
    ".qml",
}
#: Directories the content scanners do not descend into. Named by *kind*, not by tool: any
#: hidden directory is machine-local by convention and is never published (asserted by
#: `test_no_hidden_directory_is_tracked`), so listing individual editor or agent directories
#: here would only date the file. `workspaces/` holds per-deployment data, also unpublished, and
#: `reports/` is git-ignored working material that no test reads.
_SCAN_SKIP = {"__pycache__", "reports", "workspaces"}
#: Published files that match a deny glob of `.gitignore` and are tracked through a `!` rule: exact paths, no globs,
#: each with its reason. `test_no_data_file_would_reach_a_clone` passes these and only these; the content scanners
#: read them whatever their suffix (`_is_scannable`), so a value pasted into one is still caught.
_PUBLISHED_DESPITE_GLOB = {
    Path("src/landrelease/field/labels.csv"): "the field map's label table: legend titles and class texts, no data",
    Path("src/landrelease/field/banned_terms.csv"): "the field map's plain-language banned terms, no data",
}


def _is_scannable(path: Path) -> bool:
    """True when `path` is a file the content scanners should read.

    The hidden-directory test is applied to the path *relative to the repository*, and to its
    directory components only. Both halves matter: a hidden **file** at the root is scannable,
    and an absolute path is not judged by its ancestors - a checkout beneath any hidden
    directory (a CI cache, a per-user config tree) would otherwise make every file
    unscannable and let all three content guards pass having read nothing.
    """
    try:
        relative = path.relative_to(REPO)
    except ValueError:  # pragma: no cover - defensive; scanners only walk REPO
        relative = path
    parts = relative.parts
    if set(parts) & _SCAN_SKIP or any(part.startswith(".") for part in parts[:-1]):
        return False
    return path.is_file() and (path.suffix in _SCAN_SUFFIXES or relative in _PUBLISHED_DESPITE_GLOB)


def _is_text(path: Path) -> bool:
    """True when `path` looks like text: no NUL byte in its first block.

    Widening the suffix set to include extensionless files brings in local binary state -
    a coverage database, a directory-metadata file - which carry absolute paths and would be
    reported as leaks. Filtering on *content* rather than on name keeps the scanners
    tool-agnostic, and does not narrow which directories they read.
    """
    try:
        return b"\x00" not in path.read_bytes()[:4096]
    except OSError:  # pragma: no cover - unreadable file
        return False


def _scannable_files():
    """Every file the content scanners read, refusing to yield an empty set.

    A guard that scans nothing passes. The three scanners below all assert the *absence* of
    offenders, so an empty walk is indistinguishable from a clean repository; this is where
    that is caught, once, rather than in each of them.
    """
    files = [path for path in REPO.rglob("*") if _is_scannable(path) and _is_text(path)]
    assert files, (
        f"the content scanners resolved no files under {REPO} - they would pass having read "
        "nothing. Check _SCAN_SKIP and _SCAN_SUFFIXES."
    )
    return files


def test_no_absolute_home_path_is_committed():
    """Guards every file that would reach a clone, not just the one that was wrong once."""
    offenders = []
    for path in _scannable_files():
        if any(path.is_relative_to(REPO / skip) for skip in _HOME_PATH_SCAN_SKIP):
            continue
        for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if _GUARD_EXEMPT in line:
                continue
            if _IDENTIFYING.search(line):
                offenders.append(f"{path.relative_to(REPO)}:{number}: {line.strip()[:90]}")
    assert not offenders, (
        "absolute home paths must not be committed - use a relative path, an environment "
        "variable, or a generated fixture:\n  " + "\n  ".join(offenders)
    )


#: The commercial agreement behind this project is working material. It lives in `specs/`,
#: which no clone receives, and naming it in a shipped file says something about a client
#: engagement that nothing shipped needs to say. The interface sense of the same word - the
#: JSON shape the dashboard reads - is written as "interface", because a reader outside the
#: project cannot tell the two senses apart and this guard does not try to either.
_AGREEMENT = re.compile(r"contract", re.IGNORECASE)  # publication-guard-pattern

#: Exempt by name: the Apache-2.0 text is reproduced verbatim and carries the word twice.
_AGREEMENT_EXEMPT_FILES = frozenset({"LICENSE"})


def test_no_contract_reference_is_committed():  # publication-guard-pattern
    """The word is kept out of every file a clone receives, whichever sense was meant.

    `specs/` is skipped for the reason `_HOME_PATH_SCAN_SKIP` exists: it is git-ignored, so
    nothing in it is published, and it is where the agreement is discussed. Lines of this
    module that define or explain the pattern carry `_GUARD_EXEMPT`, as the home-path guard's
    do - exempting the whole file would hide a real reference written into a test here.
    """
    offenders = []
    for path in _scannable_files():
        if any(path.is_relative_to(REPO / skip) for skip in _HOME_PATH_SCAN_SKIP):
            continue
        if path.name in _AGREEMENT_EXEMPT_FILES:
            continue
        for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if _GUARD_EXEMPT in line:
                continue
            if _AGREEMENT.search(line):
                offenders.append(f"{path.relative_to(REPO)}:{number}: {line.strip()[:90]}")
    assert not offenders, (
        "the commercial agreement must not be named in a shipped file - say 'interface' for the "
        "JSON shape the dashboard reads, and keep its wording in `specs/`:\n  " + "\n  ".join(offenders)
    )


#: Place names from the corpus region are not written here: listing them in the guard would
#: publish them. They are read from the file this variable names, one term per line, so the
#: guard runs where that file exists and skips everywhere else. Scoped deliberately: the same
#: names appear as *column names* in `inherited/*/mappings/` for public IOM/HDX datasets on
#: displacement, where they are schema rather than evidence, so those are not scanned.
_GUARD_TERMS_ENV = "LANDRELEASE_GUARD_TERMS"

#: Removed from a term, and allowed between its letters in a line, so a name written with a space, hyphen or
#: underscore inside it (`zorba-ville`) is still caught.
_TERM_SEPARATORS = str.maketrans("", "", " -_")

#: The one generic pattern kept in the source: a hazard-area id. The lookbehind keeps `SHA-256`
#: out while still catching an id joined into a stem by an underscore.
_HAZARD_AREA_ID = re.compile(r"(?<![A-Za-z])HA[\s_-]*\d{3,4}")  # publication-guard-pattern

_PLACE_SCAN_ROOTS = ("docs", "notebooks", "src", "parser", "scripts", "tests", "configs")

#: `workspaces/` is not a root above: it is in `_SCAN_SKIP`, so `_scannable_files` never yields a file under it,
#: and a `workspaces` root matched nothing - the guard missed `workspaces/README.md`. The tracked documentation and
#: the two synthetic workspaces are therefore named here and scanned explicitly; no other workspace folder is ever
#: read, because those hold a deployment's own data.
_PLACE_SCAN_WORKSPACE_PATHS = ("workspaces/README.md", "workspaces/_template", "workspaces/demo")


def _is_scannable_kind(path: Path) -> bool:
    """`_is_scannable` without its `workspaces` skip: the other skipped kinds and hidden directories still apply."""
    parts = path.relative_to(REPO).parts
    if set(parts) & (_SCAN_SKIP - {"workspaces"}) or any(part.startswith(".") for part in parts[:-1]):
        return False
    return path.is_file() and path.suffix in _SCAN_SUFFIXES


def _workspace_scan_files() -> list[Path]:
    """The scannable files under `_PLACE_SCAN_WORKSPACE_PATHS`, and nothing else in `workspaces/`."""
    files = []
    for entry in (REPO / p for p in _PLACE_SCAN_WORKSPACE_PATHS):
        candidates = [entry] if entry.is_file() else sorted(entry.rglob("*"))
        files += [path for path in candidates if _is_scannable_kind(path) and _is_text(path)]
    return files


def _guard_terms() -> list[str]:
    """The terms named by `_GUARD_TERMS_ENV`, skipping the calling test when there are none to read."""
    name = os.environ.get(_GUARD_TERMS_ENV)
    if not name:
        pytest.skip(f"{_GUARD_TERMS_ENV} is not set - the place-name terms are not available here")
    path = Path(name)
    if not path.is_file():
        pytest.skip(f"{_GUARD_TERMS_ENV} names a file that does not exist - the place-name terms are not available")
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def _place_scan_files() -> list[Path]:
    """The scan roots, plus every top-level text file - `CITATION.cff` carries no scanned suffix."""
    files = [path for path in _scannable_files() if any(path.is_relative_to(REPO / r) for r in _PLACE_SCAN_ROOTS)]
    top_level = [path for path in sorted(REPO.iterdir()) if path.is_file() and _is_text(path)]
    return files + top_level + _workspace_scan_files()


@functools.cache
def _term_pattern(term: str) -> re.Pattern[str]:
    """`term`, case-insensitive, with any run of spaces, hyphens or underscores allowed between its letters; every
    position is tried, overlapping ones included."""
    letters = term.translate(_TERM_SEPARATORS)
    return re.compile("(?=(" + "[ _-]*".join(map(re.escape, letters)) + "))", re.IGNORECASE)


def _at_boundaries(line: str, start: int, end: int) -> bool:
    """No letter directly before `line[start:end]` or after it, unless the case changes from lower to upper there.

    Owner, 2026-11-11: underscores, digits and punctuation separate words, a lower-to-upper case change is a
    boundary (`loadZorbaville`), and letters are Unicode letters (`str.isalpha`).
    """
    before = line[start - 1] if start else ""
    after = line[end] if end < len(line) else ""
    opens = not before.isalpha() or (before.islower() and line[start].isupper())
    closes = not after.isalpha() or (line[end - 1].islower() and after.isupper())
    return opens and closes


def _has_term(line: str, term: str) -> bool:
    return any(
        _at_boundaries(line, match.start(1), match.end(1))
        for match in _term_pattern(term).finditer(line)
        if match.group(1)
    )


def _place_name_hits(line: str, terms: list[str]) -> list[str]:
    """What `line` reveals, by kind only: the terms themselves are kept out of the report. A term counts only at
    letter boundaries (`_at_boundaries`), so a short term inside an ordinary word is no hit."""
    hits = []
    if any(_has_term(line, term) for term in terms):
        hits.append("guard term")
    if _HAZARD_AREA_ID.search(line) and not _INVENTED.search(line):
        hits.append("hazard-area id")
    return hits


def test_no_corpus_place_names_are_committed():
    """A place name plus a record count is still a statement about where contamination is."""
    terms = _guard_terms()
    offenders = []
    for path in _place_scan_files():
        for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if _GUARD_EXEMPT in line:
                continue
            for hit in _place_name_hits(line, terms):
                offenders.append(f"{path.relative_to(REPO)}:{number}: {hit}")
    assert not offenders, (
        "corpus place names must not be committed - withhold them or use a placeholder such "
        "as <CORRIDOR> / <SITE-1>:\n  " + "\n  ".join(offenders)
    )


@pytest.fixture
def guard_repo(tmp_path, monkeypatch):
    """A throwaway checkout with an invented guard term, so the guard is tested without real names."""
    terms = tmp_path / "terms.txt"
    terms.write_text("# invented for the test\n\nZorbaville\n", encoding="utf-8")
    monkeypatch.setenv(_GUARD_TERMS_ENV, str(terms))
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "clean.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPO", repo)
    return repo


#: The naming scheme of CHM's delivery (publication plan, item 2): a stem with a capital letter and a `_clean`,
#: `_synthetic` or `_SYNTHETIC` suffix, with or without a file suffix, and any folder under `cleaned/` (a lower-case
#: one of ours equalled a delivery folder, acceptance re-run 2026-11-19). Only the pattern is written here, never a
#: delivered name, so a new export name cannot come back unnoticed. Our own names are lower case and stay out of
#: `cleaned/` (`hazards_merged.gpkg`, `source_01_polygons_synthetic.geojson`, `parsed/`).
_DELIVERY_FILE = re.compile(
    r"(?<![\w.-])[A-Za-z0-9]*[A-Z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*?_(?:clean|synthetic|SYNTHETIC)(?:\.[A-Za-z0-9]+)?(?!\w)"
)
_DELIVERY_FOLDER = re.compile(r"(?<![\w.-])cleaned/[A-Za-z][A-Za-z0-9-]*")


def _delivery_name_hits(files: list[Path]) -> list[str]:
    """`path:line: kind` for each line shaped like a name of the delivery; the name itself is kept out."""
    hits = []
    for path in files:
        for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            for kind, pattern in (("file name", _DELIVERY_FILE), ("folder", _DELIVERY_FOLDER)):
                if pattern.search(line):
                    hits.append(f"{path.relative_to(REPO)}:{number}: {kind}")
    return hits


def test_no_name_of_the_delivery_is_committed():
    """CHM, 2026-11-16, item 2: the internal dataset and file names of its exports are replaced with neutral ones.

    Not read: `*.egg-info/`, which `.gitignore` keeps out and an install rewrites from the README of its day."""
    files = [path for path in _place_scan_files() if not any(part.endswith(".egg-info") for part in path.parts)]
    offenders = _delivery_name_hits(files)
    assert not offenders, "a name in the delivery's scheme; use a neutral one (plan 2a):\n  " + "\n  ".join(offenders)


@pytest.mark.parametrize(
    "line",
    [
        'LAYER = "Zorbafield' + '_clean.geojson"',
        "twin: Zorbafield" + "_synthetic",
        "TWIN = ZORBA" + "_Points_SYNTHETIC.gpkg",
        "path: data/raw/cleaned/" + "Zorbatheme/layer.gpkg",
        "out: cleaned/" + "zorbatheme/layer.gpkg",  # a lower-case folder too (acceptance re-run, 2026-11-19)
    ],
)
def test_the_delivery_name_guard_catches_a_file_a_twin_and_a_theme_folder(guard_repo, line):
    (guard_repo / "src" / "names.py").write_text(line + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=r"src/names\.py:1: (file name|folder)"):
        test_no_name_of_the_delivery_is_committed()


@pytest.mark.parametrize(
    "line",
    [
        "out = data/interim/hazards_merged.gpkg",
        "path = synthetic/hazards/source_13_polygons_synthetic.geojson",
        "read(allow_synthetic=True)",
        'ENV = "LANDRELEASE_SYNTHETIC_DIR"',
        "default: parsed/completion_reports.geojson",
    ],
)
def test_the_delivery_name_guard_passes_our_own_names(guard_repo, line):
    (guard_repo / "src" / "names.py").write_text(line + "\n", encoding="utf-8")
    test_no_name_of_the_delivery_is_committed()


def test_the_parser_writes_its_default_outputs_outside_any_cleaned_folder(parser_module):
    """A `cleaned/<folder>` of ours can equal a folder of the delivery (acceptance re-run, 2026-11-19); the parser's
    defaults sit in `parsed/` instead, under the neutral names of D-16."""
    defaults = (parser_module.DEFAULT_OUT, parser_module.DEFAULT_QUAR, parser_module.DEFAULT_CSV)
    assert [str(path) for path in defaults] == [
        "parsed/completion_reports.geojson",
        "parsed/completion_reports_quarantine.geojson",
        "parsed/completion_reports_validation.csv",
    ]


def test_the_place_name_guard_catches_a_term_inside_a_stem(guard_repo):
    (guard_repo / "src" / "notes.py").write_text('SOURCE = "COMPLETION__FSD_zorba-ville_B4.docx"\n', encoding="utf-8")
    with pytest.raises(AssertionError, match=r"src/notes\.py:1: guard term"):
        test_no_corpus_place_names_are_committed()


@pytest.mark.parametrize(
    ("line", "hit"),
    [
        ("Teams travelled north.", False),  # inside an ordinary word
        ("TRAVELLED", False),
        ("vell_north = 1", True),  # snake_case
        ("survey_Vell_2024.csv", True),  # a file name: underscore, digit and dot separate
        ("load_vell.geojson", True),
        ("loadVellData()", True),  # camelCase: lower to upper is a boundary
        ("Near Vell.", True),
        ("vell-ville", True),
        ("\u00e9vell", False),  # a Unicode letter directly before: no boundary
        ("vell\u00e9", False),
    ],
)
def test_the_place_name_guard_matches_a_term_only_at_letter_boundaries(line, hit):
    """Owner, 2026-11-11: a term matches only when no letter directly precedes or follows it."""
    assert (_place_name_hits(line, ["Vell"]) == ["guard term"]) is hit


def test_a_term_written_with_separators_inside_still_matches_at_its_boundaries():
    assert _place_name_hits("NOTES_zorba-ville_B4", ["Zorbaville"]) == ["guard term"]
    assert _place_name_hits("bigzorba villenorth", ["Zorbaville"]) == []


def test_the_place_name_guard_reads_docs(guard_repo):
    (guard_repo / "docs").mkdir()
    (guard_repo / "docs" / "guide.md").write_text("Survey near ZORBAVILLE.\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=r"docs/guide\.md:1: guard term"):
        test_no_corpus_place_names_are_committed()


def test_the_place_name_guard_reads_the_workspaces_readme(guard_repo):
    (guard_repo / "workspaces").mkdir()
    (guard_repo / "workspaces" / "README.md").write_text("cp -r _template zorbaville_north\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=r"workspaces/README\.md:1: guard term"):
        test_no_corpus_place_names_are_committed()


@pytest.mark.parametrize("workspace", ["_template", "demo"])
def test_the_place_name_guard_reads_the_synthetic_workspaces(guard_repo, workspace):
    configs = guard_repo / "workspaces" / workspace / "configs"
    configs.mkdir(parents=True)
    (configs / "run.yaml").write_text("# copied from Zorbaville\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=rf"workspaces/{workspace}/configs/run\.yaml:1: guard term"):
        test_no_corpus_place_names_are_committed()


def test_the_place_name_guard_never_reads_another_workspace(guard_repo):
    """A deployment's own workspace holds its data: the guard does not open it, whatever it contains."""
    configs = guard_repo / "workspaces" / "zorbaville_real" / "configs"
    configs.mkdir(parents=True)
    (configs / "run.yaml").write_text("# Zorbaville\n", encoding="utf-8")
    test_no_corpus_place_names_are_committed()
    assert not any("zorbaville_real" in str(path) for path in _place_scan_files())


#: Both hazard-id patterns, so each case below is asserted against the two guards that read ids.
_HAZARD_ID_PATTERNS = pytest.mark.parametrize(
    "pattern", [_HAZARD_AREA_ID, _HAZARD_EVIDENCE["hazard record id"]], ids=["area-id", "evidence"]
)


@_HAZARD_ID_PATTERNS
def test_a_hazard_id_joined_into_a_stem_is_caught(pattern):
    # Invented, in the shape of the real stem that prompted the pattern: underscores and a hyphen.
    # Assembled at runtime so this source line does not itself match the guards it tests.
    number = 901
    stem = f"XX_-_HA_{number}"
    assert pattern.search(stem)


@_HAZARD_ID_PATTERNS
@pytest.mark.parametrize("digest", ["SHA-256", "sha256"])
def test_a_digest_name_is_not_a_hazard_id(pattern, digest):
    assert not pattern.search(digest)


def test_a_fabricated_hazard_id_stays_exempt():
    line = 'ids = ["SYN-HA-6237"]'
    assert _HAZARD_AREA_ID.search(line) and _INVENTED.search(line)
    assert _place_name_hits(line, []) == []


def test_the_place_name_guard_skips_without_its_terms(guard_repo, monkeypatch):
    monkeypatch.delenv(_GUARD_TERMS_ENV)
    with pytest.raises(pytest.skip.Exception, match=_GUARD_TERMS_ENV):
        test_no_corpus_place_names_are_committed()


def test_no_hazard_evidence_is_committed():
    """Coordinates and record ids identify contaminated ground and must stay out of the repo.

    The corpus files are excluded by .gitignore; this covers the other route, which is the one
    that actually happened - real values copied into source comments, docstrings and analysis
    notes, where no ignore rule can reach them.
    """
    offenders = []
    for path in _scannable_files():
        for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if _GUARD_EXEMPT in line:
                continue
            for label, pattern in _HAZARD_EVIDENCE.items():
                match = pattern.search(line)
                if match and not _INVENTED.search(line):
                    offenders.append(
                        f"{path.relative_to(REPO)}:{number}: {label}: {match.group(0)!r}  in: {line.strip()[:70]}"
                    )
    assert not offenders, (
        "hazard evidence must not be committed. Replace it with an invented value, withhold "
        "it, or move it to a data file beside the corpus:\n  " + "\n  ".join(offenders)
    )


# --------------------------------------------------------------- what a clone receives


def _ignore_rules():
    """The deny rules, read from `.gitignore` rather than restated here.

    The tests below check that the rules in that file are *effective*, not that a second copy
    of them agrees with the first. A rule that is missing from `.gitignore` is missing from
    this list too - completeness is what the content scanners above cover, from the other side.
    """
    globs, directories = [], []
    for line in (REPO / ".gitignore").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "!")):
            continue
        if line.startswith("*.") and not line.endswith("/"):
            globs.append(line)
        elif line.endswith("/") and "/" not in line[:-1] and not line.startswith("*"):
            directories.append(line[:-1])
    return globs, directories


def _published_paths(probe_dir):
    """Every path a clone would receive, as git itself resolves it.

    Two sources, because they fail differently: the working tree filtered through the ignore
    rules (what a first commit would pick up), and - once the repository exists - the index,
    which keeps carrying a file that was tracked before a rule was written for it.

    `core.excludesFile=/dev/null` is deliberate. A personal global ignore on the author's
    machine would otherwise make this pass here and fail for whoever clones it.
    """
    if shutil.which("git") is None:  # pragma: no cover - git absent in the environment
        pytest.skip("git is not installed")

    def run(*args, git_dir):
        result = subprocess.run(
            ["git", "-c", "core.excludesFile=/dev/null", "--git-dir", str(git_dir), "--work-tree", str(REPO), *args],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return [Path(p) for p in result.stdout.split("\0") if p]

    subprocess.run(["git", "init", "-q", str(probe_dir)], check=True, capture_output=True)
    paths = run("ls-files", "--others", "--exclude-standard", "-z", git_dir=probe_dir / ".git")
    if (REPO / ".git").is_dir():
        paths += run("ls-files", "--cached", "-z", git_dir=REPO / ".git")
    assert paths, "resolved no publishable files at all - the probe is not working"
    return sorted(set(paths))


def test_no_data_file_would_reach_a_clone(tmp_path):
    """The ignore rules are only a promise until something checks that git agrees with them.

    PROVENANCE.md tells a reader that a clone contains no coordinates and no record ids. The
    scanners above enforce that for values pasted into source; this enforces it for the files
    themselves, which is the route the rules were written for and the one nothing tested.
    """
    globs, _ = _ignore_rules()
    offenders = _data_file_offenders(_published_paths(tmp_path / "probe"), globs)
    assert not offenders, (
        "these files would reach a clone despite a rule denying them - the corpus is "
        "restricted material and must stay outside the repository:\n  " + "\n  ".join(offenders)
    )


def _data_file_offenders(paths: list[Path], globs: list[str]) -> list[str]:
    """Each published path matching a deny glob, except the exact paths of `_PUBLISHED_DESPITE_GLOB`."""
    return [
        f"{path}  (matches {glob!r} in .gitignore)"
        for path in paths
        if path not in _PUBLISHED_DESPITE_GLOB
        for glob in globs
        if fnmatch.fnmatch(path.name, glob)
    ]


def test_the_data_file_allowlist_passes_its_exact_paths_and_nothing_else():
    """A twin of an allowed file in another folder, a sibling with the same suffix and a glob all still fail."""
    allowed = sorted(_PUBLISHED_DESPITE_GLOB)
    others = [
        Path("labels.csv"),
        Path("data/labels.csv"),
        Path("src/landrelease/field/hazards.csv"),
        Path("src/landrelease/field/*.csv"),
        Path("src/landrelease/field/labels.csv.bak.csv"),
    ]
    offenders = _data_file_offenders([*allowed, *others], ["*.csv"])
    assert offenders == [f"{path}  (matches '*.csv' in .gitignore)" for path in others]


def test_every_allowlisted_data_file_exists_and_is_scanned():
    """The allowlist cannot go stale, and what it lets into a clone is read by the content scanners."""
    missing = [str(path) for path in _PUBLISHED_DESPITE_GLOB if not (REPO / path).is_file()]
    assert not missing, f"the allowlist names files that do not exist: {missing}"
    scanned = set(_scannable_files())
    assert all(REPO / path in scanned for path in _PUBLISHED_DESPITE_GLOB)
    placed = set(_place_scan_files())
    assert all(REPO / path in placed for path in _PUBLISHED_DESPITE_GLOB)


def test_every_allowlisted_data_file_has_a_reason_and_no_glob():
    for path, reason in _PUBLISHED_DESPITE_GLOB.items():
        assert not any(ch in str(path) for ch in "*?["), path
        assert reason.strip(), path


#: Hidden paths that are genuinely part of the project and may be tracked. Everything else
#: beginning with a dot is machine-local state and belongs to the developer, not the repo.
_ALLOWED_HIDDEN = {
    ".gitignore",
    ".pre-commit-config.yaml",
    ".github",
    ".python-version",  # tracked on purpose: pins the interpreter the suite is tested on
}


def test_no_hidden_directory_is_tracked():
    """No machine-local state may be tracked, whatever tool happens to have produced it.

    Editor and agent directories are excluded through the developer's *global* ignore file,
    not through this repository's `.gitignore`, so a test that reads `.gitignore` cannot see
    the rule and would be red for the wrong reason. This asserts the outcome instead: whatever
    the mechanism, nothing hidden is in the index. Naming individual tools would only have to
    be revised each time someone adopts a different one - and would put their names in a
    published repository.
    """
    if shutil.which("git") is None:  # pragma: no cover - git absent in the environment
        pytest.skip("git is not installed")
    if not (REPO / ".git").is_dir():  # pragma: no cover - running from an export
        pytest.skip("not a git repository")

    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    tracked = [Path(x) for x in result.stdout.split("\0") if x]
    assert tracked, "git ls-files returned nothing - the check would pass vacuously"

    offenders = sorted(
        str(path) for path in tracked if path.parts[0].startswith(".") and path.parts[0] not in _ALLOWED_HIDDEN
    )
    assert not offenders, (
        "hidden paths are tracked. Editor and agent state is machine-local and must not be "
        "published; exclude it through your global ignore file, and `git rm --cached` "
        "whatever is already in the index:\n  " + "\n  ".join(offenders)
    )


def test_no_denied_directory_would_reach_a_clone(tmp_path):
    """Every directory rule in `.gitignore` must actually hold against the working tree.

    Machine-local editor and agent state is covered separately, by
    `test_no_hidden_directory_is_tracked`, because it is excluded through the developer's
    global ignore file rather than through this repository's `.gitignore`.
    """
    _, directories = _ignore_rules()
    denied = set(directories)
    offenders = [
        f"{path}  (inside {sorted(set(path.parts) & denied)[0]}/)"
        for path in _published_paths(tmp_path / "probe")
        if set(path.parts) & denied
    ]
    assert not offenders, "a file under a denied directory would reach a clone:\n  " + "\n  ".join(offenders)


#: Directories that are never published: `inherited/` is CHM material pending written
#: confirmation, `data/raw/` holds the corpus. Only the placeholder keeping `data/raw/` in a clone may be tracked.
_NEVER_PUBLISHED = (Path("inherited"), Path("data/raw"))
_NEVER_PUBLISHED_EXEMPT = {Path("data/raw/.gitkeep")}


def _never_published(tracked: list[Path]) -> list[str]:
    """The tracked paths lying under a never-published directory, the placeholder aside."""
    return sorted(
        str(path)
        for path in tracked
        if path not in _NEVER_PUBLISHED_EXEMPT and any(path.is_relative_to(d) for d in _NEVER_PUBLISHED)
    )


def test_the_never_published_check_catches_what_it_must_and_exempts_the_placeholder():
    tracked = [
        Path("inherited/notes.md"),
        Path("data/raw/hazards.gpkg"),
        Path("data/raw/.gitkeep"),
        Path("data/rawish.txt"),
        Path("docs/inherited.md"),
    ]
    assert _never_published(tracked) == ["data/raw/hazards.gpkg", "inherited/notes.md"]


def test_nothing_under_inherited_or_data_raw_is_tracked():
    """Neither directory may ever reach a clone; `.gitignore` alone keeps no file out that was added before it."""
    if shutil.which("git") is None:  # pragma: no cover - git absent in the environment
        pytest.skip("git is not installed")
    if not (REPO / ".git").is_dir():  # pragma: no cover - running from an export
        pytest.skip("not a git repository")
    result = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    tracked = [Path(x) for x in result.stdout.split("\0") if x]
    assert tracked, "git ls-files returned nothing - the check would pass vacuously"
    offenders = "\n  ".join(_never_published(tracked))
    assert not offenders, f"tracked under a never-published directory; `git rm --cached` them:\n  {offenders}"


def test_the_checkout_holds_no_agent_state_directory():
    """The one `.claude` directory belongs to the project root above the checkout, never inside it.

    A session whose working directory moves into the checkout creates `.claude/` there, so they
    appear wherever someone happened to `cd` - including read-only and data directories. The
    walk has no skip list on purpose: `inherited/`, `workspaces/`, `.venv/` and `.git/` are where
    a stray one is least likely to be noticed. The repository's `.gitignore` does not list it - that
    rule lives in the developer's global ignore file - so this test is the repository's only guard.
    """
    assert (REPO / "pyproject.toml").is_file(), f"{REPO} is not the checkout - the walk would read nothing"
    offenders = sorted(str(path.relative_to(REPO)) for path in REPO.rglob(".claude") if path.is_dir())
    assert not offenders, (
        "agent state directories found inside the checkout. Remove them by hand, and run commands "
        "that need the checkout as a subshell, (cd landrelease && ...), so the session's working "
        "directory stays at the project root:\n  " + "\n  ".join(offenders)
    )


# --------------------------------------------------------------------------- metric vocabulary

#: Files a vocabulary guard should read: the ones a reader or a partner ever sees.
_TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".cff", ".txt", ".json"}


def _shipped_text() -> list[Path]:
    """Every tracked text file, as git would publish it."""
    if shutil.which("git") is None:  # pragma: no cover - git absent in the environment
        pytest.skip("git is not installed")
    if not (REPO / ".git").is_dir():  # pragma: no cover - running from an export
        pytest.skip("not a git repository")
    result = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    paths = [REPO / x for x in result.stdout.split("\0") if x]
    assert paths, "git ls-files returned nothing - the check would pass vacuously"
    return [p for p in paths if p.suffix.lower() in _TEXT_SUFFIXES and p.is_file()]


def test_pod_is_never_written_as_a_property_of_a_cell():
    """PoD is a metric over a set of targets; a cell carries a contamination probability.

    "PoD per cell" is a category error that reads as authoritative, and it is the kind of
    phrase that survives from a draft into a partner's report because nobody notices it. The
    rule outlives everyone's memory of it only if something checks.
    """
    offenders = [
        str(path.relative_to(REPO))
        for path in _shipped_text()
        # This file is excluded from its own check: a guard has to name the phrase it forbids.
        if path != Path(__file__).resolve()
        and "pod per cell" in path.read_text(encoding="utf-8", errors="ignore").lower()
    ]
    assert not offenders, (
        "PoD is a metric, not a property of a cell - a cell carries a contamination "
        "probability. Found 'PoD per cell' in:\n  " + "\n  ".join(offenders)
    )


def test_no_artefact_field_claims_the_land_was_reduced(scene):
    """IMAS 07.11: reduction is the output of a technical survey. This is a desk assessment.

    Checked on the keys the pipeline actually writes rather than on the source, so a field
    added later is covered without anyone remembering to extend a list.
    """
    from landrelease import features as F
    from landrelease import sampling

    pipe = Pipeline(scene)
    pipe.run_training(features=F.build_features(scene, sampling.build_samples(scene)))
    pipe.run_predict()

    def keys(payload, prefix=""):
        if isinstance(payload, dict):
            for key, value in payload.items():
                yield f"{prefix}{key}"
                yield from keys(value, f"{prefix}{key}.")
        elif isinstance(payload, list):
            for item in payload:
                yield from keys(item, prefix)

    for artefact in ("metrics", "areal_metrics", "oof_metrics"):
        found = [k for k in keys(json.loads(scene.path(artefact).read_text())) if "reduc" in k.lower()]
        assert not found, (
            f"{artefact}.json has fields claiming reduction: {found}. A desk assessment prioritises "
            f"ground for survey; reduction is the output of a technical survey (IMAS 07.11)."
        )


#: Model output presented as grounds for cancellation. Cancellation is a land-release decision taken
#: on survey evidence (IMAS 07.11); a score is not such evidence, and low risk is not cleared. Markdown
#: emphasis between the words is allowed for, so `for **cancellation**` is caught too. A record's own
#: `Cancelled` status, or `cancellation` as a label_evidence value, does not match.
_CANCELLATION_CLAIM = re.compile(  # publication-guard-pattern
    r"\b(?:for|support(?:s|ing)?)\s+[*_`]*cancellation",  # publication-guard-pattern
    re.IGNORECASE,
)  # publication-guard-pattern


def _cancellation_claims(text: str) -> list[str]:
    return [
        line.strip() for line in text.splitlines() if _GUARD_EXEMPT not in line and _CANCELLATION_CLAIM.search(line)
    ]


def test_the_cancellation_guard_catches_a_claim_and_passes_a_record_status():
    assert _cancellation_claims("Read it as candidate area for **cancellation**.")
    assert _cancellation_claims("a desk assessment can support cancellation")
    assert _cancellation_claims("unflagged ground supporting cancellation")
    assert not _cancellation_claims('status "Cancelled" -> zero / cancellation')
    assert not _cancellation_claims("a cancelled record whose only non-zero area is Area_Cancelled")


def test_no_shipped_text_presents_model_output_as_grounds_for_cancellation():
    offenders = [
        f"{path.relative_to(REPO)}: {line}"
        for path in _shipped_text()
        if path != Path(__file__).resolve()
        for line in _cancellation_claims(path.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert not offenders, (
        "model output presented as grounds for cancellation - a cancellation decision rests on "
        "survey evidence, not on a score:\n  " + "\n  ".join(offenders)
    )

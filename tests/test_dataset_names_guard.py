# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The dataset-name guard (publication plan, CHM item 2): no internal dataset or file name of CHM's delivery.

The names are never written here. They are the `[datasets]` lines of the owner's private terms file, which
`LANDRELEASE_HISTORY_TERMS` names (the file the history scan reads; its other sections are not read). Without the
variable the guard skips, as the place-name guard does; a file without `[datasets]` lines fails.

The matching is the history scan's for `[datasets]`, so that a name the guard passes cannot stop the rewrite (runbook
step 5): a line in double quotes is an exact phrase, whole words in the case written, any white space between them;
every other line matches case-insensitively, with or without spaces, hyphens or underscores between any two of its
characters, and only at letter boundaries: no letter directly before or after, except that a lower-to-upper case
change is a boundary; digits and punctuation separate. The code is the same in both repositories' copies of this
module. `MATCH_CASES` is kept in step with the scan by the ops suite, which runs the same table through the scan's own
matcher (`ops/landrelease-llm/test_scan_history.py`); a change of the scan's rules fails there until this table and
the code here follow. No import from `ops/`.

Read: every file of the checkout except the folders and files in `EXCLUDED_TOP` (git-ignored: data, CHM material,
local specs, environments, caches), `*.egg-info`, caches inside the tree and binary files; of `workspaces/` only the
tracked and synthetic entries. A hit names the file and line, or says that a path holds a name; never the name.
"""

from __future__ import annotations

import functools
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TERMS_KEY = "LANDRELEASE_HISTORY_TERMS"
#: Top-level entries never read: git-ignored data, CHM material and local working files, environments and caches.
EXCLUDED_TOP = frozenset(
    {".git", ".venv", "data", "inherited", "reports", "specs", "models", "workspaces"}
    | {".pytest_cache", ".ruff_cache", ".mypy_cache", ".DS_Store", ".coverage"}
)
#: The only entries of `workspaces/` that are read: the tracked ones and the synthetic demo.
WORKSPACE_PATHS = ("workspaces/.gitignore", "workspaces/README.md", "workspaces/_template", "workspaces/demo")
SKIPPED_PARTS = frozenset({"__pycache__", ".ipynb_checkpoints"})

SEPARATORS = str.maketrans("", "", " -_")
PHRASE = re.compile(r'"([^"]+)"')

#: (term, text, hit), invented. The ops suite checks each row against the history scan's matcher.
MATCH_CASES = [
    ("Zorbafield_points", "zorbafield_points.gpkg", True),  # case differs; a dot separates
    ("Zorbafield_points", "Zorbafield-Points", True),  # another separator
    ("Zorbafield_points", "zorbafieldpoints", True),  # no separator
    ("Zorbafield_points", "loadZorbafield_points()", True),  # lower to upper is a boundary
    ("Zorbafield_points", "file2Zorbafield_points", True),  # a digit separates
    ("Zorbafield_points", "bigzorbafield_points", False),  # inside a lower-case word
    ("Zorbafield_points", "Zorbafield_pointsx", False),
    ("Zorbafield_points", "ézorbafield_points", False),  # a Unicode letter directly before
    ("Cleaned/Zorbatheme", "data/CLEANED/zorbatheme/x", True),  # a folder in its context, any case
    ("Cleaned/Zorbatheme", "a Zorbatheme alone", False),
    ('"Zorba Mapping Ledger"', "the Zorba Mapping\n  Ledger.", True),  # across a line break
    ('"Zorba Mapping Ledger"', "zorba mapping ledger", False),  # the case written only
    ('"Zorba Mapping Ledger"', "Zorba Mapping Ledgers", False),
]


# --- the terms and the matching (the same in both repositories) -----------------------------------------------------


def datasets_section(text: str) -> list[str]:
    """The `[datasets]` lines of a terms file; `#` lines, blank lines and the other sections are skipped."""
    section, terms = None, []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
        elif section == "datasets":
            terms.append(line)
    return terms


def dataset_terms() -> list[str]:
    """The owner's `[datasets]` lines; the calling test skips without the file and fails on an empty section."""
    name = os.environ.get(TERMS_KEY)
    if not name or not Path(name).is_file():
        pytest.skip(f"{TERMS_KEY} is not set or names no file: the dataset-name guard is not available here")
    terms = datasets_section(Path(name).read_text(encoding="utf-8"))
    assert terms, f"the file {TERMS_KEY} names has no [datasets] lines; the history scan refuses it too"
    return terms


@functools.cache
def _pattern(term: str) -> re.Pattern[str]:
    if PHRASE.fullmatch(term):
        words = term[1:-1].split()
        return re.compile(r"(?<![A-Za-z0-9])" + r"\s+".join(map(re.escape, words)) + r"(?![A-Za-z0-9])")
    letters = term.translate(SEPARATORS)
    return re.compile("(?=(" + "[ _-]*".join(map(re.escape, letters)) + "))", re.IGNORECASE)


def _at_boundaries(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    opens = not before.isalpha() or (before.islower() and text[start].isupper())
    closes = not after.isalpha() or (text[end - 1].islower() and after.isupper())
    return opens and closes


def term_lines(text: str, term: str, squashed: str | None = None) -> set[int]:
    """The line numbers where `term` matches in `text`; `squashed` is the text without separators, casefolded."""
    if PHRASE.fullmatch(term):
        starts = [m.start() for m in _pattern(term).finditer(text)]
    else:
        letters = term.translate(SEPARATORS).casefold()
        if not letters or letters not in (squashed or text.translate(SEPARATORS).casefold()):
            return set()
        spans = (m.span(1) for m in _pattern(term).finditer(text) if m.group(1))
        starts = [start for start, end in spans if _at_boundaries(text, start, end)]
    return {text.count("\n", 0, start) + 1 for start in starts}


def name_hits(files: list[Path], terms: list[str]) -> list[str]:
    """`path:line: dataset name` per line holding a term, and one line per path holding one; never the term."""
    found = []
    for path in files:
        relative = path.relative_to(REPO).as_posix()
        if any(term_lines(relative, term) for term in terms):
            found.append("a file path holds a dataset name (path withheld)")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        squashed = text.translate(SEPARATORS).casefold()
        numbers = set().union(*(term_lines(text, term, squashed) for term in terms))
        found += [f"{relative}:{number}: dataset name" for number in sorted(numbers)]
    return found


# --- the files ------------------------------------------------------------------------------------------------------


def _readable(path: Path) -> bool:
    parts = path.relative_to(REPO).parts
    if set(parts) & SKIPPED_PARTS or any(part.endswith(".egg-info") for part in parts) or not path.is_file():
        return False
    try:
        return b"\x00" not in path.read_bytes()[:8000]
    except OSError:
        return False


def shipped_files() -> list[Path]:
    """The files the guard reads, refusing an empty set: a guard that reads nothing passes."""
    entries = [path for path in sorted(REPO.iterdir()) if path.name not in EXCLUDED_TOP]
    entries += [REPO / name for name in WORKSPACE_PATHS if (REPO / name).exists()]
    files = [path for entry in entries for path in ([entry] if entry.is_file() else sorted(entry.rglob("*")))]
    readable = [path for path in files if _readable(path)]
    assert readable, f"the dataset-name guard resolved no files under {REPO}"
    return readable


# --- the guard ------------------------------------------------------------------------------------------------------


def test_no_dataset_name_of_the_delivery_is_committed() -> None:
    offenders = name_hits(shipped_files(), dataset_terms())
    assert not offenders, "a name of CHM's delivery; use a neutral one (plan 2a):\n  " + "\n  ".join(offenders)


# --- proof tests, invented names in a throwaway checkout ------------------------------------------------------------


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    terms = tmp_path / "terms.txt"
    terms.write_text(
        '# invented\n[server]\nZorbahost_box\n[datasets]\nZorbafield_points\n"Zorba Mapping Ledger"\n', encoding="utf-8"
    )
    monkeypatch.setenv(TERMS_KEY, str(terms))
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "neutral.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPO", repo)
    return repo


def _plant(repo: Path, relative: str, text: str) -> None:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(("term", "text", "hit"), MATCH_CASES)
def test_a_term_matches_as_the_history_scan_matches_it(term: str, text: str, hit: bool) -> None:
    assert bool(term_lines(text, term)) is hit


def test_only_the_datasets_lines_of_the_terms_file_are_read() -> None:
    text = "# x\n[server]\nZorbahost_box\n[datasets]\n\nZorbafield_points\n# Zorbafield_lines\n[paths]\nops/\n"
    assert datasets_section(text) == ["Zorbafield_points"]


@pytest.mark.parametrize("relative", ["src/notes.py", "tests/t.py", "README.md", "workspaces/_template/run.yaml"])
def test_a_planted_name_is_caught_by_file_and_line_only(checkout: Path, relative: str) -> None:
    _plant(checkout, relative, "a = 1\nlayer = 'zorbafield-points.gpkg'\nthe Zorba Mapping\n Ledger\n")
    assert name_hits(shipped_files(), dataset_terms()) == [f"{relative}:2: dataset name", f"{relative}:3: dataset name"]


def test_a_path_that_holds_a_name_is_reported_without_the_path(checkout: Path) -> None:
    _plant(checkout, "docs/Zorbafield_points.md", "neutral\n")
    assert name_hits(shipped_files(), dataset_terms()) == ["a file path holds a dataset name (path withheld)"]


@pytest.mark.parametrize(
    "relative",
    ["specs/notes.md", "data/raw/x.txt", "inherited/a.py", "reports/r.md", "workspaces/real/configs/run.yaml"]
    + ["src/x.egg-info/PKG-INFO", "tests/__pycache__/t.txt"],
)
def test_an_excluded_folder_is_never_read(checkout: Path, relative: str) -> None:
    _plant(checkout, relative, "Zorbafield_points\n")
    assert checkout / relative not in shipped_files()
    test_no_dataset_name_of_the_delivery_is_committed()


def test_the_guard_skips_without_its_variable(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TERMS_KEY)
    with pytest.raises(pytest.skip.Exception, match=TERMS_KEY):
        test_no_dataset_name_of_the_delivery_is_committed()


def test_a_terms_file_without_datasets_lines_fails(checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "empty.txt").write_text("[server]\nZorbahost_box\n[datasets]\n", encoding="utf-8")
    monkeypatch.setenv(TERMS_KEY, str(tmp_path / "empty.txt"))
    with pytest.raises(AssertionError, match=r"no \[datasets\] lines"):
        test_no_dataset_name_of_the_delivery_is_committed()

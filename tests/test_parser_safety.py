# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The parser on hostile input: a bounded ``ID_RE`` (L-10, 6a) and a batch one record cannot abort (L-11, 6b).

The parser lives outside the package (``parser/``), so it is imported by path. Hazard ids are built at runtime from
their parts (ground rule 3), so no source line holds one; control and bidi characters are built with ``chr``.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PARSER = REPO / "parser" / "parse_completion_reports.py"

#: The pattern before 6a, kept to show that the bounded one extracts the same ids.
OLD_ID_PATTERN = r"\b((?:HA|HZ)(?:[\s\-./]*[A-Z]{1,4})*[\s\-./]*\d{3,6})\b"
HA, HZ = "H" + "A", "H" + "Z"
ESC, RLO, BACKSLASH = chr(0x1B), chr(0x202E), chr(0x5C)


@pytest.fixture(scope="module")
def parser():
    sys.path.insert(0, str(PARSER.parent))
    spec = importlib.util.spec_from_file_location("parse_completion_reports", PARSER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["parse_completion_reports"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- 6a. ID_RE (L-10)

#: Time one ``ID_RE.search`` in a child process, so a pattern that backtracks without end is killed, not waited for.
_TIME_SEARCH = """
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("parse_completion_reports", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["parse_completion_reports"] = module
sys.path.insert(0, sys.argv[2])
spec.loader.exec_module(module)
text = sys.stdin.read()
start = time.perf_counter()
module.ID_RE.search(text)
print(time.perf_counter() - start)
"""


def _search_seconds(text: str) -> float:
    try:
        result = subprocess.run(
            [sys.executable, "-c", _TIME_SEARCH, str(PARSER), str(PARSER.parent)],
            input=text,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("ID_RE.search did not finish within 20 s")
    return float(result.stdout)


@pytest.mark.parametrize(
    "text",
    [
        "Hazardous area cleared by the team on site",
        ((HA.lower() + " ") * 7000)[:20000],
        ((HA.lower() + "-") * 7000)[:20000],
    ],
    ids=["sentence", "ha-space-20000", "ha-dash-20000"],
)
def test_id_re_finishes_in_under_a_second_on_the_worst_shapes(text):
    assert _search_seconds(text) < 1.0


def _invented_ids() -> list[tuple[str, str | None]]:
    """``(text, expected id)`` in several separator styles; ``None`` where no id is expected."""
    return [
        (f"Record {HA}-0001 cleared", f"{HA}-0001"),
        (f"{HZ} 0002", f"{HZ} 0002"),
        (f"ref {HA}/CI/0003.", f"{HA}/CI/0003"),
        (f"{HZ}.TT.0004", f"{HZ}.TT.0004"),
        (f"ref: {HA} - XA - 0005;", f"{HA} - XA - 0005"),
        (f"{HA.lower()}-cl-0006", f"{HA.lower()}-cl-0006"),
        (f"{HA}-ABCD-EF-0007", f"{HA}-ABCD-EF-0007"),
        (f"{HA}_0008", None),
        (f"{HA}-01", None),
    ]


@pytest.mark.parametrize(("text", "expected"), _invented_ids())
def test_invented_ids_extract_the_same_values_as_before(parser, text, expected):
    new, old = parser.ID_RE.search(text), re.compile(OLD_ID_PATTERN, re.IGNORECASE).search(text)
    assert (new and new.group(1)) == (old and old.group(1)) == expected


def test_the_bounded_pattern_matches_the_old_one_on_random_short_strings(parser):
    """Seeded differential: within the bounds (<= 24 letters, <= 6 separators in a row) the two agree."""
    old = re.compile(OLD_ID_PATTERN, re.IGNORECASE)
    alphabet = HA + HZ + "CITxy -./_0123456789"
    rng = random.Random(20261104)
    for _ in range(20000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 20)))
        new_match, old_match = parser.ID_RE.search(text), old.search(text)
        assert (new_match and new_match.span(1)) == (old_match and old_match.span(1)), text


# --------------------------------------------------------------------------- 6b. one record cannot abort the batch


def _square(rec) -> None:
    """A 100 m square in zone 38S, inside the parser's bounding box: a record that passes every gate."""
    rec.zone, rec.band, rec.geomSource = 38, "S", "xlsx"
    corners = [(400_000.0, 3_700_000.0), (400_100.0, 3_700_000.0), (400_100.0, 3_700_100.0), (400_000.0, 3_700_100.0)]
    rec.points.update({f"TP{i}": point for i, point in enumerate(corners, start=1)})


def _reader(path: Path, rec) -> None:
    """Stands in for the docx reader: what each invented file would have yielded."""
    _square(rec)
    if path.stem == "overlong":
        rec.points["TP-" + "9" * 5000] = (400_050.0, 3_700_050.0)  # int() refuses more than 4300 digits
    if path.stem == "hostile":
        rec.hazardId = HA + "-000" + "9" + RLO + "x"
        rec.flags.append("note:" + ESC + "[2J")


def _run_batch(parser, tmp_path, monkeypatch, stems) -> tuple[int, Path]:
    source = tmp_path / "in"
    source.mkdir()
    for stem in stems:
        (source / f"{stem}.docx").write_bytes(b"")
    out = tmp_path / "out"
    monkeypatch.setitem(parser.READERS, ".docx", _reader)
    argv = ["parse_completion_reports.py", "--input-dir", str(source), "--out", str(out / "passed.geojson")]
    argv += ["--quarantine", str(out / "quarantine.geojson"), "--report", str(out / "report.csv")]
    monkeypatch.setattr(sys, "argv", argv)
    return parser.main(), out


def test_an_overlong_vertex_label_quarantines_its_record_and_the_batch_is_written(parser, tmp_path, monkeypatch):
    code, out = _run_batch(parser, tmp_path, monkeypatch, ["good", "overlong"])
    assert code == 0
    passed = json.loads((out / "passed.geojson").read_text(encoding="utf-8"))["features"]
    quarantined = json.loads((out / "quarantine.geojson").read_text(encoding="utf-8"))["features"]
    assert [f["properties"]["sourceStem"] for f in passed] == ["good"]
    assert [f["properties"]["sourceStem"] for f in quarantined] == ["overlong"]
    flags = quarantined[0]["properties"]["validationFlags"]
    assert quarantined[0]["properties"]["validationStatus"] == "fail"
    assert any(flag.startswith("build_error:ValueError:") for flag in flags), flags
    with (out / "report.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["stem"]: row["status"] for row in csv.DictReader(handle)}
    assert rows == {"good": "pass", "overlong": "fail"}


def test_a_record_line_is_printed_with_control_characters_escaped(parser, tmp_path, monkeypatch, capsys):
    code, _out = _run_batch(parser, tmp_path, monkeypatch, ["hostile"])
    assert code == 0
    printed = capsys.readouterr().out
    assert ESC not in printed and RLO not in printed
    assert BACKSLASH + "u202ex" in printed and "note:" + BACKSLASH + "x1b[2J" in printed


# --------------------------------------------------------------------------- 0.5: chm_geo.parse_mgrs digit runs (R4)


@pytest.mark.parametrize("n_digits", [620, 9000], ids=["float-overflow", "int-conversion-limit"])
def test_an_overlong_mgrs_digit_run_is_an_mgrs_error_not_a_reader_abort(parser, n_digits):
    """The readers catch `MgrsError` only; anything else ends the whole file in the per-file `reader_error`."""
    with pytest.raises(parser.MgrsError) as caught:
        parser.parse_mgrs("38SLE" + "1" * n_digits)
    assert len(str(caught.value)) < 200


def test_ordinary_mgrs_strings_decode_as_before(parser):
    assert parser.parse_mgrs("38SLE1234567890") == (38, "S", 312345, 3967890)
    assert parser.parse_mgrs("38S LE 1234 6789") == (38, "S", 312340, 3967890)


# --------------------------------------------------------------------------- 6c. label regexes (L-11 F2, F2b)

#: The patterns before 6c, kept to show that the new ones decide the same within the length cap.
OLD_POINT_LIKE_PATTERN = r"^(?:BM|SM|SP|EP|TP|T|END\s*P(?:OINT)?)\s*\d{0,3}\s*[A-Z]?\s*\d{0,3}$"
OLD_STRIP_PATTERN = r"[\s\xa0\-_.:]+$"
NBSP, IDEOGRAPHIC_SPACE, NEL = chr(0xA0), chr(0x3000), chr(0x85)

#: Time one call of a parser attribute in a child process, as for ``ID_RE`` (L-10).
_TIME_CALL = """
import importlib.util, operator, sys, time
spec = importlib.util.spec_from_file_location("parse_completion_reports", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["parse_completion_reports"] = module
sys.path.insert(0, sys.argv[2])
spec.loader.exec_module(module)
call = operator.attrgetter(sys.argv[3])(module)
text = sys.stdin.read()
start = time.perf_counter()
call(text)
print(time.perf_counter() - start)
"""


def _call_seconds(name: str, text: str) -> float:
    try:
        result = subprocess.run(
            [sys.executable, "-c", _TIME_CALL, str(PARSER), str(PARSER.parent), name],
            input=text,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{name} did not finish within 20 s")
    return float(result.stdout)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("classify_label", "TP" + " " * 20000 + "!"),
        ("classify_label", "end" + " " * 20000 + "p" + " " * 20000 + "!"),
        ("classify_label", "x" + "-" * 200000 + "x"),
        ("normalize_point_label", "x" + " -" * 100000 + "x"),
        ("POINT_LIKE_RE.match", "TP" + " " * 20000 + "!"),
        ("POINT_LIKE_RE.match", "TP" + " 1" * 10000 + "!"),
    ],
    ids=["classify-tp-spaces", "classify-end-spaces", "classify-dashes", "normalize-runs", "regex-spaces", "regex-mix"],
)
def test_the_label_functions_finish_in_under_a_second_on_the_worst_shapes(name, text):
    """F2b: three adjacent ``\\s*`` runs were cubic (2,000 spaces 18 s); F2: the anchored strip was quadratic."""
    assert _call_seconds(name, text) < 1.0


def _old_normalize(raw):
    """``normalize_point_label`` before 6c, its regex strip included."""
    if not raw:
        return None
    s = re.sub(OLD_STRIP_PATTERN, "", str(raw).strip()).upper()
    if s == "SM":
        return "SP"
    m = re.match(r"^T\s*(\d+)$", s) or re.match(r"^TP\s*(\d+)$", s)
    return f"TP{int(m.group(1))}" if m else s


def _old_classify(raw):
    norm = _old_normalize(raw)
    if norm in ("BM", "SP") or (norm and re.fullmatch(r"TP\d+", norm)):
        return "point", norm
    if raw and re.match(OLD_POINT_LIKE_PATTERN, str(raw).strip(), re.IGNORECASE):
        return "unclassified", str(raw).strip()
    return "finding", norm


def _labels(seed: int, count: int, longest: int) -> list[str]:
    """Seeded labels built from point prefixes, digits, letters, every kind of trailing junk and Unicode spaces."""
    rng = random.Random(seed)
    parts = ["TP", "T", "SP", "SM", "BM", "EP", "END", "P", "OINT", "A", "x", "1", "23", "456", " ", "  ", "\t"]
    parts += ["-", "_", ".", ":", NBSP, IDEOGRAPHIC_SPACE, NEL, "!", "/", "(", "7a", "tp", "End Point "]
    labels = []
    while len(labels) < count:
        label = "".join(rng.choice(parts) for _ in range(rng.randint(1, 12)))
        if len(label.strip()) <= longest:
            labels.append(label)
    return labels


def test_the_new_point_like_pattern_matches_the_old_one(parser):
    """Seeded differential over labels of every length the cap lets through; same match or no match."""
    old = re.compile(OLD_POINT_LIKE_PATTERN, re.IGNORECASE)
    for label in _labels(20261113, 40000, 64) + ["TP" + " " * 61 + "1", "END" + " " * 30 + "POINT" + " " * 26]:
        assert bool(parser.POINT_LIKE_RE.match(label)) == bool(old.match(label)), repr(label)


def test_the_trailing_strip_set_is_exactly_the_old_character_class(parser):
    """Over every code point: ``str.rstrip``'s set is what ``[\\s\\xa0\\-_.:]`` matched, Unicode spaces included."""
    old = re.compile(r"[\s\xa0\-_.:]")
    expected = {c for c in map(chr, range(sys.maxunicode + 1)) if old.fullmatch(c)}
    assert set(parser.LABEL_TRAILING) == expected


def test_normalize_and_classify_give_the_old_results_within_the_cap(parser):
    for label in _labels(20261114, 40000, 64):
        assert parser.normalize_point_label(label) == _old_normalize(label), repr(label)
        assert parser.classify_label(label) == _old_classify(label), repr(label)


def test_a_label_of_64_characters_is_routed_as_before_and_one_of_65_is_a_finding(parser):
    """The cap (64, as the 2 November report proposed): a longer label is never a vertex, nor point-like."""
    at_cap, over_cap = "TP" + " " * 61 + "1", "TP" + " " * 62 + "1"
    assert parser.classify_label(at_cap) == ("point", "TP1")
    assert parser.classify_label(over_cap) == ("finding", over_cap)
    assert parser.classify_label("SP" + " " * 63) == ("point", "SP")  # stripped first, then measured


def test_a_long_finding_label_keeps_its_text(parser):
    """A long munition description stays a finding with the text it had: stripped, trailing junk off, upper case."""
    raw = "  Mortar round 82 mm, found in rubble beside the north wall of the yard --  "
    assert len(raw.strip()) > 64
    assert parser.classify_label(raw) == ("finding", _old_normalize(raw))
    assert parser.normalize_point_label(raw) == _old_normalize(raw)


def _pdf_table(parser, monkeypatch, labels: list[str]):
    """The pdf coordinate table with Arabic handling switched off; the from-column header built with ``chr``."""
    monkeypatch.setattr(parser, "fix_bidi", lambda text: text)
    monkeypatch.setattr(parser, "normalize_arabic", lambda text: text)
    from_header = "".join(map(chr, [0x645, 0x646, 0x20, 0x627, 0x644, 0x646, 0x642, 0x637, 0x629]))
    rec = parser.Record(stem="t")
    rows = [["1", label, "38SLE1234567890"] for label in labels]
    parser._read_pdf_coordinate_table([["n", from_header, "MGRS"], *rows], rec)
    return rec


def test_a_pdf_label_over_the_cap_is_neither_a_vertex_nor_point_like(parser, monkeypatch):
    rec = _pdf_table(parser, monkeypatch, ["TP1", "SP" + " " * 70 + "2", "TPA1"])
    assert list(rec.points) == ["TP1"]
    assert rec.flags == ["unclassified_label:TPA1"]


def test_the_cap_is_measured_after_the_trailing_strip(parser):
    """A vertex with a long tail of trailing junk is still the vertex it was; a point-like one over the cap is a
    finding."""
    assert parser.classify_label("TP1" + "-" * 70) == _old_classify("TP1" + "-" * 70) == ("point", "TP1")
    assert parser.classify_label("TPA1" + "." * 70) == _old_classify("TPA1" + "." * 70)

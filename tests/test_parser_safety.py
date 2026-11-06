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
        (f"ref: {HA} - IQ - 0005;", f"{HA} - IQ - 0005"),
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

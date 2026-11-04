# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What ``check`` prints when a file name from the data folder is hostile (L-16).

A file beside a missing layer is reported as a near miss, with its name in the message and, for a format the
pipeline cannot read, an ogr2ogr command in the fix. The name comes from the folder, so it can hold characters a
shell interprets or characters that forge a terminal line. Control characters are built at runtime with ``chr``.
Kept apart from ``test_check.py``, which is near the test-module length limit.
"""

from __future__ import annotations

from landrelease.check import ERROR, CheckReport, _missing_layer_findings

NEWLINE, ESC = chr(0x0A), chr(0x1B)


def _report(path) -> CheckReport:
    report = CheckReport()
    _missing_layer_findings(report, "roads", path, level=ERROR, roles="", raster=False)
    return report


def _near_miss(tmp_path, name: str):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / name).write_text("x")
    report = _report(raw / "roads.gpkg")
    near = [f for f in report.findings if "not a format this pipeline reads" in f.message]
    assert len(near) == 1, [str(f) for f in report.findings]
    return report, near[0]


def test_a_name_a_shell_would_interpret_gets_advice_and_no_command(tmp_path):
    """Pasting `ogr2ogr ... roads.x;echo pwned` would run `echo pwned` (D5: no command, only the advice)."""
    report, near = _near_miss(tmp_path, "roads.x;echo pwned")
    assert "ogr2ogr -f" not in near.fix and "ogr2ogr -f" not in report.render()
    assert "ogr2ogr" in near.fix and "characters a shell would interpret" in near.fix


def test_a_plain_name_still_gets_the_command(tmp_path):
    near = _near_miss(tmp_path, "roads.dxf")[1]
    assert near.fix.startswith("convert it: ogr2ogr -f GPKG ")
    assert near.fix.endswith("roads.dxf")


def test_a_newline_or_an_escape_in_a_name_never_reaches_the_terminal_raw(tmp_path):
    for i, char in enumerate((NEWLINE, ESC)):
        report, near = _near_miss(tmp_path / str(i), f"roads.x{char}[31mforged")
        rendered = report.render()
        assert NEWLINE + "forged" not in rendered and ESC not in rendered
        assert repr(char)[1:-1] + "[31mforged" in rendered
        assert char in near.message  # the finding keeps the name; only its rendering is escaped


def test_to_dict_keeps_the_raw_name_for_json(tmp_path):
    """`json.dumps` escapes on its own; the report's dict form is unchanged."""
    report, _near = _near_miss(tmp_path, "roads.x" + ESC + "y")
    assert any(ESC in finding["message"] for finding in report.to_dict()["findings"])

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease.safe_text``: text from the data made safe for spreadsheets, Markdown tables and terminals.

Control, bidi and backslash characters are built with ``chr`` rather than written as escape sequences, so no
editor or tool can turn them into raw characters in this file.
"""

from __future__ import annotations

import pytest

from landrelease.safe_text import csv_safe, md_cell, terminal_safe

BACKSLASH = chr(0x5C)
TAB, LF, CR, ESC, RLO = chr(0x09), chr(0x0A), chr(0x0D), chr(0x1B), chr(0x202E)
#: An Arabic word, built from its code points: printable, non-ASCII, and must survive unchanged.
ARABIC = "".join(chr(c) for c in (0x0645, 0x0646, 0x0637, 0x0642, 0x0629))


# --------------------------------------------------------------------------- csv_safe


@pytest.mark.parametrize("lead", ["=", "+", "-", "@", TAB, CR])
def test_every_formula_lead_is_defused_with_an_apostrophe(lead):
    assert csv_safe(lead + "SUM(A1)") == "'" + lead + "SUM(A1)"


def test_a_hyperlink_formula_is_written_as_text():
    assert csv_safe('=HYPERLINK("http://x","y")') == '\'=HYPERLINK("http://x","y")'


@pytest.mark.parametrize("value", [-0.25, 3, 0.0, None])
def test_numbers_and_none_are_untouched(value):
    assert csv_safe(value) == value


def test_plain_text_and_arabic_are_untouched():
    assert csv_safe("roads") == "roads"
    assert csv_safe(ARABIC) == ARABIC


# --------------------------------------------------------------------------- md_cell


def test_a_pipe_is_escaped_so_the_table_keeps_its_columns():
    assert md_cell("a|b") == "a" + BACKSLASH + "|b"


def test_line_breaks_become_spaces():
    assert md_cell("one" + LF + "two" + CR + "three") == "one two three"
    assert md_cell("x" + CR + LF + "y") == "x  y"


def test_non_text_values_are_written_as_str():
    assert md_cell(0.5) == "0.5"
    assert md_cell(None) == "None"


# --------------------------------------------------------------------------- terminal_safe


def test_newline_esc_and_rlo_are_written_as_their_escapes():
    assert terminal_safe("a" + LF + "b") == "a" + BACKSLASH + "nb"
    assert terminal_safe(ESC + "[31mred") == BACKSLASH + "x1b[31mred"
    assert terminal_safe("txt" + RLO + "exe") == "txt" + BACKSLASH + "u202eexe"
    assert terminal_safe("a" + TAB + "b") == "a" + BACKSLASH + "tb"


def test_printable_text_including_arabic_stays_as_it_is():
    assert terminal_safe("roads.x;echo pwned") == "roads.x;echo pwned"
    assert terminal_safe(ARABIC + " 12 m") == ARABIC + " 12 m"


def test_the_result_holds_no_unprintable_character():
    hostile = "".join(chr(c) for c in range(0x20)) + chr(0x7F) + RLO + chr(0x200B)
    assert terminal_safe(hostile).isprintable()


# --------------------------------------------------------------------------- logging (D16)


@pytest.fixture
def configured(monkeypatch):
    """``(logger, stream)``: the root logger as an entry point configures it, its handler writing to ``stream``.

    pytest's own handlers are set aside so that `configure_logging` installs its handler; the handler list, the
    level, ``sys.excepthook`` and the warning capture are restored at teardown. The handler's stream is swapped for a
    buffer, because the stderr it bound at creation is pytest's capture file; its formatter is the one
    `configure_logging` set.
    """
    import io
    import logging
    import sys

    from landrelease.safe_text import TerminalSafeFormatter, configure_logging

    monkeypatch.setattr(logging.root, "handlers", [])
    monkeypatch.setattr(logging.root, "level", logging.root.level)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    configure_logging(logging.INFO, "%(levelname)s %(message)s")
    (handler,) = logging.root.handlers
    assert isinstance(handler.formatter, TerminalSafeFormatter)
    stream = io.StringIO()
    handler.setStream(stream)
    yield logging.getLogger("landrelease.test_d16"), stream
    logging.captureWarnings(False)


def test_a_logged_argument_with_esc_and_rlo_is_written_escaped(configured):
    log, stream = configured
    log.warning("layer %s not found", "roads" + ESC + "[2J" + RLO + "x")
    err = stream.getvalue()
    assert ESC not in err and RLO not in err
    assert "WARNING layer roads" + BACKSLASH + "x1b[2J" + BACKSLASH + "u202ex not found" in err


def test_an_intentional_newline_and_a_tab_stay(configured):
    log, stream = configured
    log.info("first line" + LF + TAB + "second line")
    assert stream.getvalue() == "INFO first line" + LF + TAB + "second line" + LF


def test_a_traceback_still_prints_with_its_lines_and_escaped_text(configured):
    log, stream = configured
    try:
        raise ValueError("bad value " + ESC + "[2J")
    except ValueError:
        log.exception("step failed")
    err = stream.getvalue()
    lines = err.split(LF)
    assert lines[0] == "ERROR step failed"
    assert lines[1] == "Traceback (most recent call last):"
    assert "ValueError: bad value " + BACKSLASH + "x1b[2J" in lines and ESC not in err


def test_every_entry_point_configures_logging_through_the_shared_helper():
    """Asserted on the source: a second `basicConfig` would log raw text again (D16)."""
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    entry_points = [repo / "src" / "landrelease" / "cli.py", *sorted((repo / "scripts").glob("*.py"))]
    entry_points += sorted((repo / "parser").glob("*.py"))
    for path in entry_points:
        text = path.read_text(encoding="utf-8")
        assert "logging.basicConfig(" not in text, f"{path.name} configures logging without the escaping formatter"
        if "import logging" in text and "__main__" in text:
            assert "configure_logging(" in text, f"{path.name} logs but does not configure the escaping formatter"


# --------------------------------------------------------------------------- warnings and uncaught exceptions (D16)

#: An entry point's start, then a warning and an uncaught error naming a hostile path: run in its own interpreter,
#: so stderr, `sys.excepthook` and the exit status are the real ones. The characters are built with `chr` there too.
_ENTRY_POINT = """
import logging, warnings
from landrelease.io import InputPathError
from landrelease.safe_text import configure_logging

configure_logging(logging.INFO, "%(levelname)s %(message)s")
hostile = "roads" + chr(0x1B) + "[2J" + chr(0x202E) + "x.gpkg"
warnings.warn("could not read " + hostile)
raise InputPathError(hostile + ": GDAL virtual file systems and URLs are not accepted as inputs")
"""


def _run(code: str):
    import subprocess
    import sys

    return subprocess.run([sys.executable, "-c", code], capture_output=True, check=False)


def test_a_warning_and_an_uncaught_exception_reach_stderr_escaped_and_exit_1():
    result = _run(_ENTRY_POINT)
    err = result.stderr.decode("utf-8")
    assert result.returncode == 1
    assert ESC not in err and RLO not in err
    escaped = "roads" + BACKSLASH + "x1b[2J" + BACKSLASH + "u202ex.gpkg"
    assert "WARNING " in err and "UserWarning: could not read " + escaped in err
    assert "Traceback (most recent call last):" in err
    assert "landrelease.io.InputPathError: " + escaped + ": GDAL virtual" in err
    assert err.count(LF) >= 4  # the warning and the traceback keep their lines


def test_without_configure_logging_the_same_text_reaches_stderr_raw():
    """The control: what an entry point printed before D16."""
    result = _run(_ENTRY_POINT.replace('configure_logging(logging.INFO, "%(levelname)s %(message)s")', "pass"))
    err = result.stderr.decode("utf-8")
    assert result.returncode == 1 and ESC in err and RLO in err


def test_a_root_logger_that_has_a_handler_is_left_alone(monkeypatch):
    """Under pytest - or any host that configured logging - nothing global changes: no handler, no hook."""
    import logging
    import sys
    import warnings

    from landrelease.safe_text import configure_logging

    before = (list(logging.root.handlers), sys.excepthook, warnings.showwarning)
    assert before[0], "pytest installs its own handlers on the root logger"
    configure_logging(logging.INFO, "%(message)s")
    assert (list(logging.root.handlers), sys.excepthook, warnings.showwarning) == before


# --------------------------------------------------------------------------- a repeated warning, once per run

#: A tool that fits many models: the same library warning at every fit, between filter changes that reset the
#: registry Python's own "once" relies on. Owner, 2026-12-04: printed once per run.
_REPEATED = """
import logging, warnings
from landrelease.safe_text import configure_logging, warnings_once

configure_logging(logging.INFO, "%(levelname)s %(message)s")
warnings_once()
warnings_once()
for _ in range(3):
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("Skipping features without any observed values: ['dist_control_areas']")
warnings.warn("another warning")
"""


def test_a_repeated_warning_is_printed_once_per_run():
    err = _run(_REPEATED).stderr.decode("utf-8")
    assert err.count("Skipping features without any observed values") == 1
    assert err.count("another warning") == 1


def test_without_warnings_once_the_repeated_warning_is_printed_every_time():
    err = _run(_REPEATED.replace("warnings_once()\n", "")).stderr.decode("utf-8")
    assert err.count("Skipping features without any observed values") == 3


def test_every_diagnostics_tool_prints_a_repeated_warning_once():
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("protocols.py", "transfer_gap.py", "fold_errors.py", "category_breakdown.py"):
        assert "warnings_once()" in (scripts / name).read_text(encoding="utf-8"), name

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

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Text from the data, made safe for the three places it is shown: spreadsheets, Markdown tables, terminals.

Layer attributes, file names and model names come from files a run reads, so they can hold a spreadsheet
formula, a ``|`` that breaks a Markdown table, or control and bidi characters that forge a terminal line.
Each helper neutralises exactly one of these for one medium.

What this module deliberately does not do: it does not validate or reject text, it does not touch numbers
(a negative value must stay a number in a CSV), and it does not escape JSON - ``json.dumps`` already does.
"""

from __future__ import annotations

#: Leading characters that make Excel / LibreOffice treat a cell as a formula.
_CSV_FORMULA_LEAD = ("=", "+", "-", "@", "\t", "\r")


def csv_safe(value: object) -> object:
    """Neutralise a spreadsheet formula in a free-text cell.

    Free text lifted from source files or the filesystem can carry a formula: a value named
    ``=cmd|'...'!A1`` would execute when an analyst opens the CSV. Prefixing with an apostrophe is the
    standard defusing: the cell still reads as the original string, it is simply no longer a formula.
    Only ``str`` values are touched; numbers, ``None`` and everything else are returned as they are.
    """
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_LEAD):
        return "'" + value
    return value


def md_cell(value: object) -> str:
    """``str(value)`` as one Markdown table cell: ``|`` escaped as ``\\|``, each ``\\r`` and ``\\n`` a space."""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def terminal_safe(text: str) -> str:
    """``text`` with every unprintable character written as its escape, as ``repr`` writes it.

    A newline becomes ``\\n``, ESC ``\\x1b``, a right-to-left override ``\\u202e``: a value read from the
    data cannot start a new report line, send a terminal control sequence or reorder what is displayed.
    Printable characters - Arabic and every other script included - stay as they are. "Unprintable" is
    ``str.isprintable()`` being false.
    """
    return "".join(char if char.isprintable() else repr(char)[1:-1] for char in text)

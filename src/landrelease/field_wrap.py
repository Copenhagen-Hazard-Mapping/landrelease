# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""How the field map's legend wraps its texts into rows.

* :func:`line_rows` - a fixed line's rows, filled to a measured width in the line's own weight (:func:`line_width`);
* :func:`sentence_rows` - a class sentence's rows, at :data:`WRAP` - 8 characters;
* :func:`no_lone_last_word` - the rule both end with: a last row never holds a single word while the row above can
  spare one.

The legend itself is drawn by :mod:`landrelease.field_render`. matplotlib is the ``analysis`` extra and imported
only when a line is measured.
"""

from __future__ import annotations

import textwrap

WRAP = 78
#: The fixed lines drawn in bold (owner, 2026-12-04): whichever "does not mean safe" line is shown.
BOLD_LINES = ("legend.not_safe", "legend.not_safe_none")
#: The legend's fixed lines (pt), each wrapped to a measured width in its own weight, not a count of characters:
#: :data:`LINE_WIDTH_PT`, about the width the lines reached at :data:`WRAP` characters (owner, 2026-12-11; every
#: fixed line, 2026-12-12). A last row never holds a single word while the row above can spare one and keep
#: :data:`LEAST_WORDS_ABOVE` (owner, 2026-12-12; the class sentences too, at their own wrap, 2026-12-13).
LINE_SIZE = 9
LINE_WIDTH_PT = 388.0
LEAST_WORDS_ABOVE = 3


def line_width(key: str, text: str) -> float:
    """The width (pt) of ``text`` drawn as the fixed line ``key``: :data:`LINE_SIZE`, bold for :data:`BOLD_LINES`."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    font = FontProperties(size=LINE_SIZE, weight="bold" if key in BOLD_LINES else "normal")
    return TextToPath().get_text_width_height_descent(text, font, ismath=False)[0]


def line_rows(key: str, line: str) -> list[str]:
    """A fixed line's rows: as many words as fit :data:`LINE_WIDTH_PT` in the line's own weight, then
    :func:`no_lone_last_word`."""
    rows: list[str] = []
    for word in line.split():
        wider = f"{rows[-1]} {word}" if rows else word
        if rows and line_width(key, wider) <= LINE_WIDTH_PT:
            rows[-1] = wider
        else:
            rows.append(word)
    return no_lone_last_word(rows)


def sentence_rows(sentence: str) -> list[str]:
    """A class sentence's rows: :data:`WRAP` - 8 characters each, then :func:`no_lone_last_word` (owner,
    2026-12-13)."""
    return no_lone_last_word(textwrap.wrap(sentence, WRAP - 8))


def no_lone_last_word(rows: list[str]) -> list[str]:
    """``rows`` with a single-word last row given the last word of the row above, if that row keeps at least
    :data:`LEAST_WORDS_ABOVE` words; otherwise unchanged. The row only gets shorter, so it still fits."""
    if len(rows) < 2 or len(rows[-1].split()) > 1:
        return rows
    above = rows[-2].split()
    if len(above) - 1 < LEAST_WORDS_ABOVE:
        return rows
    return [*rows[:-2], " ".join(above[:-1]), f"{above[-1]} {rows[-1]}"]

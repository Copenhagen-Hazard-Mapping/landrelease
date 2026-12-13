# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's words: the label table, and the plain-language check every one of them must pass.

``field/labels.csv`` is the one table of the field map's labels and colours: one row per key, with its kind, its
colour, opacity and pattern where it has a swatch, and its English text (the only language, owner 2026-11-23).
The ``.qml`` styles and the legend are generated from it; no word is typed into them.

:func:`check` is the plain-language check (owner, 2026-11-23). It returns one line per problem, empty when there is
none:

* **class labels, class sentences, the title, the face's lines (area, records cut-off, north, scale), the base-layer
  names, the lines of the field map's options and the mock-up mark** use no term of ``field/banned_terms.csv``
  (whole words, any case) - words that read as "safe", promise what a desk assessment cannot, or are jargon;
* **length**: a class label or base-layer name at most :data:`MAX_LABEL_WORDS` words; every sentence of every text
  at most :data:`MAX_SENTENCE_WORDS`, counted with each placeholder filled with its longest value (:data:`LONGEST`);
* **fixed legend lines** are exempt from the banned list - ``legend.not_safe`` must say "does not mean safe" - and
  are checked for presence instead: each of :data:`REQUIRED_LINES` present and non-empty, and saying what it is for
  (:data:`LINE_MUST_HOLD`);
* **placeholders**: only those the field code fills (:data:`LONGEST`), and each class sentence keeps its numbers.

Pure apart from reading the two package files.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from importlib import resources

MAX_LABEL_WORDS = 3
MAX_SENTENCE_WORDS = 20
#: The longest area name ``field-map --area-name`` takes: the face's area line is held to the check with it.
MAX_AREA_WORDS = 6

#: Every placeholder the field code fills, with its longest value - the worst case the length rule is held to.
LONGEST = {
    "area_share": "10 %",
    "area_km2": "12,000",
    "held": "less than a tenth",
    "held_lowest": "less than a tenth",
    # The lowest class's label, filled from the table; a label holds at most three words.
    "lowest_label": "three word label",
    # Given to field-map (owner, 2026-12-04): the area's name, at most MAX_AREA_WORDS words, and the cut-off date.
    "area_name": " ".join(["word"] * MAX_AREA_WORDS),
    "records_date": "30 September 2026",
    "scale_km": "1,000",
    # The field map's options (owner, 2026-12-11): the later test's cut year and its share of the lowest class on
    # the coarsest ladder, and the distance of the overlay of ground distant from every recorded hazard.
    "cut_year": "2026",
    "later_lowest": "less than a tenth",
    "distant_km": "1,000",
}
#: The placeholders that carry a number of testing.
NUMBERS = ("area_share", "area_km2", "held", "held_lowest")
KINDS = ("title", "face_line", "base_label", "class_label", "class_text", "fixed_line", "overlay_line", "mockup_mark")
#: Kinds held to the banned list; fixed lines are not (see the module docstring). The lines of the field map's
#: options (``overlay_line``, owner 2026-12-11) are: none of them needs to say "safe".
SCREENED = ("title", "face_line", "base_label", "class_label", "class_text", "overlay_line", "mockup_mark")
#: Kinds held to the label length.
LABELS = ("class_label", "base_label")
REQUIRED_LINES = (
    "legend.not_safe",
    "legend.not_safe_none",
    "legend.recorded_only",
    "legend.nts_only",
    "legend.optimistic",
    "legend.few_hazards",
    "legend.no_band",
    "legend.band_sites",
    "legend.band_seeds",
    "legend.band_mixed",
)
#: What a fixed line must contain to say what it is for: words (lower case) and placeholders.
LINE_MUST_HOLD = {
    "legend.not_safe": ("safe", "{held_lowest}"),
    "legend.not_safe_none": ("safe", "known hazards only", "{lowest_label}"),
    "legend.no_band": ("coarsely", "not measured"),
    # what set the band the words were rounded to (owner, 2026-11-26)
    "legend.band_sites": ("rounded", "on record"),
    "legend.band_seeds": ("rounded", "rebuilt"),
    "legend.band_mixed": ("rounded", "on record", "rebuilt"),
    # the map shows a calculated ranking, not the recorded hazards (owner, 2026-12-11)
    "legend.recorded_only": ("recorded", "calculated"),
    "legend.nts_only": ("non-technical survey", "cancel", "release"),
    "legend.optimistic": ("testing",),
}
#: Lines that must carry no number: shown when the lowest class held nothing, where a number would reassure.
NO_NUMBER = ("legend.not_safe_none",)
#: The numbers each class sentence must keep.
CLASS_NUMBERS = {
    "class.1.text": ("area_share", "area_km2", "held"),
    "class.2.text": ("area_share", "area_km2", "held"),
    "class.3.text": ("area_share", "area_km2", "held"),
    "class.4.text": ("area_km2", "held"),
}
_PLACEHOLDER = re.compile(r"\{([a-z0-9_]+)\}")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Label:
    """One row of the label table."""

    key: str
    kind: str
    colour: str
    opacity: str
    pattern: str
    text: str


def load_labels() -> list[Label]:
    """The rows of ``field/labels.csv``, in file order."""
    with resources.files("landrelease").joinpath("field", "labels.csv").open(encoding="utf-8", newline="") as f:
        return [Label(r["key"], r["kind"], r["colour"], r["opacity"], r["pattern"], r["en"]) for r in csv.DictReader(f)]


def load_banned() -> list[str]:
    """The banned terms of ``field/banned_terms.csv``, lower case."""
    with resources.files("landrelease").joinpath("field", "banned_terms.csv").open(encoding="utf-8", newline="") as f:
        return [row["term"].strip().lower() for row in csv.DictReader(f) if row["term"].strip()]


def fill_longest(text: str) -> str:
    """``text`` with every known placeholder replaced by its longest value; unknown ones stay as written."""
    return _PLACEHOLDER.sub(lambda m: LONGEST.get(m.group(1), m.group(0)), text)


def banned_hits(text: str, banned: list[str]) -> list[str]:
    """The banned terms ``text`` contains as whole words or phrases, any case, in list order.

    A hyphen does not join words here: "hazard-free" holds "free", which is the reading the list guards against.
    """
    lowered = text.lower()
    return [term for term in banned if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered)]


def check(table: list[Label], banned: list[str]) -> list[str]:
    """Every problem of ``table`` under the plain-language rules; empty when it passes."""
    problems: list[str] = []
    for row in table:
        problems += _row_problems(row, banned)
    keys = {row.key: row for row in table}
    for key in REQUIRED_LINES:
        if key not in keys:
            problems.append(f"{key}: missing - every fixed legend line must be present")
    return problems


def _row_problems(row: Label, banned: list[str]) -> list[str]:
    if row.kind not in KINDS:
        return [f"{row.key}: unknown kind {row.kind!r}; expected one of {list(KINDS)}"]
    if not row.text.strip():
        return [f"{row.key}: empty text"]
    problems = _placeholder_problems(row) + _length_problems(row)
    if row.kind in SCREENED:
        problems += [f"{row.key}: banned term {term!r}" for term in banned_hits(_PLACEHOLDER.sub("", row.text), banned)]
    for needed in LINE_MUST_HOLD.get(row.key, ()):
        if needed not in row.text.lower():
            problems.append(f"{row.key}: must hold {needed!r} to say what the line is for")
    return problems


def _placeholder_problems(row: Label) -> list[str]:
    used = set(_PLACEHOLDER.findall(row.text))
    problems = [f"{row.key}: unknown placeholder {{{name}}}" for name in sorted(used - set(LONGEST))]
    numbers = sorted(used & set(NUMBERS))
    if row.key in NO_NUMBER and numbers:
        problems.append(f"{row.key}: must carry no number, found {numbers}")
    problems += [
        f"{row.key}: lost its number {{{name}}}" for name in CLASS_NUMBERS.get(row.key, ()) if name not in used
    ]
    return problems


def _length_problems(row: Label) -> list[str]:
    filled = fill_longest(row.text).strip()
    if row.kind in LABELS and len(filled.split()) > MAX_LABEL_WORDS:
        return [f"{row.key}: {len(filled.split())} words, a label holds at most {MAX_LABEL_WORDS}"]
    long_ones = [s for s in _SENTENCE_END.split(filled) if len(s.split()) > MAX_SENTENCE_WORDS]
    return [f"{row.key}: a sentence of {len(s.split())} words, at most {MAX_SENTENCE_WORDS}" for s in long_ones]

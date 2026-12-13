# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The plain-language check of the field map's text: the label table, as shipped, and the rules one by one.

Every word a survey team leader reads on the field map comes from ``field/labels.csv``. The check holds that table
to three rules (owner, 2026-11-23):

* class labels and class sentences use none of the banned terms - words that read as "safe", promise what desk
  assessment cannot, or are jargon - and stay short: a label at most 3 words, a sentence at most 20, counted with
  every placeholder filled with its longest value;
* the fixed legend lines are exempt from the banned list - one of them must say "does not mean safe" - and are
  checked for presence instead, and for saying what they must;
* a text uses only the placeholders the field code fills.

English is the only language (owner, 2026-11-23).
"""

from __future__ import annotations

import pytest

from landrelease import field_text as FT


@pytest.fixture(scope="module")
def table() -> list[FT.Label]:
    return FT.load_labels()


@pytest.fixture(scope="module")
def banned() -> list[str]:
    return FT.load_banned()


# --------------------------------------------------------------------------- the shipped table


def test_the_shipped_table_passes_the_check(table, banned):
    assert FT.check(table, banned) == []


def test_the_table_holds_every_class_the_legend_needs(table):
    keys = {row.key for row in table}
    for n in (1, 2, 3, 4):
        assert {f"class.{n}.label", f"class.{n}.text"} <= keys
    assert {"no_map_data.label", "no_map_data.text", "title", "synthetic.mark"} <= keys
    assert set(FT.REQUIRED_LINES) <= keys


def test_the_banned_list_is_not_empty_and_lower_case(banned):
    assert len(banned) >= 20
    assert all(term == term.strip().lower() and term for term in banned)
    assert "safe" in banned and "probability" in banned


def test_the_not_safe_line_carries_the_lowest_class_number(table):
    line = next(row for row in table if row.key == "legend.not_safe")
    assert "{held_lowest}" in line.text
    assert "safe" in line.text.lower()


def test_class_and_legend_rows_have_a_colour_or_a_pattern(table):
    for row in table:
        if row.key.startswith(("class.", "no_map_data.")) and row.key.endswith(".label"):
            assert row.colour or row.pattern, row.key


# --------------------------------------------------------------------------- each rule fires


def _row(key: str, kind: str, text: str) -> FT.Label:
    return FT.Label(key=key, kind=kind, colour="", opacity="", pattern="", text=text)


def _with(table: list[FT.Label], key: str, text: str) -> list[FT.Label]:
    return [FT.Label(**{**row.__dict__, "text": text}) if row.key == key else row for row in table]


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("class.4.label", "Safe ground"),
        ("class.1.text", "The model ranks this first. It is {area_share} of the area, about {area_km2} km²."),
        ("class.2.text", "Plan survey here next. Ground here was cleared before. In testing, {held} fell here."),
        ("class.3.label", "Probability medium"),
        ("no_map_data.text", "No score here."),
    ],
)
def test_a_banned_term_in_a_class_text_is_found(table, banned, key, text):
    problems = FT.check(_with(table, key, text), banned)
    assert any(key in p and "banned" in p for p in problems), problems


def test_banned_terms_match_whole_words_only(banned):
    assert FT.banned_hits("Plan survey here first.", banned) == []
    assert FT.banned_hits("This is not safe.", banned) == ["safe"]
    assert FT.banned_hits("Hazard-free ground", banned) == ["free"]
    assert FT.banned_hits("The SAFE area", banned) == ["safe"]


def test_a_long_label_is_found(table, banned):
    problems = FT.check(_with(table, "class.1.label", "The very highest priority here"), banned)
    assert any("class.1.label" in p and "words" in p for p in problems)


def test_a_long_sentence_is_found_after_filling_the_placeholders(table, banned):
    # 19 words as written; filled with the longest values it is 22, above the limit of 20.
    text = (
        "Plan survey here first because in testing {held} of the known hazard ground fell inside {area_share} "
        "of the area."
    )
    assert len(text.split()) <= 20
    problems = FT.check(_with(table, "class.1.text", text), banned)
    assert any("class.1.text" in p and "words" in p for p in problems), problems


def test_a_fixed_line_may_say_safe_but_not_be_missing_or_empty(table, banned):
    assert (
        FT.check(_with(table, "legend.not_safe", "Lower priority does not mean safe. {held_lowest} fell here."), banned)
        == []
    )
    missing = [row for row in table if row.key != "legend.recorded_only"]
    assert any("legend.recorded_only" in p and "missing" in p for p in FT.check(missing, banned))
    assert any("legend.nts_only" in p and "empty" in p for p in FT.check(_with(table, "legend.nts_only", " "), banned))


def test_the_fixed_lines_must_say_what_they_are_for(table, banned):
    no_number = _with(table, "legend.not_safe", "Lower priority does not mean safe.")
    assert any("legend.not_safe" in p and "held_lowest" in p for p in FT.check(no_number, banned))
    no_safe = _with(table, "legend.not_safe", "Lower priority is lower. In testing, {held_lowest} fell here.")
    assert any("legend.not_safe" in p and "safe" in p for p in FT.check(no_safe, banned))
    no_release = _with(table, "legend.nts_only", "Use this map to decide where survey goes first.")
    assert any("legend.nts_only" in p for p in FT.check(no_release, banned))
    shows = _with(table, "legend.recorded_only", "The map shows where hazards have been recorded so far.")
    assert any("legend.recorded_only" in p and "calculated" in p for p in FT.check(shows, banned))


def test_the_recorded_only_line_says_the_priorities_are_calculated_not_that_the_map_shows_hazards(table):
    """The map shows a calculated ranking, not the recorded hazards; the line is the same for every configuration, so
    it names no input (owner, 2026-12-11)."""
    rows = {row.key: row.text for row in table}
    assert rows["legend.recorded_only"] == (
        "The priorities are calculated from the hazards recorded so far and from the land around them. Ground that "
        "nobody has surveyed can rank low for that reason alone."
    )
    assert "shows" not in rows["legend.recorded_only"]
    assert not any(word in rows["legend.recorded_only"] for word in ("roads", "rivers", "slope"))


def test_a_fixed_line_is_held_to_the_sentence_length_too(table, banned):
    long_line = " ".join(["word"] * 21) + "."
    assert any(
        "legend.optimistic" in p and "words" in p
        for p in FT.check(_with(table, "legend.optimistic", long_line), banned)
    )


def test_an_unknown_placeholder_is_found(table, banned):
    problems = FT.check(
        _with(table, "class.2.text", "It is {area_pct} of the area. In testing, {held} fell here."), banned
    )
    assert any("class.2.text" in p and "area_pct" in p for p in problems)


def test_a_class_sentence_must_keep_its_numbers(table, banned):
    problems = FT.check(_with(table, "class.1.text", "Plan survey here first."), banned)
    assert any("class.1.text" in p and "held" in p for p in problems)


def test_an_unknown_kind_is_refused(table, banned):
    problems = FT.check([*table, _row("extra", "tooltip", "Hello.")], banned)
    assert any("extra" in p and "kind" in p for p in problems)


def test_filling_uses_the_longest_values():
    filled = FT.fill_longest("{area_share} {area_km2} {held} {held_lowest}")
    assert filled.split() == [
        *FT.LONGEST["area_share"].split(),
        FT.LONGEST["area_km2"],
        *FT.LONGEST["held"].split(),
        *FT.LONGEST["held_lowest"].split(),
    ]


def test_the_none_line_says_safe_and_known_hazards_only_and_carries_no_number(table, banned):
    line = next(row for row in table if row.key == "legend.not_safe_none")
    assert "safe" in line.text and "known hazards only" in line.text
    assert FT._PLACEHOLDER.findall(line.text) == ["lowest_label"]  # a label, never a number
    no_label = _with(table, "legend.not_safe_none", line.text.replace("{lowest_label}", "Lower priority"))
    assert any("legend.not_safe_none" in p and "lowest_label" in p for p in FT.check(no_label, banned))
    with_number = _with(table, "legend.not_safe_none", line.text + " In testing, {held_lowest} fell here.")
    assert any("legend.not_safe_none" in p and "number" in p for p in FT.check(with_number, banned))
    no_known = _with(table, "legend.not_safe_none", "Lower priority does not mean safe.")
    assert any("legend.not_safe_none" in p and "known hazards only" in p for p in FT.check(no_known, banned))


def test_the_no_band_note_says_the_numbers_are_coarse_and_the_spread_unmeasured(table, banned):
    line = next(row for row in table if row.key == "legend.no_band")
    assert "coarsely" in line.text and "not measured" in line.text and "{" not in line.text
    vague = _with(table, "legend.no_band", "These numbers are rough.")
    assert any("legend.no_band" in p for p in FT.check(vague, banned))
    without = [row for row in table if row.key != "legend.no_band"]
    assert any("legend.no_band" in p and "missing" in p for p in FT.check(without, banned))


#: The owner's wording of the band lines (2026-11-26): which source set the band the words were rounded to.
BAND_LINES = {
    "legend.band_sites": "The shares are rounded. They would change if other hazards were on record.",
    "legend.band_seeds": "The shares are rounded. They change a little each time the model is rebuilt.",
    "legend.band_mixed": (
        "The shares are rounded. They change with the hazards on record and each time the model is rebuilt."
    ),
}


def test_the_band_lines_are_the_owners_and_pass_the_check(table, banned):
    rows = {row.key: row for row in table}
    for key, text in BAND_LINES.items():
        assert rows[key].text == text and rows[key].kind == "fixed_line"
    assert FT.check(table, banned) == []


@pytest.mark.parametrize("key", sorted(BAND_LINES))
def test_a_band_line_must_say_it_is_rounded_and_what_moves_it(table, banned, key):
    vague = _with(table, key, "The shares are approximate.")
    assert any(key in p for p in FT.check(vague, banned))
    without = [row for row in table if row.key != key]
    assert any(key in p and "missing" in p for p in FT.check(without, banned))

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's rules and numbers: the ``field:`` config block, the two class rules, the words, the lookup.

Every number on the field map is read from the run's ``oof_metrics.json``; these tests build that artefact's curve
by hand, so each expectation can be worked out on paper. The rules are the owner's (2026-11-23): variant A with
limits 2 / 5 / 10 % is the default; B is built so that it can be compared.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import _small_config_dict

from landrelease import field_map as FM
from landrelease import field_text as FT
from landrelease.config import Config
from landrelease.field_config import FieldCfg

# --------------------------------------------------------------------------- config


def test_the_default_rule_is_a_at_two_five_ten_percent():
    cfg = FieldCfg()
    assert cfg.rule == "area_share"
    assert cfg.limits == [0.02, 0.05, 0.10]
    assert cfg.min_sites == 30


def test_the_field_block_is_read_and_left_out_of_the_fingerprint(tmp_path):
    from landrelease.pipeline import _development_fingerprint

    d = _small_config_dict()
    plain = Config.from_dict(d, root=tmp_path)
    d["field"] = {"rule": "hazard_share", "limits": [0.01, 0.03, 0.2]}
    cfg = Config.from_dict(d, root=tmp_path)
    assert cfg.field_map.rule == "hazard_share" and cfg.field_map.limits == [0.01, 0.03, 0.2]
    assert plain.field_map == FieldCfg()
    # The field map draws a finished run; it cannot change what was trained or selected.
    assert _development_fingerprint(cfg) == _development_fingerprint(plain)


@pytest.mark.parametrize(
    ("block", "words"),
    [
        ({"rule": "by_hand"}, "field.rule"),
        ({"limits": [0.02, 0.05]}, "field.limits"),
        ({"limits": [0.05, 0.02, 0.10]}, "ascending"),
        ({"limits": [0.02, 0.05, 0.103]}, "0.005"),
        ({"limits": [0.02, 0.05, 1.0]}, "below 1"),
        ({"limits": [0.0, 0.05, 0.1]}, "above 0"),
        ({"limits": [0.02, True, 0.1]}, "field.limits"),
        ({"max_limits": [0.05, 0.15, 0.307]}, "0.005"),
        ({"hazard_targets": [0.5, 0.5, 0.9]}, "ascending"),
        ({"hazard_targets": [0.5, 0.75, 1.2]}, "field.hazard_targets"),
        ({"min_sites": 0}, "field.min_sites"),
        ({"min_sites": 2.5}, "field.min_sites"),
    ],
)
def test_a_bad_field_block_is_refused_at_load(tmp_path, block, words):
    d = _small_config_dict() | {"field": block}
    with pytest.raises(ValueError, match=words):
        Config.from_dict(d, root=tmp_path)


# --------------------------------------------------------------------------- the curve, by hand

#: 1,000 assessed cells; the curve has a point at every 0.5 % (5 cells) and the targets' captured share at each.
N = 1000


def _artefact(held_at, *, n_sites: int = 60, km2_per_cell: float = 0.0625, model: str = "rf") -> dict:
    """A minimal ``oof_metrics.json``: the header fields the field map carries, one model's curve and table."""
    ks = [FM.budget_count(0.005 * i, N) for i in range(1, 201)]
    return {
        "run_id": "abc123-20261124T000000Z",
        "positive_label_states": ["suspected", "confirmed"],
        "hazard_filter": "targets: every hazard record except released land",
        "models": {
            model: {
                "curve": {
                    "area_share": [k / N for k in ks],
                    "n_flagged": ks,
                    "hazard_area_covered": {"targets": [float(held_at(k / N)) for k in ks]},
                },
                "table": [
                    {
                        "row": "budget",
                        "area_budget": 0.01,
                        "n_flagged": 10,
                        "flagged_area_km2": 10 * km2_per_cell,
                        "polygon_pod": {"n_polygons": n_sites},
                    }
                ],
            }
        },
    }


def _concave(share: float) -> float:
    """A good ranking: half the hazard ground in the top 5 %, three quarters by 15 %, nine tenths by 30 %."""
    points = [(0.0, 0.0), (0.02, 0.3), (0.05, 0.5), (0.10, 0.62), (0.15, 0.75), (0.30, 0.9), (1.0, 1.0)]
    return float(np.interp(share, [p[0] for p in points], [p[1] for p in points]))


def test_the_curve_is_read_with_its_cells_km2_and_sites():
    curve = FM.read_curve(_artefact(_concave), "rf")
    assert curve.n_assessed == N
    assert curve.km2_per_cell == pytest.approx(0.0625)
    assert curve.n_sites == 60
    assert curve.held(0.05) == pytest.approx(0.5)
    assert curve.held(0.0) == 0.0 and curve.held(1.0) == pytest.approx(1.0)


def test_a_share_off_the_curve_is_refused_not_interpolated():
    curve = FM.read_curve(_artefact(_concave), "rf")
    with pytest.raises(ValueError, match="0.5 %"):
        curve.held(0.0333)


def test_an_unknown_model_or_a_missing_targets_curve_is_refused():
    with pytest.raises(KeyError, match="xgboost"):
        FM.read_curve(_artefact(_concave), "xgboost")
    art = _artefact(_concave)
    art["models"]["rf"]["curve"]["hazard_area_covered"] = {}
    with pytest.raises(ValueError, match="targets"):
        FM.read_curve(art, "rf")


# --------------------------------------------------------------------------- variant A


def test_variant_a_classes_are_the_limits_and_hold_the_curve_differences():
    curve = FM.read_curve(_artefact(_concave), "rf")
    plan = FM.class_plan(curve, FieldCfg())
    assert plan.rule == "area_share" and not plan.fallback and not plan.few_hazards
    assert plan.edges == (0.02, 0.05, 0.10)
    numbers = plan.classes
    assert [c.number for c in numbers] == [1, 2, 3, 4]
    assert [c.area_share for c in numbers] == pytest.approx([0.02, 0.03, 0.05, 0.90])
    assert [c.held for c in numbers] == pytest.approx([0.3, 0.2, 0.12, 0.38])
    assert sum(c.held for c in numbers) == pytest.approx(1.0)
    assert [c.area_km2 for c in numbers] == pytest.approx([20 * 0.0625, 30 * 0.0625, 50 * 0.0625, 900 * 0.0625])


def test_variant_a_with_few_sites_keeps_the_limits_and_says_too_few():
    curve = FM.read_curve(_artefact(_concave, n_sites=8), "rf")
    plan = FM.class_plan(curve, FieldCfg())
    assert plan.edges == (0.02, 0.05, 0.10) and plan.few_hazards and not plan.fallback


# --------------------------------------------------------------------------- variant B


def test_variant_b_edges_are_the_first_step_reaching_each_target():
    curve = FM.read_curve(_artefact(_concave), "rf")
    plan = FM.class_plan(curve, FieldCfg(rule="hazard_share"))
    assert plan.rule == "hazard_share" and not plan.fallback
    assert plan.edges == pytest.approx((0.05, 0.15, 0.30))
    assert [c.held for c in plan.classes[:3]] == pytest.approx([0.5, 0.25, 0.15])


def test_variant_b_edges_are_capped():
    curve = FM.read_curve(_artefact(lambda s: s), "rf")  # a ranking no better than chance
    plan = FM.class_plan(curve, FieldCfg(rule="hazard_share"))
    assert plan.edges == pytest.approx((0.05, 0.15, 0.30))
    assert plan.capped == (True, True, True)


def test_variant_b_edges_stay_strictly_ascending_when_one_step_reaches_two_targets():
    curve = FM.read_curve(_artefact(lambda s: 0.0 if s < 0.04 else 0.95), "rf")
    plan = FM.class_plan(curve, FieldCfg(rule="hazard_share"))
    assert plan.edges == pytest.approx((0.04, 0.045, 0.05))


def test_variant_b_below_min_sites_falls_back_to_a_and_says_so():
    curve = FM.read_curve(_artefact(_concave, n_sites=8), "rf")
    plan = FM.class_plan(curve, FieldCfg(rule="hazard_share"))
    assert plan.rule == "area_share" and plan.fallback and plan.few_hazards
    assert plan.edges == (0.02, 0.05, 0.10)


# --------------------------------------------------------------------------- words


@pytest.mark.parametrize(
    ("value", "band", "words"),
    [
        (0.0, 0.03, "none"),
        (0.04, 0.03, "less than a tenth"),  # owner, 2026-11-24: below 0.05 on the fine ladder
        (0.0499, 0.05, "less than a tenth"),
        (0.05, 0.03, "about a tenth"),  # "below 0.05" is strict
        (0.04, 0.08, "a small part"),  # the coarser ladders keep their own lowest word
        (1.0, 0.03, "all"),
        (0.5, 0.03, "about half"),
        (0.5, 0.08, "about half"),
        (0.5, 0.2, "about half"),
        (0.26, 0.05, "about a quarter"),  # w = 0.05 is still the fine ladder
        (0.15, 0.05, "about a sixth"),  # owner, 2026-12-08: was "about a tenth", the lower of tenth and fifth
        (0.45, 0.05, "about two fifths"),  # a tie between two words goes to the lower one (exact in floats)
        (0.62, 0.03, "about three fifths"),
        (0.12, 0.08, "a small part"),
        (0.2, 0.08, "about a quarter"),  # "< 0.2" is strict
        (0.86, 0.08, "most"),
        (0.85, 0.08, "about three quarters"),  # "> 0.85" is strict
        (0.1, 0.10001, "a small part"),  # just above 0.10: the coarsest ladder
        (0.3, 0.2, "about half"),
        (0.7, 0.2, "about half"),
        (0.71, 0.2, "most"),
        (0.29, 0.2, "a small part"),
    ],
)
def test_a_share_goes_to_the_nearest_word_of_the_ladder_its_band_picks(value, band, words):
    assert FM.in_words(value, band) == words


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (0.15, "about a sixth"),  # owner, 2026-12-08: a real map's two classes both read "about a fifth"
        (0.17, "about a sixth"),
        (0.20, "about a fifth"),
        (0.25, "about a quarter"),
        (0.43, "about two fifths"),
        (0.13, "about a tenth"),  # the band's edges, from the 0.01 control: 0.14-0.18 changed, nothing else
        (0.14, "about a sixth"),
        (0.18, "about a sixth"),
        (0.19, "about a fifth"),
    ],
)
def test_on_the_fine_ladder_a_share_near_a_sixth_reads_about_a_sixth(value, words):
    assert FM.in_words(value, 0.05) == words


def test_the_not_safe_line_and_the_lowest_class_text_give_the_same_words():
    shares = (0.43, 0.25, 0.17, 0.156)
    classes = tuple(FM.ClassNumbers(n, 0.05, 10.0, held) for n, held in enumerate(shares, start=1))
    plan = FM.ClassPlan("area_share", (0.02, 0.05, 0.1), classes, few_hazards=False, fallback=False)
    texts = FM.field_texts(FT.load_labels(), plan, (0.04, 0.04, 0.04, 0.04))
    lowest = texts.classes[-1]
    line = dict(texts.lines)["legend.not_safe"]
    assert lowest.held_words == "about a sixth"
    assert f"In testing, {lowest.held_words} of the known hazard ground" in line and lowest.held_words in lowest.text


def test_the_words_fit_the_longest_placeholder_value():
    longest = max(len(w.split()) for w in FM.all_words())
    assert longest == len(FT.LONGEST["held"].split())


@pytest.mark.parametrize(("km2", "text"), [(662.5, "660"), (12_345.0, "12,000"), (1.25, "1.3"), (0.04, "0.04")])
def test_km2_are_shown_to_two_significant_figures(km2, text):
    assert FM.km2_text(km2) == text


@pytest.mark.parametrize(("share", "text"), [(0.02, "2 %"), (0.03, "3 %"), (0.9, "90 %"), (0.125, "12.5 %")])
def test_area_shares_are_whole_or_half_percent(share, text):
    assert FM.share_text(share) == text


# --------------------------------------------------------------------------- the noise band


def _band(tmp_path, sd, model="rf", schema=None):
    path = tmp_path / "noise_band.json"
    body = {"schema": schema or FM.NOISE_SCHEMA, "models": {model: {"class_held_sd": sd}}}
    path.write_text(json.dumps(body))
    return path


def test_the_band_is_twice_the_sd_per_class(tmp_path):
    assert FM.read_band(_band(tmp_path, [0.01, 0.02, 0.03, 0.04]), "rf") == pytest.approx((0.02, 0.04, 0.06, 0.08))


@pytest.mark.parametrize(
    ("sd", "model", "schema", "words"),
    [
        ([0.01, 0.02, 0.03], "rf", None, "four"),
        ([0.01, 0.02, 0.03, -0.1], "rf", None, "four"),
        ([0.01, 0.02, 0.03, 0.04], "lr", None, "rf"),
        ([0.01, 0.02, 0.03, 0.04], "rf", "other/1", "schema"),
    ],
)
def test_a_bad_band_file_is_refused(tmp_path, sd, model, schema, words):
    with pytest.raises(ValueError, match=words):
        FM.read_band(_band(tmp_path, sd, model=model, schema=schema), "rf")


def test_no_band_file_means_refusal(tmp_path):
    with pytest.raises(FileNotFoundError, match="noise band"):
        FM.read_band(tmp_path / "absent.json", "rf")


def _band_2(tmp_path, band, source, model="rf"):
    path = tmp_path / "noise_band.json"
    entry = {"class_held_sd": [0.01] * 4, "class_band": band, "band_source": source}
    path.write_text(json.dumps({"schema": FM.NOISE_SCHEMA_2, "models": {model: entry}}))
    return path


def test_a_band_with_the_site_bootstrap_is_read_as_written_with_its_sources(tmp_path):
    """Owner, 2026-11-26: the band is already the wider of 2 sd and the bootstrap's half-width; it is not doubled."""
    path = _band_2(tmp_path, [0.2, 0.1, 0.02, 0.3], ["sites", "sites", "seeds", "sites"])
    assert FM.read_noise(path, "rf") == ((0.2, 0.1, 0.02, 0.3), ("sites", "sites", "seeds", "sites"))
    assert FM.read_band(path, "rf") == (0.2, 0.1, 0.02, 0.3)
    # a band of the seeds alone names its source too
    assert FM.read_noise(_band(tmp_path, [0.01, 0.02, 0.03, 0.04]), "rf")[1] == ("seeds",) * 4


@pytest.mark.parametrize(
    ("band", "source", "words"),
    [
        ([0.2, 0.1, 0.02], ["sites"] * 3, "four"),
        ([0.2, 0.1, 0.02, -0.3], ["sites"] * 4, "four"),
        ([0.2, 0.1, 0.02, 0.3], ["sites", "sites", "seeds"], "source"),
        ([0.2, 0.1, 0.02, 0.3], ["sites", "sites", "seeds", "guess"], "source"),
        (None, ["sites"] * 4, "four"),
    ],
)
def test_a_bad_band_with_the_site_bootstrap_is_refused(tmp_path, band, source, words):
    with pytest.raises(ValueError, match=words):
        FM.read_noise(_band_2(tmp_path, band, source), "rf")


# --------------------------------------------------------------------------- the texts


def _texts(n_sites: int = 60, rule: str = "area_share") -> FM.FieldTexts:
    art = _artefact(_concave, n_sites=n_sites)
    plan = FM.class_plan(FM.read_curve(art, "rf"), FieldCfg(rule=rule))
    return FM.field_texts(FT.load_labels(), plan, (0.04, 0.04, 0.04, 0.04))


def test_the_class_texts_are_filled_from_the_artefact_and_pass_the_check():
    texts = _texts()
    one = texts.classes[0]
    assert one.label == "Highest priority"
    assert "2 %" in one.text and "1.3 km²" in one.text and "about a third" in one.text
    assert "{" not in " ".join(c.text for c in texts.classes)
    filled = [FT.Label(f"x.{i}", "class_text", "", "", "", c.text) for i, c in enumerate(texts.classes)]
    # The filled sentences alone: the required legend lines are not in this list, so only their absence is reported.
    assert [p for p in FT.check(filled, FT.load_banned()) if "missing" not in p] == []


def test_the_not_safe_line_carries_the_lowest_class_share():
    texts = _texts()
    line = next(text for key, text in texts.lines if key == "legend.not_safe")
    assert "does not mean safe" in line and "about two fifths" in line


def test_with_few_sites_the_numbers_of_testing_are_dropped_and_the_line_appears():
    texts = _texts(n_sites=8)
    assert all("In testing" not in c.text for c in texts.classes)
    keys = [key for key, _ in texts.lines]
    assert "legend.few_hazards" in keys
    not_safe = dict(texts.lines)["legend.not_safe"]
    assert not_safe == "Lower priority does not mean safe."


def test_without_few_sites_the_few_hazards_line_is_left_out():
    assert "legend.few_hazards" not in [key for key, _ in _texts().lines]


def test_a_fallback_from_b_is_said_in_the_rule_line():
    assert "fell back" in _texts(n_sites=8, rule="hazard_share").rule_line
    assert "fell back" not in _texts(rule="hazard_share").rule_line


# --------------------------------------------------------------------------- classes on the surface


def test_classes_cut_the_ranking_at_the_edges_and_leave_unscored_cells_out():
    score = np.linspace(1.0, 0.0, 200)
    score[[3, 50]] = np.nan
    classes = FM.classify(score, (0.02, 0.05, 0.10))
    assessed = 198
    assert classes[3] == 0 and classes[50] == 0
    counts = [int((classes == c).sum()) for c in (1, 2, 3, 4)]
    assert counts == [
        FM.budget_count(0.02, assessed),
        FM.budget_count(0.05, assessed) - FM.budget_count(0.02, assessed),
        FM.budget_count(0.10, assessed) - FM.budget_count(0.05, assessed),
        assessed - FM.budget_count(0.10, assessed),
    ]
    assert classes[0] == 1 and classes[-1] == 4


def test_the_lookup_carries_the_run_the_label_policy_and_the_hazard_filter():
    art = _artefact(_concave)
    plan = FM.class_plan(FM.read_curve(art, "rf"), FieldCfg())
    texts = FM.field_texts(FT.load_labels(), plan, (0.04,) * 4)
    rows = FM.lookup_rows(art, "rf", plan, texts, (0.04,) * 4)
    assert len(rows) == 5  # four classes and no map data
    for row in rows:
        assert row["run_id"] == art["run_id"]
        assert row["label_policy"] == "suspected, confirmed"
        assert row["hazard_filter"] == art["hazard_filter"]
        assert row["rule"] == "area_share" and row["model"] == "rf"
        assert row["caveat"]
    assert rows[0]["held_words"] == "about a third" and rows[0]["ladder"] == "fine"
    assert rows[-1]["class"] == 0 and rows[-1]["label"] == "No map data"


def test_the_plan_line_names_the_rule_fallback_few_hazards_and_caps():
    capped = FM.class_plan(FM.read_curve(_artefact(lambda s: s), "rf"), FieldCfg(rule="hazard_share"))
    line = FM.plan_line(capped, "rf")
    assert "rule hazard_share" in line and "capped yes, yes, yes" in line and "model rf" in line
    plain = FM.class_plan(FM.read_curve(_artefact(_concave), "rf"), FieldCfg())
    assert "capped no, no, no" in FM.plan_line(plain, "rf") and "fallback no" in FM.plan_line(plain, "rf")


def test_a_lowest_class_that_held_nothing_drops_the_number_and_says_the_test_knew_only_known_hazards():
    # Owner, 2026-11-24: "none" in the not-safe line would read as reassurance.
    art = _artefact(lambda share: min(1.0, share * 10))  # everything held by the top 10 %
    plan = FM.class_plan(FM.read_curve(art, "rf"), FieldCfg())
    assert plan.classes[-1].held == pytest.approx(0.0)
    texts = FM.field_texts(FT.load_labels(), plan, (0.04,) * 4)
    lines = dict(texts.lines)
    assert "legend.not_safe" not in lines
    line = lines["legend.not_safe_none"]
    label = next(row.text for row in FT.load_labels() if row.key == "class.4.label")
    # Owner's wording, 2026-11-24, with the lowest class's label exactly as the table has it.
    assert line == (
        f"{label} does not mean safe. The test used known hazards only. "
        "Hazards that nobody has recorded can lie anywhere on this map."
    )
    assert "none" not in line.lower().split()


def test_the_none_line_is_left_out_when_the_lowest_class_held_something():
    keys = [key for key, _ in _texts().lines]
    assert "legend.not_safe" in keys and "legend.not_safe_none" not in keys


# --------------------------------------------------------------------------- without a noise band (owner, 2026-11-24)


def test_without_a_band_every_class_uses_the_coarsest_ladder_and_the_note_goes_to_the_small_print():
    art = _artefact(_concave)
    plan = FM.class_plan(FM.read_curve(art, "rf"), FieldCfg())
    texts = FM.field_texts(FT.load_labels(), plan, FM.NO_BAND)
    assert {c.ladder for c in texts.classes} == {"coarsest (no band)"}
    assert texts.classes[0].held_words == "about half"  # 0.3 on the coarsest ladder
    note = next(row.text for row in FT.load_labels() if row.key == "legend.no_band")
    assert texts.notes == (note,)
    assert "legend.no_band" not in dict(texts.lines)
    rows = FM.lookup_rows(art, "rf", plan, texts, FM.NO_BAND)
    assert [r["band"] for r in rows[:4]] == [None] * 4 and rows[0]["ladder"] == "coarsest (no band)"


def test_with_a_band_there_is_no_note():
    assert _texts().notes == ()


@pytest.mark.parametrize(
    ("sources", "key"),
    [
        (("sites",) * 4, "legend.band_sites"),
        (("seeds",) * 4, "legend.band_seeds"),
        (("sites", "seeds", "sites", "sites"), "legend.band_mixed"),
    ],
)
def test_the_small_print_names_what_set_the_band(sources, key):
    """Owner, 2026-11-26: one line, by which source set the bands; the "not measured" note only without a band."""
    plan = FM.class_plan(FM.read_curve(_artefact(_concave), "rf"), FieldCfg())
    texts = FM.field_texts(FT.load_labels(), plan, (0.04,) * 4, sources)
    assert texts.notes == (next(row.text for row in FT.load_labels() if row.key == key),)
    assert not any(k.startswith("legend.band_") for k in dict(texts.lines))
    no_band = FM.field_texts(FT.load_labels(), plan, FM.NO_BAND, sources)
    assert no_band.notes == (next(row.text for row in FT.load_labels() if row.key == "legend.no_band"),)


def test_no_band_is_the_coarsest_ladder_for_every_value():
    for value, words in ((0.1, "a small part"), (0.5, "about half"), (0.8, "most"), (0.0, "none"), (1.0, "all")):
        assert FM.in_words(value, FM.NO_BAND[0]) == words

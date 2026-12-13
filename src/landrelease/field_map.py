# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's classes and numbers: four priority classes, and what each held in testing, in words.

Every number comes from the run's ``oof_metrics.json``, for one model - nothing is typed in:

* the **coverage curve** (``models.<m>.curve``) gives, at every 0.5 % of the assessed area, the share of the known
  hazard ground (``hazard_area_covered.targets``: every record but released land) that the top of the out-of-fold
  ranking held. A class's ``held`` is the difference at its two edges;
* the **budget rows** (``models.<m>.table``) give the km² of one cell (``flagged_area_km2 / n_flagged``) and the
  number of known hazard sites (``polygon_pod.n_polygons``).

The **rules** (:func:`class_plan`, owner 2026-11-23): A (``area_share``, the default) cuts the classes at fixed
shares of the area, 2 / 5 / 10 %. B (``hazard_share``) cuts each edge at the first 0.5 % step whose share of the
hazard ground reaches its target, capped by ``max_limits``, edges kept strictly ascending; below ``min_sites`` sites
B falls back to A, and either rule then drops its numbers from testing and shows "too few hazards".

**Words, never "54 %"** (:func:`in_words`): the band of a class is twice the sd of its ``held`` across the noise
repeats (``noise_band.json``, :func:`read_band`; no file means refusal) - or, in a file of :data:`NOISE_SCHEMA_2`
(owner, 2026-11-26), the wider of that and the half-width of the site bootstrap's interval of what the class held,
as written there with its source (:data:`SEEDS` or :data:`SITES`); the small print names the source (one of
:data:`BAND_NOTES`). Its width picks a ladder, and the share
goes to the ladder's nearest word; a tie goes to the lower word; exactly 0 is "none" and exactly 1 "all". Below 0.05
the fine ladder says "less than a tenth" (owner, 2026-11-24). When the lowest class held exactly nothing, the legend
shows ``legend.not_safe_none`` instead of ``legend.not_safe``: no number, and that the test knew only known hazards.

The map classes the **final** surface at the same shares (:func:`classify`), so a class's area is the same on the
map and in the numbers. Pure; :mod:`landrelease.field_render` draws, :mod:`landrelease.cli` reads and writes.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import numpy as np

from landrelease.field_config import STEP, FieldCfg
from landrelease.field_text import Label
from landrelease.heatmap import FINAL_CAVEAT
from landrelease.oof_metrics import TARGETS, budget_count, rank_order

NOISE_SCHEMA = "landrelease.noise_band/1"
#: A band with the site bootstrap: ``class_band`` per class, already the wider of the two, and its ``band_source``.
NOISE_SCHEMA_2 = "landrelease.noise_band/2"
SEEDS, SITES = "seeds", "sites"
#: The small-print line naming what set the bands: every class by the sites, every class by the seeds, or both.
BAND_NOTES = {frozenset({SITES}): "legend.band_sites", frozenset({SEEDS}): "legend.band_seeds"}
BAND_MIXED = "legend.band_mixed"
N_CLASSES = 4
NO_MAP_DATA = 0
#: The bands of a run without a noise band (``--no-noise-band``, owner 2026-11-24): every class on the coarsest
#: ladder, the lookup's band empty, and ``legend.no_band`` in the small print.
NO_BAND = (math.inf,) * N_CLASSES
NO_BAND_LADDER = "coarsest (no band)"
#: The ladders of the plan (3.4): the widest band each serves, and its words. ``below``/``above`` are strict.
FINE = {
    "about a tenth": 0.1,
    "about a sixth": 1 / 6,  # owner, 2026-12-08: shares of 0.15 and 0.17 both read "about a fifth" without it
    "about a fifth": 0.2,
    "about a quarter": 0.25,
    "about a third": 1 / 3,
    "about two fifths": 0.4,
    "about half": 0.5,
    "about three fifths": 0.6,
    "about two thirds": 2 / 3,
    "about three quarters": 0.75,
    "about four fifths": 0.8,
    "about nine tenths": 0.9,
}
COARSE = {
    "about a quarter": 0.25,
    "about a third": 1 / 3,
    "about half": 0.5,
    "about two thirds": 2 / 3,
    "about three quarters": 0.75,
}
LADDERS = (
    ("fine", 0.05, ("less than a tenth", 0.05), FINE, None),
    ("coarse", 0.10, ("a small part", 0.2), COARSE, ("most", 0.85)),
    ("coarsest", float("inf"), ("a small part", 0.3), {"about half": 0.5}, ("most", 0.7)),
)
_HELD = re.compile(r"\{held(_lowest)?\}")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Curve:
    """One model's coverage curve, with the cell area and the number of known hazard sites."""

    n_flagged: tuple[int, ...]
    targets: tuple[float, ...]
    n_assessed: int
    km2_per_cell: float
    n_sites: int

    def held(self, share: float) -> float:
        """Share of the known hazard ground the top ``share`` of the area held; ``share`` on the 0.5 % step."""
        if share <= 0:
            return 0.0
        if abs(share / STEP - round(share / STEP)) > 1e-9:
            raise ValueError(f"share {share!r} is not on the coverage curve's 0.5 % step; it is never interpolated")
        k = budget_count(share, self.n_assessed)
        if k not in self.n_flagged:
            raise ValueError(f"the curve has no point at {k} cells (share {share!r}); it needs one every 0.5 %")
        return self.targets[self.n_flagged.index(k)]


@dataclass(frozen=True)
class ClassNumbers:
    number: int
    area_share: float
    area_km2: float
    held: float


@dataclass(frozen=True)
class ClassPlan:
    rule: str
    edges: tuple[float, float, float]
    classes: tuple[ClassNumbers, ...]
    few_hazards: bool
    fallback: bool
    capped: tuple[bool, bool, bool] = (False, False, False)


@dataclass(frozen=True)
class ClassText:
    number: int
    label: str
    text: str
    held_words: str
    ladder: str


@dataclass(frozen=True)
class FieldTexts:
    title: str
    classes: tuple[ClassText, ...]
    no_map_data: tuple[str, str]
    lines: tuple[tuple[str, str], ...]
    rule_line: str
    #: Lines for the small print besides the footer: ``legend.no_band`` when the run has no noise band.
    notes: tuple[str, ...] = ()
    #: The rows of the field map's options (:mod:`landrelease.field_overlays`), drawn after no map data: label-table
    #: key of the swatch, label, sentence. None by default.
    overlays: tuple[tuple[str, str, str], ...] = ()
    #: Whether the legend draws the no-map-data row: always, unless an option is on and no cell is without data
    #: (owner, 2026-12-11). The lookup keeps its row either way.
    show_no_map_data: bool = True


# --------------------------------------------------------------------------- reading the artefact


def read_curve(artefact: dict[str, Any], model: str) -> Curve:
    """The model's curve from a parsed ``oof_metrics.json``; refused when the model or the targets curve is absent."""
    models = artefact.get("models") or {}
    if model not in models:
        raise KeyError(f"model {model!r} is not in the evaluation artefact; it holds {sorted(models)}")
    curve, table = models[model]["curve"], models[model]["table"]
    targets = (curve.get("hazard_area_covered") or {}).get(TARGETS)
    if not targets:
        raise ValueError(f"the curve of {model!r} has no {TARGETS!r} hazard ground; no class can say what it held")
    row = next((r for r in table if r.get("n_flagged")), None)
    if row is None:
        raise ValueError(f"no budget row of {model!r} flags a cell; the cell area cannot be read")
    pod = row.get("polygon_pod") or {}
    return Curve(
        n_flagged=tuple(int(k) for k in curve["n_flagged"]),
        targets=tuple(float(v) for v in targets),
        n_assessed=int(curve["n_flagged"][-1]),
        km2_per_cell=float(row["flagged_area_km2"]) / int(row["n_flagged"]),
        n_sites=int(pod.get("n_polygons") or 0),
    )


def read_band(path: Path, model: str) -> tuple[float, ...]:
    """Each class's band (:func:`read_noise`)."""
    return read_noise(path, model)[0]


def read_noise(path: Path, model: str) -> tuple[tuple[float, ...], tuple[str, ...]]:
    """Each class's band and what set it; refused without a valid file.

    :data:`NOISE_SCHEMA`: twice the sd of ``held`` across the noise repeats, every class set by the seeds.
    :data:`NOISE_SCHEMA_2`: ``class_band`` as written, with ``band_source``.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no noise band file at {path.name}; the words are never rounded by guesswork")
    body = json.loads(path.read_text())
    if body.get("schema") not in (NOISE_SCHEMA, NOISE_SCHEMA_2):
        raise ValueError(
            f"noise band schema must be {NOISE_SCHEMA!r} or {NOISE_SCHEMA_2!r}, got {body.get('schema')!r}"
        )
    entry = (body.get("models") or {}).get(model)
    if entry is None:
        raise ValueError(f"the noise band file holds no entry for model {model!r}")
    if body["schema"] == NOISE_SCHEMA:
        return tuple(2.0 * v for v in _four(entry.get("class_held_sd"), "class_held_sd", "sds")), (SEEDS,) * N_CLASSES
    source = entry.get("band_source")
    if not isinstance(source, list) or len(source) != N_CLASSES or not set(source) <= {SEEDS, SITES}:
        raise ValueError(f"band_source must name {SEEDS!r} or {SITES!r} for each of the four classes, got {source!r}")
    return _four(entry.get("class_band"), "class_band", "bands"), tuple(source)


def _four(values: Any, key: str, what: str) -> tuple[float, ...]:
    if not isinstance(values, list) or len(values) != N_CLASSES:
        raise ValueError(f"{key} must hold four {what} >= 0, one per class, got {values!r}")
    if not all(isinstance(v, int | float) and not isinstance(v, bool) and v >= 0 for v in values):
        raise ValueError(f"{key} must hold four {what} >= 0, one per class, got {values!r}")
    return tuple(float(v) for v in values)


# --------------------------------------------------------------------------- the rules


def class_plan(curve: Curve, cfg: FieldCfg) -> ClassPlan:
    """The class edges under the configured rule, and each class's numbers."""
    few = curve.n_sites < cfg.min_sites
    capped = (False, False, False)
    if cfg.rule == "hazard_share" and not few:
        edges, capped = _hazard_edges(curve, cfg)
    else:
        edges = tuple(float(v) for v in cfg.limits)
    fallback = cfg.rule == "hazard_share" and few
    rule = "area_share" if fallback else cfg.rule
    return ClassPlan(rule, edges, _numbers(curve, edges), few, fallback, capped)


def _hazard_edges(curve: Curve, cfg: FieldCfg) -> tuple[tuple[float, ...], tuple[bool, ...]]:
    steps = [STEP * i for i in range(1, round(1 / STEP))]
    edges, capped, previous = [], [], 0.0
    for target, cap in zip(cfg.hazard_targets, cfg.max_limits, strict=True):
        reached = next((s for s in steps if curve.held(s) >= target), 1.0)
        edge = max(min(reached, cap), previous + STEP)
        edges.append(round(edge / STEP) * STEP)
        capped.append(reached > cap)
        previous = edges[-1]
    return tuple(edges), tuple(capped)


def _numbers(curve: Curve, edges: tuple[float, ...]) -> tuple[ClassNumbers, ...]:
    bounds = (0.0, *edges, 1.0)
    out = []
    for i in range(N_CLASSES):
        low, high = bounds[i], bounds[i + 1]
        cells = budget_count(high, curve.n_assessed) - budget_count(low, curve.n_assessed)
        held = (1.0 if high >= 1.0 else curve.held(high)) - curve.held(low)
        out.append(ClassNumbers(i + 1, high - low, cells * curve.km2_per_cell, held))
    return tuple(out)


def classify(score: np.ndarray, edges: tuple[float, ...]) -> np.ndarray:
    """Each cell's class, 1-4 by the ranking cut at ``edges``; 0 (no map data) where unscored."""
    order = rank_order(score)
    cuts = [budget_count(edge, len(order)) for edge in edges]
    classes = np.full(len(score), NO_MAP_DATA, dtype="uint8")
    classes[order] = np.searchsorted(cuts, np.arange(len(order)), side="right") + 1
    return classes


# --------------------------------------------------------------------------- words


def ladder_for(band: float) -> tuple[str, float, tuple[str, float] | None, dict[str, float], tuple[str, float] | None]:
    """The ladder a band picks: the first whose width is not exceeded."""
    return next(ladder for ladder in LADDERS if band <= ladder[1] + 1e-12)


def in_words(value: float, band: float) -> str:
    """``value`` (0-1) in words on the ladder ``band`` picks; ties to the lower word."""
    if value <= 0:
        return "none"
    if value >= 1:
        return "all"
    _, _, below, words, above = ladder_for(band)
    if below is not None and value < below[1]:
        return below[0]
    if above is not None and value > above[1]:
        return above[0]
    return min(words, key=lambda w: (abs(words[w] - value), words[w]))


def all_words() -> list[str]:
    """Every word any ladder can give."""
    out = {"none", "all"}
    for _, _, below, words, above in LADDERS:
        out |= set(words) | {edge[0] for edge in (below, above) if edge}
    return sorted(out)


def km2_text(km2: float) -> str:
    """Two significant figures, thousands separated: 662.5 -> "660", 12,345 -> "12,000"."""
    if km2 <= 0:
        return "0"
    exponent = Decimal(str(km2)).adjusted()
    rounded = Decimal(str(km2)).quantize(Decimal(1).scaleb(exponent - 1), rounding=ROUND_HALF_UP)
    if rounded >= 1000:
        return f"{int(rounded):,}"
    return f"{rounded.normalize():f}"


def share_text(share: float) -> str:
    """A share on the 0.5 % step as a percentage: 0.03 -> "3 %", 0.125 -> "12.5 %"."""
    return f"{round(share * 100, 1):g} %"


# --------------------------------------------------------------------------- texts


def field_texts(
    table: list[Label], plan: ClassPlan, bands: tuple[float, ...], sources: tuple[str, ...] | None = None
) -> FieldTexts:
    """Every text of the legend, filled from ``plan``; without enough sites, the numbers of testing dropped.

    ``sources`` (:func:`read_noise`) puts the line naming what set the bands into the small print; without a band
    it is ``legend.no_band``.
    """
    rows = {row.key: row.text for row in table}
    classes = []
    for numbers, band in zip(plan.classes, bands, strict=True):
        words = in_words(numbers.held, band)
        values = {"area_share": share_text(numbers.area_share), "area_km2": km2_text(numbers.area_km2), "held": words}
        text = _fill(rows[f"class.{numbers.number}.text"], values, plan.few_hazards)
        ladder = NO_BAND_LADDER if math.isinf(band) else ladder_for(band)[0]
        classes.append(ClassText(numbers.number, rows[f"class.{numbers.number}.label"], text, words, ladder))
    lowest = classes[-1].held_words
    values = {"held_lowest": lowest, "lowest_label": rows[f"class.{N_CLASSES}.label"]}
    lines = [
        (key, _fill(text, values, plan.few_hazards))
        for key, text in rows.items()
        if key.startswith("legend.") and _shown(key, plan.few_hazards, lowest == "none")
    ]
    no_data = (rows["no_map_data.label"], rows["no_map_data.text"])
    notes = _band_notes(rows, bands, sources)
    return FieldTexts(rows["title"], tuple(classes), no_data, tuple(lines), rule_line(plan), notes)


def _band_notes(rows: dict[str, str], bands: tuple[float, ...], sources: tuple[str, ...] | None) -> tuple[str, ...]:
    if all(math.isinf(b) for b in bands):
        return (rows["legend.no_band"],)
    if sources is None:
        return ()
    return (rows[BAND_NOTES.get(frozenset(sources), BAND_MIXED)],)


def _shown(key: str, few: bool, lowest_none: bool) -> bool:
    """Which legend lines appear: "too few hazards" only then, and one of the two not-safe lines."""
    conditional = {
        "legend.few_hazards": few,
        "legend.not_safe": not lowest_none,
        "legend.not_safe_none": lowest_none,
        "legend.no_band": False,  # small print, see FieldTexts.notes
        **dict.fromkeys((*BAND_NOTES.values(), BAND_MIXED), False),
    }
    return conditional.get(key, True)


def _fill(text: str, values: dict[str, str], few: bool) -> str:
    """Placeholders filled; with too few sites, every sentence carrying a number of testing left out."""
    if few:
        text = " ".join(s for s in _SENTENCE.split(text) if not _HELD.search(s))
    for name, value in values.items():
        text = text.replace(f"{{{name}}}", value)
    if re.search(r"\{[a-z_]+\}", text):
        raise ValueError(f"a placeholder is left unfilled in {text!r}")
    return text


def rule_line(plan: ClassPlan) -> str:
    """The rule, for the legend's small print."""
    edges = " / ".join(share_text(e) for e in plan.edges)
    name = {"area_share": "share of the area", "hazard_share": "share of known hazard ground"}[plan.rule]
    line = f"Rule: {name}; class edges at {edges} of the area."
    if plan.fallback:
        line += " Too few known hazard sites for the hazard-share rule; it fell back to the area-share rule."
    return line


def plan_line(plan: ClassPlan, model: str) -> str:
    """The rule as the summary prints it: rule, fallback, few hazards, which edges hit their cap, model."""
    yes = {True: "yes", False: "no"}
    capped = ", ".join(yes[c] for c in plan.capped)
    return (
        f"rule {plan.rule}; fallback {yes[plan.fallback]}; few hazards {yes[plan.few_hazards]}; capped {capped}; "
        f"model {model}"
    )


def lookup_rows(
    artefact: dict[str, Any], model: str, plan: ClassPlan, texts: FieldTexts, bands: tuple[float, ...]
) -> list[dict[str, Any]]:
    """One row per class and one for no map data, each carrying the run, the label policy and the hazard filter."""
    carried = {
        "run_id": artefact.get("run_id"),
        "model": model,
        "rule": plan.rule,
        "label_policy": ", ".join(artefact.get("positive_label_states") or []),
        "hazard_filter": artefact.get("hazard_filter"),
        "caveat": FINAL_CAVEAT,
    }
    rows = [
        {
            "class": numbers.number,
            "area_share": numbers.area_share,
            "area_km2": numbers.area_km2,
            "held": numbers.held,
            "held_words": text.held_words,
            "ladder": text.ladder,
            "band": None if math.isinf(band) else band,
            "label": text.label,
            "text": text.text,
            **carried,
        }
        for numbers, text, band in zip(plan.classes, texts.classes, bands, strict=True)
    ]
    empty = dict.fromkeys(("area_share", "area_km2", "held", "held_words", "ladder", "band"))
    label, text = texts.no_map_data
    rows.append({"class": NO_MAP_DATA, **empty, "label": label, "text": text, **carried})
    return rows

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The field map's three options (owner, 2026-12-11), each off by default (:class:`Options`).

* **A line from the test by time** (``--later-test SET``): the folder of one ``time-split`` set. The forest's
  capture of the later hazard ground at the map's class edges, the mean over the set's seeds, cut into the share each
  class held (:func:`later_shares`: the first class the capture at the first edge, the middle ones the differences,
  the last one minus the capture at the last edge). One line under "Lower priority does not mean safe" gives the
  lowest class's share, worded on the coarsest ladder (this test has no noise band); the notes file the set and the
  four shares. Refused (:func:`read_later`): a folder without a set, another schema, no figures of the map's model, a
  class edge that is not one of the set's budgets, more ranked cells than this run assesses, another label policy.
  **What a set records of its ground**: its count of ranked cells, not its grid. The ranked cells are the cells the
  set's config scores, less those under a record known at the cut, so they are fewer than this run's assessed cells
  by construction, and each budget is a share of them, not of this map's area: the shares are near the map's
  classes, not equal to them; the notes file says so.
* **Ground with a hazard on record** (``--hazard-on-record``): every cell whose square overlaps the target ground
  as the legend's numbers define it (every record but released land, ``oof_metrics.TARGETS``), drawn in a neutral
  grey over the classes; a legend row without an area (its cells are whole cells that touch a record, several
  times the recorded ground), its cells per class and one fixed line in the notes.
* **Ground distant from every recorded hazard** (``--distant-km KM``): every cell whose centre lies farther than
  ``KM`` from the target ground (zero inside a record; measured as the zones of the test by time measure,
  ``nearest_positive.distances``), drawn as sparse small dark-grey dots over the classes. A cell over target ground
  has its centre at most half its diagonal from it, so a distance at least that long keeps the two overlays apart
  (:func:`least_distant_km`); a shorter one is refused.

Nothing here changes a class, the lookup or a number of the legend: the classes and every number are computed
first, and the overlays are drawn above them and written as layers of their own.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import shapely

from landrelease import areal, io, records
from landrelease import field_map as FM
from landrelease.nearest_positive import distances
from landrelease.time_metrics import FOREST

if TYPE_CHECKING:
    import pandas as pd

    from landrelease.config import Config
    from landrelease.field_text import Label

RECORDED, DISTANT = "hazard_on_record", "distant_ground"
RECORDED_LABEL, RECORDED_TEXT = "overlay.recorded.label", "overlay.recorded.text"
RECORDED_LINE = "overlay.recorded.line"
DISTANT_LABEL, DISTANT_TEXT = "overlay.distant.label", "overlay.distant.text"
LATER_LINE = "overlay.later.line"
TEXT_KEYS = (RECORDED_LABEL, RECORDED_TEXT, RECORDED_LINE, DISTANT_LABEL, DISTANT_TEXT, LATER_LINE)
#: The line the later test's line stands under: whichever "does not mean safe" line is shown.
NOT_SAFE = ("legend.not_safe", "legend.not_safe_none")
#: The ``time-split`` documents that carry the negatives' variant and the summary per score.
LATER_SCHEMAS = ("landrelease/time_split/2", "landrelease/time_split/3")
LATER_DOCUMENT = "time_split.json"


@dataclass(frozen=True)
class Options:
    """The field map's options; every one off by default."""

    later_test: Path | None = None
    hazard_on_record: bool = False
    distant_km: float | None = None

    @property
    def on(self) -> bool:
        return self.later_test is not None or self.hazard_on_record or self.distant_km is not None

    def check(self, step_m: float) -> None:
        """Refuse a distance that is not a positive number or that could put a cell under both overlays."""
        km = self.distant_km
        if km is None:
            return
        if not isinstance(km, int | float) or isinstance(km, bool) or not math.isfinite(km) or km <= 0:
            raise ValueError(f"--distant-km must be a number above 0, got {km!r}")
        least = least_distant_km(step_m)
        if km < least:
            raise ValueError(
                f"--distant-km {km:g} is shorter than half the cell's diagonal ({least:.3f} km): a cell over recorded "
                "ground could then be distant too"
            )


def least_distant_km(step_m: float) -> float:
    """Half a cell's diagonal (km): the farthest a cell's centre lies from ground its square overlaps."""
    return step_m * math.sqrt(2) / 2 / 1000


# --------------------------------------------------------------------------- the later test


@dataclass(frozen=True)
class LaterTest:
    """One ``time-split`` set read for the map: its name, cut year, seeds, negatives and the shares per class."""

    name: str
    cut_year: int
    seeds: tuple[int, ...]
    negatives: str
    shares: tuple[float, float, float, float]
    #: The set's own bootstrap interval of the forest's capture at the last class edge, and its seed; ``None``
    #: without a bootstrap in the set.
    interval: tuple[float, float] | None = None
    bootstrap_seed: int | None = None

    @property
    def band(self) -> float:
        """The half-width of :attr:`interval`, which picks the ladder; infinite (the coarsest) without one."""
        return math.inf if self.interval is None else (self.interval[1] - self.interval[0]) / 2


def later_shares(captures: Sequence[float]) -> tuple[float, float, float, float]:
    """The share of the later hazard ground per class from the capture at the three class edges."""
    c1, c2, c3 = (float(c) for c in captures)
    return c1, c2 - c1, c3 - c2, 1.0 - c3


def later_words(share: float, band: float = math.inf) -> str:
    """A share of the later test in words on the ladder ``band`` picks, by the legend's rule (``field_map.in_words``);
    the coarsest without a band."""
    return FM.in_words(share, band)


def read_later(folder: Path, model: str, edges: Sequence[float], artefact: dict[str, Any]) -> LaterTest:
    """The set in ``folder`` read against this run: refused unless it fits (see the module docstring)."""
    path = Path(folder) / LATER_DOCUMENT
    if not path.is_file():
        raise FileNotFoundError(f"--later-test: no time-split set in {Path(folder).name!r} (no {LATER_DOCUMENT})")
    doc = json.loads(path.read_text())
    name = Path(folder).name
    if doc.get("schema") not in LATER_SCHEMAS:
        raise ValueError(f"--later-test: set {name!r} has schema {doc.get('schema')!r}, not one of {LATER_SCHEMAS}")
    figures = (doc.get("summary") or {}).get(model)
    if model != FOREST or figures is None:
        found = sorted(doc.get("summary") or {})
        raise ValueError(f"--later-test: set {name!r} measures {found}; the map's model {model!r} must be {FOREST!r}")
    _check_ground(doc, name, model, artefact)
    captures = [_capture(figures, edge, name) for edge in edges]
    seeds = tuple(int(s) for s in doc.get("seeds") or ())
    variant = str((doc.get("negatives") or {}).get("variant"))
    interval, seed = _interval(doc, model, edges[-1])
    return LaterTest(name, int(doc["cut_year"]), seeds, variant, later_shares(captures), interval, seed)


def _interval(doc: dict[str, Any], model: str, edge: float) -> tuple[tuple[float, float] | None, int | None]:
    """The bootstrap interval of the model's capture at ``edge`` (``time_metrics.bootstrap``), if the set holds it."""
    boot = doc.get("bootstrap") or {}
    row = ((boot.get("scores") or {}).get(model) or {}).get(f"capture_{round(edge * 100, 6):g}") or {}
    low, high = row.get("low"), row.get("high")
    if low is None or high is None:
        return None, None
    return (float(low), float(high)), boot.get("seed")


def _check_ground(doc: dict[str, Any], name: str, model: str, artefact: dict[str, Any]) -> None:
    """The facts of the set that can be held against this run: its ranked cells and its label policy."""
    assessed = FM.read_curve(artefact, model).n_assessed
    ranked = (doc.get("counts") or {}).get("ranked_cells")
    if not isinstance(ranked, int) or ranked <= 0 or ranked > assessed:
        raise ValueError(
            f"--later-test: set {name!r} has {ranked} ranked cells, this run assesses {assessed}: not this run's grid"
        )
    theirs = sorted(doc.get("label_policy") or [])
    ours = sorted(artefact.get("positive_label_states") or [])
    if theirs != ours:
        raise ValueError(f"--later-test: set {name!r} has label policy {theirs}, this run {ours}")


def _capture(figures: dict[str, Any], edge: float, name: str) -> float:
    percent = round(edge * 100, 6)
    key = f"capture_{percent:g}"
    value = (figures.get(key) or {}).get("mean") if float(percent).is_integer() else None
    if value is None:
        budgets = sorted(k[8:] + " %" for k in figures if k.startswith("capture_") and k[8:].isdigit())
        raise ValueError(
            f"--later-test: set {name!r} has no budget at the class edge {FM.share_text(edge)}; it has {budgets}"
        )
    return float(value)


# --------------------------------------------------------------------------- the ground on record


def _targets(cfg: Config, crs: Any) -> gpd.GeoDataFrame:
    """The target ground as the legend's numbers define it: every record but released land, repaired as scored."""
    path = cfg.path("hazards")
    if not path.exists():
        raise FileNotFoundError("the overlays need the run's hazard layer, and it is not there")
    raw = io.read_vec(path, crs=str(crs), assume_crs=cfg.declared_crs("hazards"))
    hazards, _ = areal.prepare_hazards(raw.assign(_record_id=records.record_ids(raw)))
    return areal.split_released_land(hazards)[0]


def recorded_cells(cfg: Config, cells: pd.DataFrame) -> np.ndarray:
    """Per cell, whether its square overlaps the target ground by more than nothing."""
    squares = areal.cell_squares(cells, cfg.predict.grid_resolution_m)
    return areal.hazard_overlap(squares, _targets(cfg, cells.crs)) > 0.0


def target_distances(cfg: Config, cells: pd.DataFrame) -> np.ndarray:
    """Per cell, the distance (m) from its centre to the nearest target ground, zero inside it."""
    geoms = _targets(cfg, cells.crs).geometry.to_numpy()
    return distances(cells["x"].to_numpy(), cells["y"].to_numpy(), geoms)


def distant_cells(distance: np.ndarray, km: float) -> np.ndarray:
    return np.asarray(distance, dtype="float64") > km * 1000.0


# --------------------------------------------------------------------------- built for one map


@dataclass(frozen=True)
class Overlays:
    """What the options add to one map: the later test, and per cell the two overlays (``None`` when off)."""

    later: LaterTest | None = None
    recorded: np.ndarray | None = None
    distant: np.ndarray | None = None
    distant_km: float | None = None


def build(
    cfg: Config, cells: pd.DataFrame, edges: Sequence[float], artefact: dict[str, Any], model: str, options: Options
) -> Overlays:
    """The overlays of ``options`` for the map's cells; checked apart where both are on."""
    options.check(cfg.predict.grid_resolution_m)
    later = None if options.later_test is None else read_later(options.later_test, model, edges, artefact)
    recorded = recorded_cells(cfg, cells) if options.hazard_on_record else None
    distant = None
    if options.distant_km is not None:
        distant = distant_cells(target_distances(cfg, cells), options.distant_km)
    if recorded is not None and distant is not None and (recorded & distant).any():
        raise AssertionError("a cell is both on recorded ground and distant from it; the distance rule forbids it")
    return Overlays(later, recorded, distant, options.distant_km)


def km_text(km: float) -> str:
    return f"{km:g}"


def legend_texts(texts: FM.FieldTexts, table: list[Label], overlays: Overlays, no_data_cells: int) -> FM.FieldTexts:
    """``texts`` with the options' rows and lines; every other text as it was. The no-map-data row is left out when
    no cell is without data (owner, 2026-12-11: room for the options' rows). The hazard-on-record row gives no area:
    its cells are whole cells that touch a record, several times the recorded ground (owner, 2026-12-11)."""
    rows = {row.key: row.text for row in table}
    added = []
    if overlays.later is not None:
        later = overlays.later
        values = {"cut_year": str(later.cut_year), "later_lowest": later_words(later.shares[-1], later.band)}
        added.append((LATER_LINE, FM._fill(rows[LATER_LINE], values, False)))
    rows_out = []
    if overlays.recorded is not None:
        rows_out.append((RECORDED_LABEL, rows[RECORDED_LABEL], rows[RECORDED_TEXT]))
    if overlays.distant is not None:
        sentence = FM._fill(rows[DISTANT_TEXT], {"distant_km": km_text(overlays.distant_km)}, False)
        rows_out.append((DISTANT_LABEL, rows[DISTANT_LABEL], sentence))
    lines = _after_not_safe(texts.lines, added)
    return replace(texts, lines=lines, overlays=tuple(rows_out), show_no_map_data=no_data_cells > 0)


def require_fit(texts: FM.FieldTexts, table: list[Label], footer: Any) -> None:
    """Refuse options whose rows and lines would run into the legend's small print on either page: never draw an
    overlap (owner, 2026-12-11)."""
    from landrelease.field_render import legend_room

    tight = {page: room for page, room in legend_room(texts, table, footer).items() if room < 0}
    if tight:
        pages = ", ".join(f"{page} by {-room:.2f} in" for page, room in tight.items())
        raise ValueError(f"with these options the legend would run into its small print ({pages}); leave one out")


def _after_not_safe(lines: tuple[tuple[str, str], ...], added: list[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    keys = [key for key, _ in lines]
    at = next((keys.index(k) + 1 for k in NOT_SAFE if k in keys), 0)
    return (*lines[:at], *added, *lines[at:])


# --------------------------------------------------------------------------- files and counts


def polygons(cfg: Config, cells: gpd.GeoDataFrame, overlays: Overlays) -> list[tuple[str, gpd.GeoDataFrame, str]]:
    """Each overlay that is on: its layer name, its cells' squares dissolved, and its label-table key."""
    from landrelease.field_vectors import valid_layer

    squares = areal.cell_squares(cells, cfg.predict.grid_resolution_m)
    out = []
    for name, mask, key in ((RECORDED, overlays.recorded, RECORDED_LABEL), (DISTANT, overlays.distant, DISTANT_LABEL)):
        if mask is None:
            continue
        if not mask.any():
            out.append((name, gpd.GeoDataFrame({"overlay": []}, geometry=[], crs=cells.crs), key))
            continue
        union = shapely.coverage_union_all(squares[mask])
        frame = gpd.GeoDataFrame({"overlay": [name]}, geometry=[union], crs=cells.crs)
        out.append((name, valid_layer(frame, name), key))
    return out


def _per_class(mask: np.ndarray, classes: np.ndarray) -> str:
    parts = []
    for number in (1, 2, 3, 4, FM.NO_MAP_DATA):
        mine = classes == number
        hit = int((mask & mine).sum())
        share = f"{hit / mine.sum():.3f}" if mine.sum() else "n.a."
        parts.append(f"{'no map data' if number == FM.NO_MAP_DATA else f'class {number}'} {hit} ({share})")
    return ", ".join(parts)


def note_lines(overlays: Overlays, classes: np.ndarray, table: list[Label]) -> list[str]:
    """The notes file's lines on the options that are on: the later set, the overlays' counts per class."""
    rows = {row.key: row.text for row in table}
    lines = _later_notes(overlays.later) if overlays.later is not None else []
    if overlays.recorded is not None:
        per_class = _per_class(overlays.recorded, classes)
        lines.append(rows[RECORDED_LINE])  # in the notes, not on the sheet (owner, 2026-12-11: room on the legend)
        lines.append(
            f"{rows[RECORDED_LABEL]}, cells per class (and their share of the class): {per_class}. They are whole "
            "cells that touch any record except released land, so they cover more ground than the records do."
        )
    if overlays.distant is not None:
        d, km = overlays.distant, km_text(overlays.distant_km)
        counts = f"{int(d.sum())} cells, {d.mean():.3f} of the area's cells; cells per class: {_per_class(d, classes)}"
        lines.append(f"{rows[DISTANT_LABEL]} (more than {km} km from any recorded hazard): {counts}.")
        lines.append(ZONES_NOTE)
    return lines


#: The notes file's line on the distance (owner, 2026-12-11).
ZONES_NOTE = (
    "The zones of the evaluation were measured to the records known at a cut year (the test by time); this map "
    "measures to every record on the layer but released land."
)
#: The notes file's lines on the later test that need no figure.
LATER_NOTES = (
    (
        "The per-class numbers on the sheet are from the first test (cross-validation on every record); only the line "
        "on the second test is from this set."
    ),
    (
        "The second test's budgets are shares of its own ranked cells, which leave out the ground under records known "
        "at the cut, not of this map's area: its shares are near the map's classes, not equal to them."
    ),
)


def _later_notes(later: LaterTest) -> list[str]:
    shares = ", ".join(f"class {i} {s:.3f}" for i, s in enumerate(later.shares, start=1))
    seeds = ", ".join(map(str, later.seeds))
    return [
        f"Second test: set {later.name}, cut year {later.cut_year}, seeds {seeds}, negatives {later.negatives}.",
        f"Second test, share of the later hazard ground per class (the forest, mean over the seeds): {shares}.",
        f"The second test's model was trained on fewer records than the map's model: those up to {later.cut_year}.",
        _band_note(later),
        *LATER_NOTES,
    ]


def _band_note(later: LaterTest) -> str:
    """The interval the later line's words were rounded to, or that there was none."""
    if later.interval is None:
        return "Second test, words of the sheet's line: on the coarsest ladder; the set holds no bootstrap interval."
    low, high = later.interval
    return (
        f"Second test, words of the sheet's line: rounded to the band {later.band:.3f}, the half-width of the set's "
        f"bootstrap interval of the forest's capture at the last class edge (seed {later.bootstrap_seed}): "
        f"{low:.3f} to {high:.3f}; ladder {FM.ladder_for(later.band)[0]}."
    )


def summary_lines(overlays: Overlays, classes: np.ndarray) -> list[str]:
    """The options' counts as the summary prints them: numbers and words only."""
    lines = []
    if overlays.later is not None:
        later = overlays.later
        shares = ", ".join(f"{s:.3f}" for s in later.shares)
        lines.append(
            f"later test {later.name}: cut year {later.cut_year}; shares of the later hazard ground per class "
            f"{shares}; band {later.band:.3f}; lowest class in words {later_words(later.shares[-1], later.band)}"
        )
    if overlays.recorded is not None:
        lines.append(f"{RECORDED}: {int(overlays.recorded.sum())} cell(s); {_per_class(overlays.recorded, classes)}")
    if overlays.distant is not None:
        km = km_text(overlays.distant_km)
        count = int(overlays.distant.sum())
        lines.append(f"{DISTANT}: {count} cell(s) beyond {km} km; {_per_class(overlays.distant, classes)}")
    return lines

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease time-split-pair --set A --pair B`` (owner, 2026-12-10): two time-split sets paired seed by seed.

The question it serves: does a run with more layers rank the later records' ground better than the run without them,
on the same test? Per seed both sets hold, **B minus A** for the forest and ``forest_static``: the capture of the test
ground at 1, 2, 5 and 10 % of the ranked cells, their mean, and the share of test sites touched at each budget; then
the forest's capture in each zone (:mod:`landrelease.time_zones`). Each row carries the rule columns of
``repeat_summary.paired``: mean, sd, min, max, how many seeds share the mean's sign, ``|mean|:sd`` and whether the
difference is beyond noise (``|mean| > 2 sd`` and at least N - 1 of the N seeds sharing its sign). The sd is over
seeds, so it is model noise only: both sets have one split.

**What is checked first** (:func:`refusals`); the pair is refused, naming each difference, when the two sets differ
in their cut year, their seeds (as a set), their negatives (variant, strategy, random share, rings), their test
records (the ids with part ``test`` in ``roles.parquet``) or their ranked cells. The ranked cells themselves are not
stored; they are checked by what the sets record of them: their number, the test records and sites with ground left,
and the test ground in km2 (to 1e-9). Printed beside, not refused: whether the training samples are the same points
(``samples.parquet``) and whether ``forest_static`` drops the same columns in both.

A set written before the zone figures were kept per seed (``time_split/2``) has its zones' means only: its zones are
paired by the difference of the means, with no rule columns, and the line says so. The whole ground is paired per seed
in every schema.

What is printed: counts, figures, score and set names. Never a path, an id, a coordinate or a place.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from landrelease import time_metrics as TM
from landrelease import time_split as TS
from landrelease.repeat_summary import _num, _row, paired
from landrelease.sampling import LABEL_COL

#: The schemas a set may have: 2 holds the zones' means only, 3 their figures per seed as well.
SCHEMAS = ("landrelease/time_split/2", TS.SCHEMA)
SCORES = (TM.FOREST, TM.STATIC)
#: What the sets record of their ranked cells; equal in both, or the pair is refused.
CELL_COUNTS = ("ranked_cells", "test_records_with_ground", "test_sites", "test_sites_with_ground")
GROUND_TOLERANCE_KM2 = 1e-9
HEADER = ["mean", "sd", "min", "max", "same sign", "|mean|:sd", "beyond"]


@dataclass(frozen=True)
class TimeSet:
    name: str
    doc: dict[str, Any]
    test_records: frozenset[str]
    samples: pd.DataFrame


def load(path: Path) -> TimeSet:
    """A time-split set from its folder or its ``time_split.json``; refused unless its schema is in :data:`SCHEMAS`."""
    folder = path.parent if path.name == TS.DOCUMENT else path
    doc = json.loads((folder / TS.DOCUMENT).read_text())
    if doc.get("schema") not in SCHEMAS:
        raise ValueError(f"set {folder.name}: schema must be one of {', '.join(SCHEMAS)}")
    roles = pd.read_parquet(folder / TS.PARTS, columns=["record_id", "role"])
    tested = frozenset(roles.loc[roles["role"] == TS.TEST, "record_id"].astype(str))
    samples = pd.read_parquet(folder / TS.SAMPLES, columns=["sample_id", "x", "y", LABEL_COL])
    return TimeSet(folder.name, doc, tested, samples)


def refusals(a: TimeSet, b: TimeSet) -> list[str]:
    """What makes the two sets unpairable, in words; empty when they may be paired."""
    out = []
    if a.doc["cut_year"] != b.doc["cut_year"]:
        out.append(f"cut year {a.doc['cut_year']} and {b.doc['cut_year']}")
    if set(a.doc["seeds"]) != set(b.doc["seeds"]):
        out.append("seeds " + " and ".join(", ".join(map(str, sorted(s.doc["seeds"]))) for s in (a, b)))
    if a.doc["negatives"] != b.doc["negatives"]:
        out.append(f"negatives {a.doc['negatives']['variant']} and {b.doc['negatives']['variant']} (or their settings)")
    if a.test_records != b.test_records:
        out.append(f"test records ({len(a.test_records ^ b.test_records)} in one set only)")
    ca, cb = a.doc["counts"], b.doc["counts"]
    differ = [k for k in CELL_COUNTS if ca[k] != cb[k]]
    if abs(ca["test_ground_km2"] - cb["test_ground_km2"]) > GROUND_TOLERANCE_KM2:
        differ.append("test_ground_km2")
    if differ:
        out.append(f"ranked cells ({', '.join(differ)})")
    return out


def _same_samples(a: TimeSet, b: TimeSet) -> bool:
    x, y = (s.samples.sort_values("sample_id").reset_index(drop=True) for s in (a, b))
    return x.equals(y)


def _rule_row(label: str, differences: Sequence[float]) -> str:
    p = paired(differences)
    beyond = "n.a." if p["beyond_noise"] is None else ("yes" if p["beyond_noise"] else "no")
    ratio = "n.a." if p["ratio"] is None else f"{p['ratio']:.2f}"
    cells = [_num(p["mean"]), _num(p["sd"]), _num(p["min"]), _num(p["max"]), f"{p['same_sign']} of {len(differences)}"]
    return _row(label, [*cells, ratio, beyond])


def _differences(a: dict[str, Any], b: dict[str, Any], seeds: list[str], score: str, key: str) -> list[float]:
    """``b - a`` per seed where both define the figure; ``a`` and ``b`` are ``per_seed`` mappings."""
    values = [(a[s][score][key], b[s][score][key]) for s in seeds]
    return [y - x for x, y in values if x is not None and y is not None]


def _score_lines(a: TimeSet, b: TimeSet, seeds: list[str], title: str) -> list[str]:
    out = []
    for score in SCORES:
        if score not in a.doc["summary"] or score not in b.doc["summary"]:
            out.append(f"score {score}: n.a. (not in both sets)")
            continue
        out += [f"score {score}, {title}", _row("difference", HEADER)]
        per_a, per_b = a.doc["per_seed"], b.doc["per_seed"]
        out += [_rule_row(key, _differences(per_a, per_b, seeds, score, key)) for key in TM.KEYS]
    return out


def _mean_difference(ra: dict[str, Any], rb: dict[str, Any], key: str) -> str:
    x, y = (r["summary"][TM.FOREST][key]["mean"] for r in (ra, rb))
    return _num(None if x is None or y is None else y - x)


def _zone_lines(a: TimeSet, b: TimeSet, seeds: list[str], title: str) -> list[str]:
    zones_a = {row["label"]: row for row in a.doc["zones"]}
    zones_b = {row["label"]: row for row in b.doc["zones"]}
    if list(zones_a) != list(zones_b):
        return ["zones: n.a. (the two sets' zone edges differ)"]
    out = []
    for label, ra in zones_a.items():
        rb = zones_b[label]
        lacking = [s.name for s, r in ((a, ra), (b, rb)) if "per_seed" not in r]
        if lacking:
            means = ", ".join(f"{k} {_mean_difference(ra, rb, k)}" for k in TM.KEYS[:5])
            reason = f"set {' and '.join(lacking)} holds the zone's means only"
            out.append(f"zone {label}: {TM.FOREST}, {title}, the difference of the means only ({reason}): {means}")
            continue
        out += [f"zone {label}: {TM.FOREST}, {title}", _row("  difference", HEADER)]
        rows = [(k, _differences(ra["per_seed"], rb["per_seed"], seeds, TM.FOREST, k)) for k in TM.KEYS[:5]]
        out += [_rule_row(f"  {key}", d) for key, d in rows]
    return out


def pair_lines(a: TimeSet, b: TimeSet) -> list[str]:
    """Every line the command prints for ``b - a``; ``ValueError`` naming each difference that forbids the pair."""
    refused = refusals(a, b)
    if refused:
        raise ValueError(f"sets {a.name} and {b.name} cannot be paired; they differ in: {'; '.join(refused)}")
    seeds = [str(s) for s in a.doc["seeds"]]
    title = f"{b.name} - {a.name}"
    c = a.doc["counts"]
    checked = (
        f"equal in both: cut year, seeds, negatives, test records ({len(a.test_records)}), ranked cells "
        f"({c['ranked_cells']}; test ground {c['test_ground_km2']:.3f} km2)"
    )
    same_static = a.doc["static_dropped"] == b.doc["static_dropped"]
    out = [
        (
            f"time-split pair {title}: cut year {a.doc['cut_year']}; seeds {', '.join(seeds)}; "
            f"negatives {a.doc['negatives']['variant']}"
        ),
        checked,
        (
            f"same training samples: {'yes' if _same_samples(a, b) else 'no'}; forest_static drops the same columns: "
            f"{'yes' if same_static else 'no'}"
        ),
        "per seed, B minus A; the sd over seeds is model noise only (one split in each set)",
    ]
    return out + _score_lines(a, b, seeds, title) + _zone_lines(a, b, seeds, title)


def summary(set_path: Path, pair_path: Path) -> list[str]:
    """``pair - set``: the lines :func:`pair_lines` prints, from the two folders."""
    return pair_lines(load(set_path), load(pair_path))

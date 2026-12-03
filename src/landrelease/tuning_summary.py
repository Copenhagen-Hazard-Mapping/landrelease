# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The pilot's reading of a tuning set (plan section 6.4): counts, spreads and times only, never a path.

Per model: the inner objective's sd across the trials and best - trial 0 (means over the studies when there are
several); the defaults' inner objective under the other inner fold assignments, its sd and range, and whether best -
trial 0 is above twice that sd (if not, the tuning signal on that fold does not rise above the inner split's own
noise); seconds per trial; the sample against the whole inner area (accepted when the difference is below a quarter
of the assignments' sd); the held-out fold, defaults against best; and per study the best values on a bound of their
space (``tuning_spaces.on_bound``), a hint that the range may need widening. Added 2026-12-02 (owner): the inner fold
design in the head line; per model the inner folds scored per trial and those left out without hazard ground (sets
from before the count print none); per study the best values beside trial 0's, hyperparameter values only. Then the
model the inner values choose per (seed, outer fold), and the processes' peak memory with the ``--workers`` it allows.
Memory is in GB of 10^9 bytes, as the peaks; the machine's is printed in GiB beside it, the unit its size is sold in.
Added 2026-12-03 (owner): the inner assignments per trial in the head line; the group cap with each outer fold's
training rows, largest group and share, and the fold holding the largest group (sets from before print "not
recorded"); per model the decision figures (:mod:`landrelease.tuning_decision`), over all pairs and without the pair
inspected in the pilots.
"""

from __future__ import annotations

import json
import os
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from landrelease import repeat_runner as RR
from landrelease import tuning as T
from landrelease import tuning_decision as TD
from landrelease import tuning_runner as TR
from landrelease import tuning_spaces as TS

GB = 1e9
GIB = 2**30
#: Kept for the system and the parent process (owner, 2026-11-25).
RESERVED_GB = 8.0


def _f(value: float | None, sign: bool = False) -> str:
    if value is None:
        return "none"
    return f"{value:+.4f}" if sign else f"{value:.4f}"


value_text = TD.value_text


def _sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _load(set_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    record = json.loads((set_dir / TR.SET_NAME).read_text())
    results = {p.name: json.loads(p.read_text()) for p in sorted((set_dir / TR.RESULTS).glob("*.json"))}
    return record, results


def _study_lines(model: str, studies: list[dict[str, Any]]) -> list[str]:
    values = [[t["value"] for t in s["trials"]] for s in studies]
    gain = statistics.mean(max(v) - v[0] for v in values)
    seconds = statistics.median(t["seconds"] for s in studies for t in s["trials"])
    noun = "study" if len(studies) == 1 else "studies"
    sd = statistics.mean(_sd(v) for v in values)
    lines = [
        (
            f"model {model}: {len(studies)} {noun}, {len(values[0])} trials each; inner objective across trials "
            f"sd {sd:.4f}; best - trial 0 {gain:+.4f}; seconds per trial {seconds:.1f}"
        )
    ]
    spreads = [s["pilot_spread"] for s in studies if s.get("pilot_spread")]
    if spreads:
        sd = statistics.mean(_sd(v) for v in spreads)
        width = statistics.mean(max(v) - min(v) for v in spreads)
        lines.append(
            f"  defaults under {len(spreads[0])} other inner assignments: sd {sd:.4f}, range {width:.4f}; "
            f"best - trial 0 above twice that sd: {'yes' if gain > 2 * sd else 'no'}"
        )
    return lines + _fold_lines(studies)


def _fold_lines(studies: list[dict[str, Any]]) -> list[str]:
    trials = [t for s in studies for t in s["trials"] if "n_inner_folds_without_ground" in t]
    if not trials:
        return []
    scored = [t["n_inner_folds"] for t in trials]
    empty = max(t["n_inner_folds_without_ground"] for t in trials)
    return [
        f"  inner folds per trial: scored {min(scored)}-{max(scored)}; left out without hazard ground: up to {empty}"
    ]


def _full_line(full: dict[str, Any], study: dict[str, Any]) -> str:
    difference = full["subsample"] - full["full"]
    spread = study.get("pilot_spread") or []
    limit = 0.25 * _sd(spread) if len(spread) > 1 else None
    accepted = "unknown" if limit is None else ("yes" if abs(difference) < limit else "no")
    return (
        f"  subsample against the full inner area, defaults: {_f(full['subsample'])} against {_f(full['full'])}, "
        f"difference {difference:+.4f}; a quarter of the assignments' sd {_f(limit)}: accepted {accepted}"
    )


def _outer_lines(studies: list[dict[str, Any]]) -> list[str]:
    lines = []
    for s in studies:
        d, b = s["outer"]["defaults"], s["outer"]["best"]
        gain = None if d["objective"] is None or b["objective"] is None else b["objective"] - d["objective"]
        lines.append(
            f"  held-out fold {s['fold']}, seed {s['seed']}: capture defaults {_f(d['objective'])}, best "
            f"{_f(b['objective'])}, best - defaults {_f(gain, True)}; PR AUC {_f(d['pr_auc'])} -> {_f(b['pr_auc'])}; "
            f"PoD {_f(d['pod'])} -> {_f(b['pod'])}, false-alarm rate {_f(d['far_rate'])} -> {_f(b['far_rate'])}"
        )
    return lines


def _bound_lines(model: str, studies: list[dict[str, Any]]) -> list[str]:
    lines = []
    for s in studies:
        flagged = TS.on_bound(model, s["best"]["values"])
        text = ", ".join(f"{name} {side} ({bound:g})" for name, side, bound in flagged) or "none"
        lines.append(f"  best on a bound of its space, held-out fold {s['fold']}, seed {s['seed']}: {text}")
    return lines


def _parameter_lines(studies: list[dict[str, Any]]) -> list[str]:
    lines = []
    for s in studies:
        zero, best = s["trials"][0]["values"], s["best"]["values"]
        pairs = ", ".join(f"{k} {value_text(zero[k])} -> {value_text(best.get(k))}" for k in zero)
        lines.append(f"  trial 0 -> best, held-out fold {s['fold']}, seed {s['seed']}: {pairs}")
    return lines


def _cap_lines(share: float, cap: dict[str, Any] | None) -> list[str]:
    head = f"group cap {share:g} of the outer training rows: "
    if not cap:
        return [f"{head}shares not recorded", "largest group (by rows): not recorded"]
    lines = [
        f"{head}outer fold {f['fold']} {f['largest_group_rows']} of {f['training_rows']} rows ({f['share']:.4f})"
        for f in cap["folds"]
    ]
    return [*lines, f"largest group (by rows) in outer fold {cap['largest_group_fold']}"]


def _choice_line(studies: list[dict[str, Any]]) -> str:
    by_pair: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for s in studies:
        by_pair.setdefault((s["seed"], s["fold"]), []).append(s)
    chosen = Counter(T.choose(group) for group in by_pair.values() if len(group) > 1)
    counts = ", ".join(f"{model} {n}" for model, n in sorted(chosen.items())) or "one model only"
    return f"chosen by the inner values, per (seed, outer fold): {counts}"


def _memory_lines(tasks: list[dict[str, Any]]) -> list[str]:
    if not tasks:
        return ["peak memory: no process ran in the last call"]
    lines = RR.peak_lines(tasks)
    largest = max((t["peak_bytes"] for t in tasks if t["task"] == "study"), default=0)
    try:
        machine = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):  # pragma: no cover - a platform without these names
        return lines
    if largest:
        workers = min(os.cpu_count() or 1, int((machine / GB - RESERVED_GB) / (largest / GB)))
        lines.append(
            f"--workers for studies at {machine / GB:.1f} GB ({machine / GIB:.1f} GiB; GB = 10^9 bytes, as the peaks), "
            f"{RESERVED_GB:.0f} GB kept: {max(workers, 1)}"
        )
    return lines


def pilot_lines(set_dir: Path) -> list[str]:
    """The summary of a tuning set, pilot or not."""
    record, results = _load(set_dir)
    request = record["request"]
    studies = [r for name, r in results.items() if name.startswith("study_")]
    known = TR.RECORD_DEFAULTS | request
    repeats = int(known["inner_repeats"])
    assignments = f"{repeats} inner assignment{'s' if repeats > 1 else ''} per trial"
    lines = [
        (
            f"tuning set: {len(studies)} stud(ies) of {len(request['models'])} model(s); inner folds: "
            f"{known['inner']}, {assignments}; complete {'yes' if record['complete'] else 'no'}"
        ),
        *_cap_lines(known["max_group_share"], record.get("group_cap")),
    ]
    largest = (record.get("group_cap") or {}).get("largest_group_fold")
    for model in request["models"]:
        own = sorted((s for s in studies if s["model"] == model), key=lambda s: (s["seed"], s["fold"]))
        if not own:
            lines.append(f"model {model}: no finished study")
            continue
        lines += _study_lines(model, own)
        fulls = [r for name, r in results.items() if name == TR.full_name(own[0]["seed"], own[0]["fold"], model)]
        lines += [_full_line(fulls[0], own[0])] if fulls else []
        lines += _outer_lines(own)
        lines += _bound_lines(model, own)
        lines += _parameter_lines(own)
        lines += TD.set_lines(model, own, largest)
    return [*lines, _choice_line(studies), *_memory_lines(record["tasks"])]

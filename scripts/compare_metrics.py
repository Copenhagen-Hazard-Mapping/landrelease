# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Compare two runs' JSON artefacts number by number: counts exactly, floats as far as the artefacts hold them.

Built for one check: a run with a pinned copy of a config must give the reference run's metrics. The rule is the
owner's (2026-11-23, 2026-11-24), and nothing here is a parameter:

* integers, booleans, text, fold assignments and the structure equal **exactly**;
* the artefacts hold **6 decimals** (``artefacts.ARTEFACT_DECIMALS``). Two floats equal to 12 decimals are equal. Two
  that differ by at most **one unit in the sixth decimal** are a *rounding difference*: counted, listed, and no
  failure - two runs of the same settings are not bit-identical (a random forest's probabilities have differed by
  up to 3.3e-16), and that can move a value across a rounding boundary. **Anything larger fails.**
* keys only in ``b`` fail, except those of :data:`EXPECTED_ONLY_IN_B` - ``params`` and ``library_versions``, which
  artefacts written before this phase lack. They are printed as expected. Where both sides hold them they are
  compared like everything else; a key only in ``a`` always fails.
* **the random forest only** (owner, 2026-11-24): on all cores it sums its trees' probabilities in thread order, so
  two runs differ by about 2e-16, which moves exact ties and with them ROC AUC. A float under
  ``models.random_forest`` that differs by more than one unit but at most :data:`THREAD_ORDER_BOUND` is a
  *thread-order difference*: counted with its maximum, listed, no failure.
* **the forest's scores, wherever stored** (owner, 2026-11-24): a cell or sample whose score moves across a
  threshold moves a count. The counts the forest's scores decide - :data:`FOREST_COUNTS` under
  ``models.random_forest``, and in an areal file whose ``model`` is ``random_forest`` on both sides
  :data:`AREAL_FOREST_COUNTS` - may differ by at most 1 or :data:`COUNT_SHARE` of the larger count, whichever is
  more; that areal file's :data:`AREAL_FOREST_FLOATS` get the float bound above. Both are listed and counted and
  do not fail; ``counts equal`` then says ``no``. Counts the scores do not decide (folds, groups, polygons, cells,
  the inputs), the header and every other model keep the strict rule, and anything beyond a bound fails.

**The score check** (owner, 2026-11-24): ``--config-a A --config-b B`` reads every path from two run configs and
first compares the runs' per-row scores (:mod:`landrelease.score_check`: ``oof_predictions``, ``final_surface``,
``oof_surface``; the forest within 1e-12, every other model bit-identical, rows matched by key). A failed score check
fails the comparison. Then it compares ``metrics``, ``oof_metrics``, ``areal_metrics`` and the fold assignment. Where
every score file a JSON artefact is computed from held, the forest-derived values in it that lie beyond the bounds
are *explained by the score check*: listed and counted, whatever their size, not failing. Values the scores do not
decide (parameters, impurity importance, folds, groups, polygons, cells, inputs) gain nothing. Where a score file is
missing on a side or lacks a column, the output says so and the artefacts computed from it keep the bounds above.

* **a forest ranking** (owner, 2026-11-25): a ``ranking`` list under ``models.random_forest`` whose features are the
  same set on both sides, each named once, is compared by feature name, not by position. Each feature's entry then
  gets the rules above; a feature at another rank is listed as a *rank-order difference* and does not fail. Ties
  (``0.0`` against ``-0.0``, or values equal at 6 decimals) can be ordered either way. A different feature set,
  a duplicated feature and every other model's ranking compare by position.
* **recorded input paths** (owner, 2026-11-25; score check only): where this artefact's score check held and both
  sides' top-level ``input_digests`` are equal, two differing ``resolved_inputs.<key>`` paths are listed and do not
  fail when :mod:`landrelease.input_paths` names them *another notation*, or *the same name in another directory* -
  the latter only when ``final_surface`` and ``oof_surface`` of the same comparison both held too, because only
  predict reads the input layers. Another file name, ``None`` against a path, or a key on one side fails; so does
  every input path without the score check (``--a``/``--b``).

**A legacy repeat** (owner, 2026-11-26): ``--config-a A --repeat-b R`` compares run A with a legacy repeat's folder
(``oof_predictions``, ``oof_surface``, ``oof_metrics``, the fold assignment) under every rule above, the score check
first; the files a repeat does not write are named once and not compared. A thread parameter
(``repeats.THREAD_PATHS``) that differs is listed as *set by repeat* and does not fail: a repeat runs every model on
one thread. Every other parameter stays strict.

``run_id`` and ``created_utc`` identify a run rather than describe its result and are ignored wherever they occur.
The top-level ``landrelease_version``, when both sides hold it as text and they differ, is printed on the pair's
first line with both values and does not fail (owner, 2026-11-24); its absence on one side, or a non-text value,
is compared like any key. No other key gets this treatment.

``--a A1 --b B1 [--a A2 --b B2 ...]`` compares each pair. Per pair it prints whether counts, text and structure
(keys on one side, list lengths, booleans, text, a number against another type) and floats are equal, the count of
rounding differences, the largest float difference and where it arises, and each difference by its key path
(``models.rf.cv.mean.far``) - numbers only; differing text is reported as differing, not printed. A pair lists
:data:`SHOWN` failures and :data:`SHOWN` notes; a longer list is cut and followed by its count per top-level key,
and ``--all`` lists everything (owner, 2026-11-25). Exit 0 when every pair is equal under the rule, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from landrelease import input_paths as IP
from landrelease import score_check as SC
from landrelease.artefacts import ARTEFACT_DECIMALS
from landrelease.config import load_config
from landrelease.repeats import THREAD_PATHS, comparison_paths

#: Floats equal when rounded to this many decimals are equal.
DECIMALS = 12
#: One unit in the last decimal the artefacts hold: the largest difference counted as rounding.
ROUNDING_UNIT = 10.0**-ARTEFACT_DECIMALS
IGNORED = frozenset({"run_id", "created_utc"})
#: The one top-level key whose differing text is shown, not failed.
VERSION_KEY = "landrelease_version"
#: Where the thread-order rule applies, and its bound.
THREAD_ORDER_PREFIX = "models.random_forest."
THREAD_ORDER_BOUND = 1e-4
#: Counts decided by the random forest's scores (``[]`` stands for any list index).
FOREST_COUNTS = frozenset(
    f"models.random_forest.{path}"
    for path in (
        *(f"cv.confusion_matrix_total.{c}" for c in ("tp", "fp", "tn", "fn")),
        *(f"cv.folds[].confusion_matrix.{c}" for c in ("tp", "fp", "tn", "fn")),
        "curve.n_flagged[]",
        "table[].n_flagged",
        "table[].polygon_pod.n_detected",
        "table[].mixed_excluded.polygon_pod.n_detected",
    )
)
#: An areal file is the forest's when both sides name it as their ``model``; then these values are its scores'.
AREAL_SCHEMA_PREFIX = "landrelease/areal_metrics/"
AREAL_FOREST_COUNTS = frozenset({"n_flagged", "n_flagged_hit", "n_flagged_partial_overlap", "polygon_pod.n_detected"})
AREAL_FOREST_FLOATS = frozenset(
    {
        "far_per_km2",
        "flagged_area_km2",
        "hazard_area_flagged_share",
        "polygon_overlap_iou",
        "polygon_pod.value",
        "unflagged_area_share",
    }
)
#: A forest count may differ by at most 1 or this share of the larger count.
COUNT_SHARE = 1e-4
FOREST = "random_forest"
#: Key paths (``*`` is one key) that may be only in ``b``: records added in this phase.
EXPECTED_ONLY_IN_B = ("library_versions", "models.*.params")
#: How many differences a pair lists before it says how many more there are.
SHOWN = 20


@dataclass
class Differences:
    only_a: list[str] = field(default_factory=list)
    only_b: list[str] = field(default_factory=list)
    expected_b: list[str] = field(default_factory=list)
    #: ``(path, detail)``: numbers that differ under the strict rule, and every other differing value.
    exact: list[tuple[str, str]] = field(default_factory=list)
    text: list[tuple[str, str]] = field(default_factory=list)
    floats: list[tuple[str, float]] = field(default_factory=list)
    rounding: list[tuple[str, float]] = field(default_factory=list)
    thread_order: list[tuple[str, float]] = field(default_factory=list)
    forest_counts: list[tuple[str, int, int]] = field(default_factory=list)
    largest: tuple[float, str] = (0.0, "")
    versions: tuple[str, str] | None = None
    explained_floats: list[tuple[str, float]] = field(default_factory=list)
    explained_counts: list[tuple[str, int, int]] = field(default_factory=list)
    #: The forest-derived key paths of this pair (index-free), beyond the ``models.random_forest`` floats.
    counts_scope: frozenset[str] = FOREST_COUNTS
    floats_scope: frozenset[str] = frozenset()
    #: ``None`` without a score check; ``"held"`` when every source of this artefact held; ``"bounds"`` otherwise.
    basis: str | None = None
    #: The input-path cases accepted in this pair, and the paths that met one: ``(path, form a, form b)``.
    inputs: frozenset[str] = frozenset()
    input_notation: list[tuple[str, str, str]] = field(default_factory=list)
    input_other_directory: list[tuple[str, str, str]] = field(default_factory=list)
    #: ``(path in a, rank in b)`` of every forest ranking entry whose feature sits at another rank in ``b``.
    rank_order: list[tuple[str, int]] = field(default_factory=list)
    #: The thread parameters a repeat sets (``--repeat-b`` only), and those that differ.
    thread_params: frozenset[str] = frozenset()
    set_by_repeat: list[str] = field(default_factory=list)

    @property
    def counts_equal(self) -> bool:
        return not (self.exact or self.forest_counts or self.explained_counts)

    @property
    def text_equal(self) -> bool:
        listed = self.input_notation or self.input_other_directory or self.rank_order
        return not (self.only_a or self.only_b or self.text or listed)

    @property
    def explained(self) -> int:
        return len(self.explained_floats) + len(self.explained_counts)

    @property
    def equal(self) -> bool:
        return not (self.only_a or self.only_b or self.exact or self.text or self.floats)


def compare_documents(
    a: Any,
    b: Any,
    basis: str | None = None,
    inputs: frozenset[str] = frozenset(),
    thread_params: frozenset[str] = frozenset(),
) -> Differences:
    """Two whole artefacts: :func:`compare` with the forest's scope widened when both are its areal file.

    ``inputs`` are the input-path cases the score check allows; they apply only where this artefact's check held and
    both sides carry equal ``input_digests``. ``thread_params`` are the key paths a repeat sets.
    """
    digests_equal = isinstance(a, dict) and isinstance(b, dict) and "input_digests" in a
    digests_equal = digests_equal and a.get("input_digests") == b.get("input_digests")
    accepted = inputs if basis == "held" and digests_equal else frozenset()
    found = Differences(basis=basis, inputs=accepted, thread_params=thread_params)
    if _forest_areal(a) and _forest_areal(b):
        found.counts_scope = FOREST_COUNTS | AREAL_FOREST_COUNTS
        found.floats_scope = AREAL_FOREST_FLOATS
    return compare(a, b, found=found)


def _forest_areal(doc: Any) -> bool:
    return (
        isinstance(doc, dict)
        and str(doc.get("schema", "")).startswith(AREAL_SCHEMA_PREFIX)
        and doc.get("model") == FOREST
    )


def _index_free(path: str) -> str:
    return re.sub(r"\[\d+\]", "[]", path)


def compare(a: Any, b: Any, where: str = "", found: Differences | None = None) -> Differences:
    """Walk two JSON values together, collecting every difference under the module's rule."""
    found = Differences() if found is None else found
    if isinstance(a, dict) and isinstance(b, dict):
        _compare_dicts(a, b, where, found)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        _compare_lists(a, b, where, found)
    elif where in found.thread_params and (type(a) is not type(b) or a != b):
        found.set_by_repeat.append(where)
    elif _is_float_pair(a, b):
        _compare_floats(float(a), float(b), where, found)
    elif _is_count_pair(a, b) and a != b and _index_free(where) in found.counts_scope:
        _compare_forest_count(a, b, where, found)
    elif _is_count_pair(a, b) and a != b:
        found.exact.append((where, f": {a!r} against {b!r}"))
    elif (type(a) is not type(b) or a != b) and not _accepted_input(a, b, where, found):
        found.text.append((where, _text_detail(a, b)))
    return found


def _compare_lists(a: list, b: list, where: str, found: Differences) -> None:
    rank_in_b = _forest_ranks(a, b, where)
    for i, x in enumerate(a):
        j = i if rank_in_b is None else rank_in_b[x["feature"]]
        if j != i:
            found.rank_order.append((f"{where}[{i}]", j))
        compare(x, b[j], f"{where}[{i}]", found)


def _forest_ranks(a: list, b: list, where: str) -> dict[str, int] | None:
    """Each feature's rank in ``b``, when ``a`` and ``b`` are a forest ranking of one feature set; else ``None``."""
    if not (where.startswith(THREAD_ORDER_PREFIX) and where.endswith(".ranking")):
        return None
    names = [[e.get("feature") if isinstance(e, dict) else None for e in side] for side in (a, b)]
    if not all(isinstance(n, str) for side in names for n in side):
        return None
    if len(set(names[0])) != len(a) or set(names[0]) != set(names[1]):
        return None
    return {name: rank for rank, name in enumerate(names[1])}


def _accepted_input(a: Any, b: Any, where: str, found: Differences) -> bool:
    """Two differing recorded input paths of a case this pair allows (:mod:`landrelease.input_paths`): listed."""
    case = IP.accepted(a, b, where, found.inputs)
    if case is None:
        return False
    listed = found.input_notation if case == IP.NOTATION else found.input_other_directory
    listed.append((where, IP.form(a), IP.form(b)))
    return True


def _compare_dicts(a: dict, b: dict, where: str, found: Differences) -> None:
    for key in sorted(set(a) | set(b)):
        if key in IGNORED:
            continue
        path = f"{where}.{key}" if where else str(key)
        if path == VERSION_KEY and _differing_texts(a.get(key), b.get(key)):
            found.versions = (a[key], b[key])
        elif key not in b:
            found.only_a.append(path)
        elif key not in a:
            expected = any(_matches(path, pattern) for pattern in EXPECTED_ONLY_IN_B)
            (found.expected_b if expected else found.only_b).append(path)
        else:
            compare(a[key], b[key], path, found)


def _differing_texts(a: Any, b: Any) -> bool:
    return isinstance(a, str) and isinstance(b, str) and a != b


def _matches(path: str, pattern: str) -> bool:
    """``path`` matches ``pattern`` part by part; ``*`` stands for one key, never for a dot."""
    parts, wanted = path.split("."), pattern.split(".")
    return len(parts) == len(wanted) and all(fnmatchcase(p, w) for p, w in zip(parts, wanted, strict=True))


def _is_float_pair(a: Any, b: Any) -> bool:
    """Two numbers, at least one a float; a boolean is not a number here, and two integers compare exactly."""
    numbers = [isinstance(v, int | float) and not isinstance(v, bool) for v in (a, b)]
    return all(numbers) and (isinstance(a, float) or isinstance(b, float))


def _is_count_pair(a: Any, b: Any) -> bool:
    return all(isinstance(v, int) and not isinstance(v, bool) for v in (a, b))


def _compare_forest_count(a: int, b: int, where: str, found: Differences) -> None:
    if abs(a - b) <= max(1.0, COUNT_SHARE * max(abs(a), abs(b))):
        found.forest_counts.append((where, a, b))
    elif found.basis == "held":
        found.explained_counts.append((where, a, b))
    else:
        found.exact.append((where, f": {a!r} against {b!r}"))


def _forest_float(where: str, found: Differences) -> bool:
    return where.startswith(THREAD_ORDER_PREFIX) or _index_free(where) in found.floats_scope


#: Under the forest's prefix, what its scores do not decide: a held score check explains none of it.
#: Permutation importance (``cv.importance``) scores permuted rows, not the stored ones (owner, 2026-11-25).
NOT_FROM_SCORES = tuple(f"{THREAD_ORDER_PREFIX}{key}." for key in ("params", "impurity_importance", "cv.importance"))


def _score_derived(where: str, found: Differences) -> bool:
    under_prefix = where.startswith(THREAD_ORDER_PREFIX) and not where.startswith(NOT_FROM_SCORES)
    return under_prefix or _index_free(where) in found.floats_scope


def _compare_floats(a: float, b: float, where: str, found: Differences) -> None:
    difference = abs(a - b)
    if difference > found.largest[0]:
        found.largest = (difference, where)
    if round(a, DECIMALS) == round(b, DECIMALS):
        return
    # Rounded to 12 decimals so that 0.123457 - 0.123456 (1.00000000003e-06 in binary) is one unit, as written.
    if round(difference, DECIMALS) <= ROUNDING_UNIT:
        found.rounding.append((where, difference))
    elif _forest_float(where, found) and round(difference, DECIMALS) <= THREAD_ORDER_BOUND:
        found.thread_order.append((where, difference))
    elif found.basis == "held" and _score_derived(where, found):
        found.explained_floats.append((where, difference))
    else:
        found.floats.append((where, difference))


def _text_detail(a: Any, b: Any) -> str:
    if isinstance(a, list) and isinstance(b, list):
        return f": {len(a)} against {len(b)} item(s)"
    return ": differs"


def report(number: int, found: Differences, shown: int | None = SHOWN) -> list[str]:
    """The printed lines of one pair; ``shown=None`` lists every failure and note."""
    yes = {True: "yes", False: "no"}
    largest, at = found.largest
    version = ""
    if found.versions is not None:
        version = f"{VERSION_KEY} differs: {found.versions[0]} against {found.versions[1]}; "
    head = (
        f"pair {number}: {version}artefacts hold {ARTEFACT_DECIMALS} decimals; "
        f"counts equal: {yes[found.counts_equal]}; text and structure equal: {yes[found.text_equal]}; "
        f"floats equal beyond rounding: {yes[not found.floats]}; "
        f"rounding differences: {len(found.rounding)} (at most one unit in decimal {ARTEFACT_DECIMALS}); "
        f"random-forest thread-order differences (at most {THREAD_ORDER_BOUND:g}): {len(found.thread_order)}, "
        f"largest {max((d for _, d in found.thread_order), default=0.0):.3g}; "
        f"random-forest count differences (at most 1 or {100 * COUNT_SHARE:g} % of the count): "
        f"{len(found.forest_counts)}, largest {max((abs(x - y) for _, x, y in found.forest_counts), default=0)}; "
        f"{_basis_text(found)}input notation differences: {len(found.input_notation)}; "
        f"same name, other directory: {len(found.input_other_directory)}; "
        f"random-forest rank-order differences: {len(found.rank_order)}; "
        f"{f'thread parameters set by repeat: {len(found.set_by_repeat)}; ' if found.thread_params else ''}"
        f"largest float difference: {largest:.3g}"
        f"{f' at {at}' if at else ''}; equal: {yes[found.equal]}"
    )
    failures = (
        [(p, f"  only in a: {p}") for p in found.only_a]
        + [(p, f"  only in b: {p}") for p in found.only_b]
        + [(p, f"  differs: {p}{detail}") for p, detail in (*found.exact, *found.text)]
        + [(p, f"  float differs: {p} by {d:.3g}") for p, d in found.floats]
    )
    notes = (
        [(p, f"  expected, only in b: {p}") for p in found.expected_b]
        + [(p, f"  thread-order difference: {p} by {d:.3g}") for p, d in found.thread_order]
        + [(p, f"  thread-order count difference: {p}: {x} against {y}") for p, x, y in found.forest_counts]
        + [(p, f"  rounding difference: {p} by {d:.3g}") for p, d in found.rounding]
        + [(p, f"  explained by the score check: {p} by {d:.3g}") for p, d in found.explained_floats]
        + [(p, f"  explained by the score check: {p}: {x} against {y}") for p, x, y in found.explained_counts]
        + [(p, f"  input notation: {p}: a {x}, b {y}") for p, x, y in found.input_notation]
        + [(p, f"  same name, other directory: {p}: a {x}, b {y}") for p, x, y in found.input_other_directory]
        + [(p, f"  rank order differs: {p}: a's feature at rank {j} in b") for p, j in found.rank_order]
        + [(p, f"  set by repeat: {p}") for p in found.set_by_repeat]
    )
    return [
        head,
        *_listed(failures, shown, "more difference(s)", "differences"),
        *_listed(notes, shown, "more expected key(s) or rounding difference(s)", "notes"),
    ]


def _listed(entries: list[tuple[str, str]], shown: int | None, more: str, what: str) -> list[str]:
    """The first ``shown`` lines; a cut list ends with how many more and the count per top-level key."""
    if shown is None or len(entries) <= shown:
        return [line for _, line in entries]
    per_key = Counter(re.split(r"[.\[]", path, maxsplit=1)[0] for path, _ in entries)
    counts = ", ".join(f"{key} {n}" for key, n in sorted(per_key.items()))
    return [
        *(line for _, line in entries[:shown]),
        f"  ... and {len(entries) - shown} {more}",
        f"  {what} by top-level key: {counts}",
    ]


def _basis_text(found: Differences) -> str:
    if found.basis == "held":
        return f"score check held, forest differences beyond the bounds: {found.explained}; "
    if found.basis == "bounds":
        return "score check not applied, the bounds apply; "
    return ""


def run_paths(config: Path) -> dict[str, Path]:
    """Every file the comparison reads, by its path key, from a run's config."""
    cfg = load_config(config)
    paths = {name: cfg.path(name) for name in (*SC.FILES, *SC.SOURCES)}
    return paths | {"fold_assignment": cfg.path("models") / "folds" / "assignment.json"}


def compare_runs(
    paths_a: dict[str, Path],
    paths_b: dict[str, Path],
    shown: int | None = SHOWN,
    thread_params: frozenset[str] = frozenset(),
) -> int:
    """The score check, then every JSON pair; only the files ``paths_b`` names are compared."""
    if set(paths_b) != set(paths_a):
        absent = ", ".join(sorted(set(paths_a) - set(paths_b)))
        print(f"compared with a repeat: {', '.join(paths_b)}; a repeat writes no {absent}")
    results = {name: SC.check_file(name, paths_a[name], paths_b[name]) for name in SC.FILES if name in paths_b}
    for result in results.values():
        for line in SC.lines(result):
            print(line)
    all_equal = all(result.held or not result.compared for result in results.values())
    surfaces_held = all(name in results and results[name].held for name in ("final_surface", "oof_surface"))
    inputs = frozenset({IP.NOTATION, IP.OTHER_DIRECTORY} if surfaces_held else {IP.NOTATION})
    labels = [key for key in (*SC.SOURCES, "fold_assignment") if key in paths_b]
    for number, label in enumerate(labels, start=1):
        reason = SC.fallback(label, results) if label in SC.SOURCES else None
        basis = None if label not in SC.SOURCES else ("bounds" if reason else "held")
        paths = (paths_a[label], paths_b[label])
        check = (basis, reason, inputs, thread_params)
        all_equal = _compare_pair(number, label, paths, check, shown) and all_equal
    return 0 if all_equal else 1


def _compare_pair(
    number: int,
    label: str,
    paths: tuple[Path, Path],
    check: tuple[str | None, str | None, frozenset[str], frozenset[str]],
    shown: int | None,
) -> bool:
    basis, reason, inputs, thread_params = check
    missing = [side for side, path in zip("ab", paths, strict=True) if not path.is_file()]
    if missing:
        print(f"pair {number}: {label} missing in {' and '.join(missing)}; equal: no")
        return False
    docs = [json.loads(path.read_text()) for path in paths]
    found = compare_documents(*docs, basis=basis, inputs=inputs, thread_params=thread_params)
    for line in report(number, found, shown):
        print(line)
    if basis == "bounds":
        print(f"  {label}: score check not applied ({reason}): the bounds apply")
    return found.equal


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", action="append", type=Path, help="reference artefact (repeatable)")
    parser.add_argument("--b", action="append", type=Path, help="artefact compared with it")
    parser.add_argument("--config-a", type=Path, help="reference run's config: the score check and every artefact")
    parser.add_argument("--config-b", type=Path, help="config of the run compared with it")
    parser.add_argument("--repeat-b", type=Path, help="a legacy repeat's folder, compared with --config-a's run")
    parser.add_argument("--all", action="store_true", help=f"list every difference, not the first {SHOWN}")
    args = parser.parse_args(argv)
    shown = None if args.all else SHOWN
    if args.config_a or args.config_b or args.repeat_b:
        if not args.config_a or (args.config_b is None) == (args.repeat_b is None) or args.a or args.b:
            parser.error("give --config-a with one of --config-b and --repeat-b, and no --a or --b")
        if args.repeat_b is None:
            return compare_runs(run_paths(args.config_a), run_paths(args.config_b), shown=shown)
        return compare_runs(run_paths(args.config_a), comparison_paths(args.repeat_b), shown, THREAD_PATHS)
    if not args.a or not args.b or len(args.a) != len(args.b):
        parser.error("give one --b for every --a")
    all_equal = True
    for number, (a, b) in enumerate(zip(args.a, args.b, strict=True), start=1):
        found = compare_documents(json.loads(a.read_text()), json.loads(b.read_text()))
        all_equal = all_equal and found.equal
        for line in report(number, found, shown):
            print(line)
    return 0 if all_equal else 1


if __name__ == "__main__":
    sys.exit(main())

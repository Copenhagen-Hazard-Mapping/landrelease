# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The decision figures of a tuning set, per model (plan sections 6.0, 6.7 and 6.8; owner, 2026-12-03).

- **Paired difference** tuned - defaults in held-out capture (the mean of the four budgets), per outer fold, the
  fold's seeds averaged first; its mean and sd across the folds, the folds sharing the mean's sign, and the rule:
  |mean| > 2 sd, at least N - 1 of N folds sharing the sign, |mean| >= 0.01 (:data:`FLOOR`), with its direction.
- **The worst fold** (the smallest difference) and the mean without the outer fold holding the largest group.
- **Held-out capture** of the defaults and of the tuned model, the mean over folds of the fold means over seeds.
- **The median of the best values** over the studies: an integer parameter the median rounded, a float the median, a
  categorical the most frequent value, a tie going to the earlier choice of its space (plan 6.7).
- Every figure twice when the set holds the pair :data:`INSPECTED_PAIR`: over all pairs, and without it, because that
  pair was inspected in three pilots before the design was fixed (owner, 2026-12-03).
"""

from __future__ import annotations

import dataclasses
import statistics
from collections import Counter
from typing import Any

from optuna.distributions import CategoricalDistribution, IntDistribution

from landrelease import tuning_spaces as TS

#: The rule's floor: one point of capture (plan 6.8, owner 2026-11-23).
FLOOR = 0.01
#: (seed, outer fold) seen in three pilots before the design was fixed (owner, 2026-12-03).
INSPECTED_PAIR = (42, 0)


@dataclasses.dataclass(frozen=True)
class Rule:
    mean: float
    sd: float | None
    n: int
    sharing: int
    verdict: str


def _f(value: float | None, sign: bool = True) -> str:
    if value is None:
        return "none"
    return f"{value:+.4f}" if sign else f"{value:.4f}"


def _usable(studies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in studies if None not in (s["outer"]["defaults"]["objective"], s["outer"]["best"]["objective"])]


def _by_fold(studies: list[dict[str, Any]], side: str) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for s in sorted(_usable(studies), key=lambda s: (s["fold"], s["seed"])):
        out.setdefault(int(s["fold"]), []).append(s["outer"][side]["objective"])
    return out


def fold_differences(studies: list[dict[str, Any]]) -> dict[int, tuple[float, int]]:
    """Per outer fold: tuned - defaults in held-out capture, averaged over the fold's seeds, and the seed count."""
    tuned, defaults = _by_fold(studies, "best"), _by_fold(studies, "defaults")
    return {
        f: (statistics.mean(b - d for b, d in zip(tuned[f], defaults[f], strict=True)), len(tuned[f]))
        for f in sorted(tuned)
    }


def rule(differences: list[float]) -> Rule:
    """The rule over the per-fold differences: |mean| > 2 sd, N - 1 of N sharing the sign, |mean| >= the floor."""
    mean, n = statistics.mean(differences), len(differences)
    sharing = sum(1 for d in differences if d * mean > 0)
    if n < 2:
        return Rule(mean, None, n, sharing, "needs at least 2 outer folds")
    sd = statistics.stdev(differences)
    passes = abs(mean) > 2 * sd and sharing >= n - 1 and abs(mean) >= FLOOR
    verdict = "no" if not passes else ("yes, tuned better" if mean > 0 else "yes, tuned worse")
    return Rule(mean, sd, n, sharing, verdict)


def _most_frequent(values: list[Any], choices: list[Any]) -> Any:
    counts = Counter(choices.index(v) for v in values)
    top = max(counts.values())
    return choices[min(i for i, c in counts.items() if c == top)]


def median_values(rows: list[dict[str, Any]], kinds: dict[str, Any]) -> dict[str, Any]:
    """Per parameter: ``"int"`` the median rounded, ``"float"`` the median, a list of choices the most frequent."""
    out = {}
    for name, kind in kinds.items():
        values = [r[name] for r in rows]
        if kind == "int":
            out[name] = round(statistics.median(values))
        elif kind == "float":
            out[name] = float(statistics.median(values))
        else:
            out[name] = _most_frequent(values, list(kind))
    return out


def _kind(distribution: Any) -> Any:
    if isinstance(distribution, CategoricalDistribution):
        return list(distribution.choices)
    return "int" if isinstance(distribution, IntDistribution) else "float"


def study_median(model: str, studies: list[dict[str, Any]]) -> dict[str, Any]:
    """The median of the studies' best values, by the type of each parameter in ``model``'s search space; a parameter
    missing from a study's values is left out."""
    rows = [s["best"]["values"] for s in studies]
    kinds = {name: _kind(d) for name, d in TS.DISTRIBUTIONS[model].items() if all(name in r for r in rows)}
    return median_values(rows, kinds)


def _capture_mean(studies: list[dict[str, Any]], side: str) -> float:
    """The mean over outer folds of each fold's mean over seeds of ``side``'s held-out capture."""
    return statistics.mean(statistics.mean(v) for v in _by_fold(studies, side).values())


def _without_line(differences: dict[int, tuple[float, int]], largest_group_fold: int | None) -> str:
    if largest_group_fold is None:
        return "mean without the fold holding the largest group: not recorded"
    if largest_group_fold not in differences:
        return f"outer fold {largest_group_fold} holds the largest group and is not in this set"
    rest = [d for f, (d, _) in differences.items() if f != largest_group_fold]
    mean = statistics.mean(rest) if rest else None
    return f"mean without outer fold {largest_group_fold} (holds the largest group): {_f(mean)}"


def decision_lines(model: str, studies: list[dict[str, Any]], largest_group_fold: int | None, label: str) -> list[str]:
    """The decision figures of ``studies``, each line headed ``  decision, <label>: ``."""
    head = f"  decision, {label}: "
    differences = fold_differences(studies)
    if not differences:
        return [f"{head}no study with a held-out capture"]
    r = rule([d for d, _ in differences.values()])
    worst = min(differences, key=lambda f: differences[f][0])
    per_fold = ", ".join(f"fold {f} {_f(d)} ({n} seed{'s' if n > 1 else ''})" for f, (d, n) in differences.items())
    means = {side: _capture_mean(studies, side) for side in ("defaults", "best")}
    sd = "none" if r.sd is None else _f(r.sd, False)
    median = ", ".join(f"{k} {value_text(v)}" for k, v in study_median(model, studies).items()) or "none"
    return [
        f"{head}paired difference tuned - defaults in held-out capture, seeds averaged first: {per_fold}",
        (
            f"{head}mean {_f(r.mean)}, sd {sd} over {r.n} folds; folds "
            f"sharing its sign {r.sharing} of {r.n}; rule (|mean| > 2 sd, at least {max(r.n - 1, 1)} of {r.n} sharing "
            f"the sign, |mean| >= {FLOOR}): {r.verdict}"
        ),
        f"{head}worst fold {worst} ({_f(differences[worst][0])}); {_without_line(differences, largest_group_fold)}",
        (
            f"{head}held-out capture over folds, seeds averaged first: defaults {_f(means['defaults'], False)} -> "
            f"tuned {_f(means['best'], False)}"
        ),
        f"{head}median of the best values over {len(studies)} studies: {median}",
    ]


def value_text(value: Any) -> str:
    """A parameter value as the summary prints it: floats to 4 significant digits, everything else as it is."""
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def set_lines(model: str, studies: list[dict[str, Any]], largest_group_fold: int | None) -> list[str]:
    """The decision figures over all pairs, and again without :data:`INSPECTED_PAIR` when the set holds it."""
    lines = decision_lines(model, studies, largest_group_fold, "all pairs")
    kept = [s for s in studies if (s["seed"], s["fold"]) != INSPECTED_PAIR]
    if kept and len(kept) < len(studies):
        seed, fold = INSPECTED_PAIR
        lines += decision_lines(model, kept, largest_group_fold, f"without seed {seed}, outer fold {fold}")
    return lines

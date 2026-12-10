# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease repeat-summary``: item 1's figures over the repeats of a set, aggregated only.

Per model and per figure (:data:`METRICS`), over the set's seeded repeats: mean, standard deviation (ddof 1), min and
max, with a legacy set's value beside them and a model-seed-only set in its own table; :data:`NOTE` under the table.
Per repeat: its cells per out-of-fold rule (record, mixed, block, nearest; owner, 2026-11-26), so that a change in
the "mixed" cells the report leaves out shows, and its fold balance as shares.

``--pair`` sets give per-seed paired differences, each set against the one before it (``--set B --pair E --pair EI``
gives E - B and EI - E), on the seeds both hold: mean, sd, min, max, how many seeds share the sign of the mean, and
whether the difference is more than noise by the plan's rule - ``|mean| > 2 sd`` and at least N - 1 of the N seeds
sharing its sign. The ratio ``|mean| / sd`` is printed beside the verdict (column ``|mean|:sd``; owner, 2026-11-26),
so that a case near the rule shows; the rule itself is unchanged. Whether both repeats of a seed put every sample in
the same fold is printed beside.

``--bootstrap SEED`` adds the bootstrap over sites of that repeat (:mod:`landrelease.site_bootstrap`), written beside
it as ``bootstrap.json``. ``--noise-band`` writes ``noise_band.json`` into the set's folder for ``landrelease
field-map``: per model, the sd over the repeats of what each field-map class held at the configured limits. With
``--bootstrap`` too (owner, 2026-11-26) each class's band is the wider of twice that sd and the half-width of the
site bootstrap's 2.5-97.5 % interval of what the class held in that one repeat - only its width is used - and the
file names which set it (``field_map.NOISE_SCHEMA_2``); a tie goes to the seeds.

``--baseline`` sets (Gate 2 item 2, :mod:`landrelease.baselines`) go below: each one's figures over its repeats, the
population baseline's tie-expected capture beside them, and per seed the baseline minus the forest of ``--set``
(``nearest_positive`` too, owner 2026-12-09; the forest minus the baseline is the same with the sign turned).

What is printed: counts, figures, model names, set and repeat names. Never a path, a coordinate or a layer name.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from landrelease import baselines, field_map, oof, repeats, site_bootstrap
from landrelease.artefacts import _write_json
from landrelease.field_config import FieldCfg
from landrelease.repeat_runner import SET_NAME, SET_SCHEMA

#: The figures of the plan (item 1), by key, with the words printed for each.
METRICS = (
    ("capture_1", "capture at 1 % of the area"),
    ("capture_2", "capture at 2 % of the area"),
    ("capture_5", "capture at 5 % of the area"),
    ("capture_10", "capture at 10 % of the area"),
    ("capture_mean", "capture, mean of the four budgets"),
    ("pr_auc", "PR AUC, pooled out of fold"),
    ("roc_auc", "ROC AUC, pooled out of fold"),
    ("polygon_pod", "polygon PoD (sites) at the threshold"),
    ("far_per_km2", "FAR per km2 at the threshold"),
    ("far_rate", "sample false-alarm rate at the threshold"),
)
BUDGET_PERCENTS = (1, 2, 5, 10)
NOTE = (
    "For logistic regression, LightGBM and XGBoost at the configured parameters the spread is fold assignment only. "
    "Their predictions do not depend on the model seed (checked on synthetic data, 2026-11-23). For the random forest "
    "it is fold assignment and model seed; the model-seed-only lines separate the two."
)
BOOTSTRAP_NAME, BAND_NAME = "bootstrap.json", "noise_band.json"
LABEL_WIDTH, COLUMN_WIDTH = 44, 11
#: The artefacts hold 6 decimals: a bootstrap point estimate matches the report within half a unit of the sixth.
MATCH = 5e-7 + 1e-12


@dataclass(frozen=True)
class RepeatSet:
    name: str
    folder: Path
    mode: str
    models: list[str]
    #: Seed (``None`` for legacy) -> the repeat's folder name, in the set's order.
    repeats: dict[int | None, str]
    #: A baseline set's baseline (:data:`landrelease.baselines.NAMES`); ``None`` for a set of the models.
    baseline: str | None = None

    def doc(self, seed: int | None, name: str = "oof_metrics.json") -> dict[str, Any]:
        return json.loads((self.folder / self.repeats[seed] / name).read_text())

    def path(self, seed: int | None, name: str) -> Path:
        return self.folder / self.repeats[seed] / name


def load_set(path: Path, mode: str) -> RepeatSet:
    """A complete set of ``mode``, from its folder or its ``repeat_set.json``; refused otherwise."""
    folder = path.parent if path.name == SET_NAME else path
    record = json.loads((folder / SET_NAME).read_text())
    if record.get("schema") != SET_SCHEMA:
        raise ValueError(f"set {folder.name}: schema must be {SET_SCHEMA!r}")
    if record["mode"] != mode:
        raise ValueError(f"set {folder.name} is a {record['mode']} set, not {mode}")
    if not record["complete"]:
        raise ValueError(f"set {folder.name} is incomplete; no summary")
    seeds = {entry["seed"]: entry["dir"] for entry in record["repeats"]}
    return RepeatSet(folder.name, folder, record["mode"], list(record["models"]), seeds, record.get("baseline"))


# --------------------------------------------------------------------------- the figures


def metric_values(doc: dict[str, Any], model: str) -> dict[str, float | None]:
    """The figures of :data:`METRICS` for one model of one ``oof_metrics.json``."""
    entry = doc["models"][model]
    budgets = {round(r["area_budget"] * 100): r for r in entry["table"] if r["row"] == "budget"}
    at_threshold = next(r for r in entry["table"] if r["row"] == "threshold")
    captures = [budgets[p]["positive_area_covered_share"] for p in BUDGET_PERCENTS]
    values: dict[str, float | None] = {f"capture_{p}": c for p, c in zip(BUDGET_PERCENTS, captures, strict=True)}
    values["capture_mean"] = None if None in captures else statistics.fmean(captures)
    values["pr_auc"] = entry["threshold_free"]["pr_auc"]
    values["roc_auc"] = entry["threshold_free"]["roc_auc"]
    values["polygon_pod"] = (at_threshold.get("polygon_pod") or {}).get("value")
    values["far_per_km2"] = at_threshold.get("far_per_km2")
    values["far_rate"] = at_threshold.get("far_rate")
    return values


def stats(values: Sequence[float | None]) -> dict[str, float | int | None]:
    """Mean, sd (ddof 1; ``None`` below two values), min and max of the defined values, and their number."""
    defined = [float(v) for v in values if v is not None]
    if not defined:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    sd = statistics.stdev(defined) if len(defined) > 1 else None
    return {"n": len(defined), "mean": statistics.fmean(defined), "sd": sd, "min": min(defined), "max": max(defined)}


def _num(value: float | None) -> str:
    return "n.a." if value is None else f"{value:.6f}"


def _row(label: str, cells: Sequence[str]) -> str:
    return f"  {label:<{LABEL_WIDTH}}" + "".join(f"{c:>{COLUMN_WIDTH}}" for c in cells)


def band_lines(chosen: RepeatSet, legacy: RepeatSet | None) -> list[str]:
    """Per model: each figure's mean, sd, min and max over the seeded repeats, and the legacy value beside."""
    lines = []
    for model in chosen.models:
        lines += [f"model {model}: {len(chosen.repeats)} repeat(s)", *_figure_lines(chosen, model, legacy)]
    return [*lines, NOTE]


def _figure_lines(chosen: RepeatSet, model: str, legacy: RepeatSet | None = None) -> list[str]:
    head = ["mean", "sd", "min", "max"] + (["legacy"] if legacy else [])
    lines = [_row("figure", head)]
    values = [metric_values(chosen.doc(seed), model) for seed in chosen.repeats]
    beside = metric_values(legacy.doc(None), model) if legacy and model in legacy.models else None
    for key, words in METRICS:
        s = stats([v[key] for v in values])
        cells = [_num(s["mean"]), _num(s["sd"]), _num(s["min"]), _num(s["max"])]
        cells += [_num(beside[key]) if beside else "n.a."] if legacy else []
        lines.append(_row(words + ("" if s["n"] == len(values) else f" (defined in {s['n']})"), cells))
    return lines


def model_seed_lines(only: RepeatSet) -> list[str]:
    """The model-seed-only table: the forest on the legacy folds, its seed alone varied."""
    model = repeats.SEED_DEPENDENT_MODEL
    values = [metric_values(only.doc(seed), model) for seed in only.repeats]
    lines = [
        f"model-seed-only set {only.name}: {model}, {len(values)} repeat(s), legacy folds",
        _row("figure", ["mean", "sd", "min", "max"]),
    ]
    for key, words in METRICS:
        s = stats([v[key] for v in values])
        lines.append(_row(words, [_num(s["mean"]), _num(s["sd"]), _num(s["min"]), _num(s["max"])]))
    return lines


def rule_lines(chosen: RepeatSet) -> list[str]:
    """Per repeat: cells per out-of-fold rule and those left unassessed; then the spread of the mixed cells."""
    lines, mixed = [], []
    for seed, folder in chosen.repeats.items():
        counts = chosen.doc(seed)["rule_counts"]
        parts = ", ".join(f"{rule} {counts[rule]['cells']}" for rule in oof.RULES)
        unassessed = sum(counts[rule]["unassessed"] for rule in oof.RULES)
        lines.append(f"cells by out-of-fold rule, {chosen.name} {folder}: {parts}; unassessed {unassessed}")
        mixed.append(counts[oof.MIXED]["cells"])
    if len(mixed) > 1:
        lines.append(f"mixed cells (left out of the mixed-excluded rows) over {chosen.name}: {min(mixed)}-{max(mixed)}")
    return lines


def balance_lines(chosen: RepeatSet) -> list[str]:
    """Per repeat: each fold's share of rows, positives, sites and hazard ground, and the unsampled ground."""
    lines = []
    for seed, folder in chosen.repeats.items():
        balance = chosen.doc(seed, "fold_balance.json")
        shares = {
            key: ", ".join(_num(r[key]) for r in balance["folds"])
            for key in ("rows_share", "positives_share", "sites_share", "hazard_ground_share")
        }
        lines.append(
            f"fold balance {chosen.name} {folder}: rows {shares['rows_share']}; positives {shares['positives_share']}; "
            f"sites {shares['sites_share']}; hazard ground {shares['hazard_ground_share']}; "
            f"ground no sampled record covers {balance['unsampled_hazard_ground_km2']:.6f} km2"
        )
    return lines


# --------------------------------------------------------------------------- paired differences


def paired(differences: Sequence[float]) -> dict[str, Any]:
    """The paired differences' statistics, how many share the mean's sign, and the plan's more-than-noise rule."""
    s = stats(differences)
    n, mean, sd = len(differences), s["mean"], s["sd"]
    sign = 0 if not mean else math.copysign(1, mean)
    same = sum(1 for d in differences if sign and math.copysign(1, d) == sign and d != 0)
    beyond = None if sd is None else bool(sign) and abs(mean) > 2 * sd and same >= n - 1
    # |mean| / sd beside the rule, to show a case near it (owner, 2026-11-26); no spread with a difference: inf
    ratio = None if sd is None or not sign else (abs(mean) / sd if sd else math.inf)
    return s | {"same_sign": same, "beyond_noise": beyond, "ratio": ratio}


def _same_folds(a: RepeatSet, b: RepeatSet, seed: int | None) -> bool:
    first, second = (s.path(seed, "folds.parquet") for s in (a, b))
    x, y = (pd.read_parquet(p, columns=["sample_id", "fold"]).sort_values("sample_id") for p in (first, second))
    return x["sample_id"].tolist() == y["sample_id"].tolist() and x["fold"].tolist() == y["fold"].tolist()


def pair_lines(a: RepeatSet, b: RepeatSet, models: Sequence[tuple[str, str]] | None = None) -> list[str]:
    """``b - a`` per seed both hold, per model both fit - or per ``(model of a, model of b)`` in ``models``."""
    seeds = [seed for seed in a.repeats if seed in b.repeats]
    alone = len(set(a.repeats) ^ set(b.repeats))
    folds = all(_same_folds(a, b, seed) for seed in seeds)
    head = f"pair {b.name} - {a.name}: {len(seeds)} seed(s) in both, {alone} in one only; "
    lines = [f"{head}same folds on every seed: {'yes' if folds else 'no'}"]
    for first, second in models or [(m, m) for m in a.models if m in b.models]:
        header = ["mean", "sd", "min", "max", "same sign", "|mean|:sd", "beyond"]
        lines += [f"  model {second}" + ("" if first == second else f" - {first}"), _row("  difference", header)]
        values = {s: (metric_values(a.doc(seed=s), first), metric_values(b.doc(seed=s), second)) for s in seeds}
        for key, words in METRICS:
            d = [y[key] - x[key] for x, y in values.values() if x[key] is not None and y[key] is not None]
            p = paired(d)
            beyond = "n.a." if p["beyond_noise"] is None else ("yes" if p["beyond_noise"] else "no")
            cells = [_num(p["mean"]), _num(p["sd"]), _num(p["min"]), _num(p["max"]), f"{p['same_sign']} of {len(d)}"]
            ratio = "n.a." if p["ratio"] is None else f"{p['ratio']:.2f}"
            lines.append(_row(f"  {words}", [*cells, ratio, beyond]))
    return lines


# --------------------------------------------------------------------------- the bootstrap and the noise band


def _report_values(doc: dict[str, Any], model: str) -> dict[str, float | None]:
    """The report's figures the bootstrap's point estimates must give, by the bootstrap's keys."""
    entry = doc["models"][model]
    out: dict[str, float | None] = {
        "pr_auc": entry["threshold_free"]["pr_auc"],
        "roc_auc": entry["threshold_free"]["roc_auc"],
    }
    for name, row in zip(site_bootstrap.ROWS, entry["table"], strict=True):
        out[f"capture_{name}"] = row["positive_area_covered_share"]
        out[f"polygon_pod_{name}"] = (row.get("polygon_pod") or {}).get("value")
    return out


def bootstrap_lines(chosen: RepeatSet, seed: int | None) -> list[str]:
    """The bootstrap over sites of one repeat, written beside it; its point estimates checked against the report."""
    if seed not in chosen.repeats:
        raise ValueError(f"set {chosen.name} has no repeat for seed {seed}")
    sites = pd.read_parquet(chosen.path(seed, repeats.SITES))
    samples = pd.read_parquet(chosen.path(seed, "oof_predictions.parquet"))
    result = site_bootstrap.intervals(sites, samples, pd.read_parquet(chosen.path(seed, "folds.parquet")))
    doc = chosen.doc(seed)
    _write_json(result | {"run_id": doc["run_id"]}, chosen.path(seed, BOOTSTRAP_NAME))
    folder = chosen.repeats[seed]
    lines = [f"bootstrap over sites, {chosen.name} {folder}: {result['draws']} draws, resampling seed {result['seed']}"]
    shown = [(f"capture_budget_{p}", f"capture at {p} %") for p in BUDGET_PERCENTS]
    shown += [("polygon_pod_threshold", "polygon PoD at the threshold"), ("pr_auc", "PR AUC"), ("roc_auc", "ROC AUC")]
    for model, figures in result["models"].items():
        report = _report_values(doc, model)
        matched = sum(_matches(figures[key]["point"], report[key]) for key in report)
        lines.append(
            f"  {model}: sites {figures['n_sites']} ({figures['n_sites_inside']} touch the assessed area), "
            f"groups {figures['n_groups']}; point estimates match the report: {matched} of {len(report)}"
        )
        for key, words in shown:
            f = figures[key]
            undefined = f" ({f['undefined_draws']} draws undefined)" if f["undefined_draws"] else ""
            interval = f"2.5-97.5 %: {_num(f['low'])} to {_num(f['high'])}{undefined}"
            lines.append(f"    {words}: {_num(f['point'])}, {interval}")
    return lines


def _matches(point: float | None, report: float | None) -> bool:
    return (point is None and report is None) or (
        point is not None and report is not None and abs(point - report) <= MATCH
    )


def noise_band(chosen: RepeatSet, cfg: FieldCfg, bootstrap: int | None = None) -> dict[str, Any]:
    """Per model, the sd over the repeats of what each field-map class held, at the configured area limits.

    With ``bootstrap``, the seed of one repeat: per class also the site bootstrap's interval, and the band.
    """
    if cfg.rule != "area_share":
        raise ValueError(f"the noise band is built for the area_share rule only; field.rule is {cfg.rule!r}")
    if len(chosen.repeats) < 2:
        raise ValueError("a noise band needs at least two repeats")
    models = {}
    for model in chosen.models:
        held = [
            [c.held for c in field_map.class_plan(field_map.read_curve(chosen.doc(seed), model), cfg).classes]
            for seed in chosen.repeats
        ]
        by_class = list(zip(*held, strict=True))
        models[model] = {
            "class_held_sd": [statistics.stdev(v) for v in by_class],
            "class_held_mean": [statistics.fmean(v) for v in by_class],
        }
    body = {"set": chosen.name, "seeds": list(chosen.repeats), "rule": cfg.rule, "limits": list(cfg.limits)}
    if bootstrap is None:
        return {"schema": field_map.NOISE_SCHEMA, **body, "models": models}
    for model, entry in models.items():
        entry |= _site_band(chosen, bootstrap, model, cfg.limits, entry["class_held_sd"])
    extra = {"bootstrap_seed": bootstrap, "draws": site_bootstrap.DRAWS, "resampling_seed": site_bootstrap.SEED}
    return {"schema": field_map.NOISE_SCHEMA_2, **body, **extra, "models": models}


def _site_band(
    chosen: RepeatSet, seed: int, model: str, limits: Sequence[float], sd: Sequence[float]
) -> dict[str, list[Any]]:
    """Per class the bootstrap's interval of what it held in ``seed``'s repeat, the wider band and its source."""
    if seed not in chosen.repeats:
        raise ValueError(f"set {chosen.name} has no repeat for seed {seed}")
    sites = pd.read_parquet(chosen.path(seed, repeats.SITES))
    own = sites[sites["model"] == model].reset_index(drop=True)
    counts = site_bootstrap._counts(len(own), site_bootstrap.DRAWS, site_bootstrap.SITES_STREAM)
    intervals = [[f["low"], f["high"]] for f in site_bootstrap.class_figures(own, counts, limits)]
    half = [None if low is None else (high - low) / 2 for low, high in intervals]
    wider = [h is not None and h > 2 * s for h, s in zip(half, sd, strict=True)]
    return {
        "class_held_interval": intervals,
        "class_band": [h if w else 2 * s for h, s, w in zip(half, sd, wider, strict=True)],
        "band_source": [field_map.SITES if w else field_map.SEEDS for w in wider],
    }


def band_file_lines(chosen: RepeatSet, cfg: FieldCfg, bootstrap: int | None = None) -> list[str]:
    band = noise_band(chosen, cfg, bootstrap)
    _write_json(band, chosen.folder / BAND_NAME)
    alone = "; from the seeds alone (no --bootstrap)" if bootstrap is None else ""
    lines = [f"noise band for the field map: {len(band['models'])} model(s), in set {chosen.name}'s folder{alone}"]
    for model, entry in band["models"].items():
        lines.append(f"  {model}: sd of what each class held {', '.join(_num(v) for v in entry['class_held_sd'])}")
        if "class_band" in entry:
            sources = ", ".join(entry["band_source"])
            lines.append(f"  {model}: band per class {', '.join(_num(v) for v in entry['class_band'])}; from {sources}")
    return lines


# --------------------------------------------------------------------------- the command


@dataclass(frozen=True)
class Request:
    chosen: Path
    legacy: Path | None = None
    model_seed_only: Path | None = None
    pairs: tuple[Path, ...] = ()
    bootstrap: int | None = None
    field: FieldCfg | None = None
    baselines: tuple[Path, ...] = ()


def summary(request: Request) -> list[str]:
    """Every line ``repeat-summary`` prints; raises ``ValueError`` on a set it cannot summarise."""
    chosen = load_set(request.chosen, repeats.SEEDED)
    if chosen.baseline is not None:
        raise ValueError(f"set {chosen.name} is a baseline set: give it with --baseline")
    legacy = None if request.legacy is None else load_set(request.legacy, repeats.LEGACY)
    seeds = ", ".join(str(s) for s in chosen.repeats)
    threshold = chosen.doc(next(iter(chosen.repeats)))["threshold"]
    lines = [f"repeat summary {chosen.name}: seeds {seeds}; models {', '.join(chosen.models)}; threshold {threshold}"]
    lines += band_lines(chosen, legacy)
    if request.model_seed_only is not None:
        lines += model_seed_lines(load_set(request.model_seed_only, repeats.MODEL_SEED_ONLY))
    for one in (chosen, legacy):
        lines += [] if one is None else rule_lines(one) + balance_lines(one)
    previous = chosen
    for path in request.pairs:
        other = load_set(path, repeats.SEEDED)
        if other.baseline is not None:
            raise ValueError(f"set {other.name} is a baseline set: give it with --baseline")
        lines += pair_lines(previous, other)
        previous = other
    if request.bootstrap is not None:
        lines += bootstrap_lines(chosen, request.bootstrap)
    if request.field is not None:
        lines += band_file_lines(chosen, request.field, request.bootstrap)
    for path in request.baselines:
        lines += baseline_lines(chosen, load_set(path, repeats.SEEDED))
    return lines


def baseline_lines(chosen: RepeatSet, baseline: RepeatSet) -> list[str]:
    """A baseline set's figures over its repeats, then per seed the baseline minus the forest of ``chosen``."""
    if baseline.baseline is None:
        raise ValueError(f"set {baseline.name} is no baseline set")
    if baselines.FOREST not in chosen.models:
        raise ValueError(f"set {chosen.name} holds no {baselines.FOREST} to pair the baselines with")
    model = baselines.model_key(baseline.baseline)
    lines = [f"baseline {baseline.baseline}, set {baseline.name}: {len(baseline.repeats)} repeat(s)"]
    rank = baselines.rank_of(baseline.baseline)
    if rank is not None:
        at = f"  the threshold rows (polygon PoD, FAR) are at {baselines.AT_FOREST_AREA}; "
        order = "the smallest first" if rank[1] else "the largest first"
        lines.append(at + f"PR and ROC AUC take {rank[0]} at the samples ({order}); ties broken per seed")
    elif baseline.baseline == baselines.NEAREST_POSITIVE:
        at = f"  the threshold rows (polygon PoD, FAR) are at {baselines.AT_FOREST_AREA}; "
        lines.append(at + "PR and ROC AUC take the distance to the nearest training positive record (nearest first)")
    lines += _figure_lines(baseline, model)
    if rank is not None:
        expected = baselines.tie_expected_mean([baseline.doc(seed)["models"][model] for seed in baseline.repeats])
        cells = ", ".join(f"{p} % {_num(v)}" for p, v in zip(BUDGET_PERCENTS, expected, strict=True))
        lines.append(f"  tie-expected capture (no seed), mean over the repeats: {cells}")
    return lines + pair_lines(chosen, baseline, [(baselines.FOREST, model)])

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A tuning set: the nested search's studies, each in its own process, and the pilot's summary.

    python -m landrelease.tuning_runner run --config RUN.yaml --seeds 42 --outer-folds 0 \\
        --models random_forest,lightgbm --trials 20 --pilot --workers 10 --set-name pilot
    python -m landrelease.tuning_runner summary --set <tuning set folder>

A set lives in ``tuning/<name>/`` beside ``paths.repeats``. Before anything is written the request is checked: every
model has a search space and its current defaults lie inside it, the outer folds exist, and **the group cap holds on
every outer training set** (plan 6.11b): a failure prints each failing fold with its counts and exits 1 with nothing
written. Then the tasks, at most ``--workers`` at once (``repeat_runner.run_tasks``, which records each process's wall
time and peak memory): one ``prepare`` (:mod:`landrelease.tuning_prepare`), one ``study`` per (seed, outer fold,
model) (:mod:`landrelease.tuning`) and, with ``--pilot``, one ``full`` per model, the inner objective of the defaults
on the whole inner area against the sample (owner, 2026-12-01). A study's result file is written whole when it
finishes; a rerun of the same request keeps finished studies and restarts an unfinished one from its first trial
(plan 6.11). Results do not depend on ``--workers``: each study's sequence is fixed by its own seeds and runs on one
core. Nothing printed names a path.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from landrelease import repeat_runner as RR
from landrelease import tuning as T
from landrelease import tuning_prepare as TP
from landrelease import tuning_spaces as TS
from landrelease.config import Config, load_config
from landrelease.safe_text import configure_logging

log = logging.getLogger(__name__)

SET_SCHEMA = "landrelease/tuning_set/1"
SET_NAME, RESULTS, LOGS = "tuning_set.json", "results", "logs"
PILOT_ASSIGNMENTS = 10


class CapError(ValueError):
    """The group cap fails on an outer training set; ``lines`` name each failing fold with its counts."""

    def __init__(self, lines: list[str]) -> None:
        super().__init__("the group cap fails on an outer training set")
        self.lines = lines


@dataclasses.dataclass(frozen=True)
class Request:
    config: Path
    seeds: tuple[int, ...]
    outer_folds: tuple[int, ...]
    models: tuple[str, ...]
    trials: int
    workers: int
    name: str
    pilot: bool
    settings: TP.Settings
    pilot_assignments: int = PILOT_ASSIGNMENTS

    def settings_record(self) -> dict[str, Any]:
        """What a rerun must repeat to continue the same set."""
        fields = ("seeds", "outer_folds", "models", "trials", "pilot", "pilot_assignments")
        return {
            k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(self).items() if k in fields
        } | {"settings": dataclasses.asdict(self.settings)}


def tuning_dir(cfg: Config) -> Path:
    """Tuning sets sit beside the repeat sets."""
    return cfg.path("repeats").parent / "tuning"


def study_name(seed: int, fold: int, model: str) -> str:
    return f"study_seed{seed}_fold{fold}_{model}.json"


def full_name(seed: int, fold: int, model: str) -> str:
    return f"full_seed{seed}_fold{fold}_{model}.json"


def _check(request: Request, cfg: Config) -> None:
    if not request.seeds:
        raise ValueError("give at least one seed")
    if request.trials < 1 or request.workers < 1:
        raise ValueError("trials and workers must each be at least 1")
    unknown = [m for m in request.models if m not in TS.SPACES]
    if unknown or not request.models:
        raise ValueError(f"no search space for {unknown or 'an empty model list'}; one of {sorted(TS.SPACES)}")
    for model in request.models:
        TS.trial_zero(cfg, model)
    outside = [o for o in request.outer_folds if not 0 <= o < request.settings.n_folds]
    if outside or not request.outer_folds:
        raise ValueError(f"outer fold(s) {outside} outside 0..{request.settings.n_folds - 1}")


def _cap(cfg: Config, request: Request) -> None:
    rows, split = TP.outer_split(cfg, request.settings)
    failures = T.cap_failures(rows.groups, split.fold_of(rows.groups), request.outer_folds)
    if failures:
        raise CapError(failures)


def _open_set(cfg: Config, request: Request) -> Path:
    set_dir = tuning_dir(cfg) / request.name
    path = set_dir / SET_NAME
    if path.is_file() and json.loads(path.read_text())["request"] != request.settings_record():
        raise ValueError(f"tuning set {request.name} exists with other settings; give another --set-name")
    (set_dir / RESULTS).mkdir(parents=True, exist_ok=True)
    return set_dir


def _argv(request: Request, set_dir: Path, kind: str, *rest: str) -> list[str]:
    head = [sys.executable, "-m", "landrelease.tuning_runner", "task", "--kind", kind]
    return [*head, "--config", str(Path(request.config).resolve()), "--set", str(set_dir), *rest]


def _tasks(request: Request, set_dir: Path) -> list[RR.Task]:
    tasks = []
    after = ()
    if not (set_dir / TP.SHARED / TP.PREPARED).is_file():
        tasks.append(RR.Task("prepare", "prepare", None, _argv(request, set_dir, "prepare")))
        after = ("prepare",)
    for seed in request.seeds:
        for fold in request.outer_folds:
            for model in request.models:
                if (set_dir / RESULTS / study_name(seed, fold, model)).is_file():
                    continue
                label = f"study_s{seed}_o{fold}_{model}"
                rest = ("--seed", str(seed), "--fold", str(fold), "--model", model)
                tasks.append(RR.Task(label, "study", model, _argv(request, set_dir, "study", *rest), after))
    if request.pilot:
        seed, fold = request.seeds[0], request.outer_folds[0]
        for model in request.models:
            if not (set_dir / RESULTS / full_name(seed, fold, model)).is_file():
                rest = ("--seed", str(seed), "--fold", str(fold), "--model", model)
                tasks.append(RR.Task(f"full_{model}", "full", model, _argv(request, set_dir, "full", *rest), after))
    return tasks


def _expected(request: Request, set_dir: Path) -> list[Path]:
    paths = [
        set_dir / RESULTS / study_name(s, o, m)
        for s in request.seeds
        for o in request.outer_folds
        for m in request.models
    ]
    if request.pilot:
        paths += [set_dir / RESULTS / full_name(request.seeds[0], request.outer_folds[0], m) for m in request.models]
    return paths


def run_set(request: Request) -> Path:
    """Check the request, then run the set's missing tasks; returns the set's folder."""
    cfg = load_config(request.config)
    _check(request, cfg)
    _cap(cfg, request)
    set_dir = _open_set(cfg, request)
    started = time.monotonic()
    record = {"schema": SET_SCHEMA, "request": request.settings_record(), "complete": False}
    if not (set_dir / SET_NAME).exists():
        T.write_json(record | {"tasks": []}, set_dir / SET_NAME)
    finished = RR.run_tasks(_tasks(request, set_dir), request.workers, set_dir / LOGS)
    rows = [dataclasses.asdict(f) for f in finished]
    complete = all(r["exit"] == 0 for r in rows) and all(p.is_file() for p in _expected(request, set_dir))
    (set_dir / SET_NAME).unlink()
    T.write_json(
        record | {"complete": complete, "wall_s": time.monotonic() - started, "tasks": rows}, set_dir / SET_NAME
    )
    return set_dir


# --------------------------------------------------------------------------- the tasks


def _task_request(set_dir: Path) -> dict[str, Any]:
    return json.loads((set_dir / SET_NAME).read_text())["request"]


def _study_task(args: argparse.Namespace, request: dict[str, Any]) -> None:
    inputs = T.load_inputs(args.config, args.set, args.seed, args.fold, args.model)
    index = request["models"].index(args.model)
    journal = args.set / RESULTS / f"journal_seed{args.seed}_fold{args.fold}_{args.model}.log"
    result = T.run_study(inputs, int(request["trials"]), journal, index)
    if request["pilot"]:
        result["pilot_spread"] = T.pilot_spread(inputs, int(request["pilot_assignments"]))
    T.write_json(result, args.set / RESULTS / study_name(args.seed, args.fold, args.model))


def _full_task(args: argparse.Namespace) -> None:
    sampled = T.load_inputs(args.config, args.set, args.seed, args.fold, args.model)
    full = T.load_inputs(args.config, args.set, args.seed, args.fold, args.model, full=True)
    params = TS.to_params(args.model, TS.trial_zero(sampled.cfg, args.model))
    seed = T.inner_seed(args.seed, args.fold)
    a, b = T.evaluate(sampled, params, seed), T.evaluate(full, params, seed)
    document = {"subsample": a.value, "full": b.value, "subsample_captures": a.captures, "full_captures": b.captures}
    document |= {"n_subsample_cells": len(sampled.inner.cell), "n_full_cells": len(full.inner.cell)}
    T.write_json(
        document | {"seconds": {"subsample": a.seconds, "full": b.seconds}},
        args.set / RESULTS / full_name(args.seed, args.fold, args.model),
    )


def _task(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="landrelease.tuning_runner task")
    p.add_argument("--kind", choices=("prepare", "study", "full"), required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--set", type=Path, required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--fold", type=int)
    p.add_argument("--model")
    args = p.parse_args(argv)
    request = _task_request(args.set)
    if args.kind == "prepare":
        settings = TP.Settings(**request["settings"])
        pairs = [(s, o) for s in request["seeds"] for o in request["outer_folds"]]
        TP.prepare(load_config(args.config), args.set, pairs, settings)
    elif args.kind == "study":
        _study_task(args, request)
    else:
        _full_task(args)
    return 0


# --------------------------------------------------------------------------- the command


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part.strip())


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m landrelease.tuning_runner")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a tuning set (a pilot with --pilot)")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--seeds", type=_ints, required=True, help="comma-separated search seeds")
    run.add_argument("--outer-folds", type=_ints, required=True, help="comma-separated outer folds")
    run.add_argument("--models", default="random_forest,lightgbm")
    run.add_argument("--trials", type=int, default=40)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--set-name", required=True)
    run.add_argument("--pilot", action="store_true")
    run.add_argument("--km", type=float, default=100.0, help="region size, km (owner, 2026-12-01: 100)")
    run.add_argument("--n-outer", type=int, default=5)
    run.add_argument("--outer-seed", type=int, default=42)
    run.add_argument("--background", type=int, default=225_000, help="background cells per sample")
    summary = sub.add_parser("summary", help="print a tuning set's summary")
    summary.add_argument("--set", type=Path, required=True)
    return p


def _request(args: argparse.Namespace) -> Request:
    settings = TP.Settings(km=args.km, n_folds=args.n_outer, outer_seed=args.outer_seed, background=args.background)
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    return Request(
        args.config,
        args.seeds,
        args.outer_folds,
        models,
        args.trials,
        args.workers,
        args.set_name,
        args.pilot,
        settings,
    )


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["task"]:
        configure_logging(logging.WARNING, "%(levelname)s %(name)s: %(message)s")
        return _task(argv[1:])
    args = _parser().parse_args(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    if args.command == "summary":
        from landrelease import tuning_summary

        print("\n".join(tuning_summary.pilot_lines(args.set)))
        return 0
    try:
        set_dir = run_set(_request(args))
    except CapError as refused:
        print("\n".join(["group cap: nothing was trained", *refused.lines]))
        return 1
    record = json.loads((set_dir / SET_NAME).read_text())
    failed = [t["label"] for t in record["tasks"] if t["exit"] != 0]
    print(
        f"tuning set {args.set_name}: complete {'yes' if record['complete'] else 'no'}; failed tasks {failed or 'none'}"
    )
    return 0 if record["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())

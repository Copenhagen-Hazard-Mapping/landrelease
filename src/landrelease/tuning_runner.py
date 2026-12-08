# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A tuning set: the nested search's studies, each in its own process, and the pilot's summary.

    landrelease tune --config RUN.yaml --seeds 42 --outer-folds 0 \\
        --models random_forest,lightgbm --trials 20 --pilot --workers 2 --set-name pilot
    landrelease tune ... --inner regions --inner-repeats 5 --max-group-share 0.11 --trials 40 \\
        --model-trials lightgbm=80 --set-name full_regions
    landrelease tune-summary --config RUN.yaml --set <tuning set folder>

``python -m landrelease.tuning_runner run`` and ``summary`` are the same two commands (the options are
``cli.add_tune_arguments``); ``task`` is the runner's own, one per subprocess.

A set lives in ``tuning/<name>/`` beside ``paths.repeats``. Before anything is written the request is checked: every
model has a search space and its current defaults lie inside it, the outer folds exist, the config declares no study
area (the search reads every training row, so a reserved region would be tuned on), and **the group cap holds on
every outer training set** (plan 6.11b): a failure prints each failing fold with its counts and exits 1 with nothing
written. ``--inner`` picks the inner fold design (:data:`landrelease.tuning.INNER_DESIGNS`, default ``blocks``)
and ``--model-trials`` a model's own trial count over ``--trials``; both are part of the set record, and a record
written before them reads as ``blocks`` with one count (:data:`RECORD_DEFAULTS`). Added 2026-12-03 (owner):
``--inner-repeats`` N averages the inner objective over N assignments (:func:`landrelease.tuning.score`), and
``--max-group-share`` sets the cap (default :data:`landrelease.records.MAX_GROUP_SHARE`); both are in the set record,
an older record reads as 1 and 0.1, and the check writes each outer fold's share and the fold holding the largest
group into the record (``group_cap``), which the summary prints. Added 2026-12-07 (step 21): the set record does not
name the config and run K's sets share A7's tuning folder, so an existing set prepared from other samples is refused
before anything is written. Then the tasks, at most
``--workers`` at once (``repeat_runner.run_tasks``, which records each process's wall time and peak memory): one
``prepare`` (:mod:`landrelease.tuning_prepare`), one ``study`` per (seed, outer fold, model) (:mod:`landrelease.tuning`)
and, with ``--pilot``, one ``full`` per model, the inner objective of the defaults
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

from landrelease import records, repeats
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
#: The request fields a set record written before them lacks, at the values such a set ran with.
RECORD_DEFAULTS: dict[str, Any] = {
    "inner": "blocks",
    "model_trials": {},
    "inner_repeats": 1,
    "max_group_share": records.MAX_GROUP_SHARE,
}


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
    inner: str = "blocks"
    model_trials: tuple[tuple[str, int], ...] = ()
    inner_repeats: int = 1
    max_group_share: float | None = None

    @property
    def group_share(self) -> float:
        """The cap: ``max_group_share``, else :data:`landrelease.records.MAX_GROUP_SHARE` as it is when asked."""
        return records.MAX_GROUP_SHARE if self.max_group_share is None else float(self.max_group_share)

    def settings_record(self) -> dict[str, Any]:
        """What a rerun must repeat to continue the same set."""
        fields = ("seeds", "outer_folds", "models", "trials", "pilot", "pilot_assignments", "inner", "inner_repeats")
        return {
            k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(self).items() if k in fields
        } | {
            "settings": dataclasses.asdict(self.settings),
            "model_trials": dict(self.model_trials),
            "max_group_share": self.group_share,
        }


def trials_for(request: dict[str, Any], model: str) -> int:
    """A model's trial count in a set record: its own, else the set's."""
    return int((RECORD_DEFAULTS | request)["model_trials"].get(model, request["trials"]))


def tuning_dir(cfg: Config) -> Path:
    """Tuning sets sit beside the repeat sets."""
    return cfg.path("repeats").parent / "tuning"


def study_name(seed: int, fold: int, model: str) -> str:
    return f"study_seed{seed}_fold{fold}_{model}.json"


def full_name(seed: int, fold: int, model: str) -> str:
    return f"full_seed{seed}_fold{fold}_{model}.json"


def _check_design(request: Request) -> None:
    """The inner design, its repeats, the per-model trials and the cap's share."""
    if request.inner not in T.INNER_DESIGNS:
        raise ValueError(f"inner fold design {request.inner!r}; one of {', '.join(T.INNER_DESIGNS)}")
    if request.inner_repeats < 1:
        raise ValueError(f"inner repeats {request.inner_repeats}: at least 1")
    if not 0.0 < request.group_share <= 1.0:
        raise ValueError(f"max group share {request.group_share}: above 0 and at most 1")
    odd = [f"{m}={n}" for m, n in request.model_trials if m not in request.models or n < 1]
    if odd:
        raise ValueError(f"model trials {', '.join(odd)}: each must name a requested model and at least 1 trial")


def _check(request: Request, cfg: Config) -> None:
    if not request.seeds:
        raise ValueError("give at least one seed")
    if request.trials < 1 or request.workers < 1:
        raise ValueError("trials and workers must each be at least 1")
    _check_design(request)
    if cfg.evaluation.study_areas:
        raise ValueError(
            "the config declares study areas; the search reads every training row, so it refuses rather than tune "
            "on reserved ground"
        )
    unknown = [m for m in request.models if m not in TS.SPACES]
    if unknown or not request.models:
        raise ValueError(f"no search space for {unknown or 'an empty model list'}; one of {sorted(TS.SPACES)}")
    for model in request.models:
        TS.trial_zero(cfg, model)
    outside = [o for o in request.outer_folds if not 0 <= o < request.settings.n_folds]
    if outside or not request.outer_folds:
        raise ValueError(f"outer fold(s) {outside} outside 0..{request.settings.n_folds - 1}")


def _cap(cfg: Config, request: Request) -> dict[str, Any]:
    """Raise :class:`CapError` when an outer training set breaks the cap; else each fold's share, for the record."""
    rows, split = TP.outer_split(cfg, request.settings)
    fold = split.fold_of(rows.groups)
    failures = T.cap_failures(rows.groups, fold, request.outer_folds, request.group_share)
    if failures:
        raise CapError(failures)
    return T.group_shares(rows.groups, fold, request.outer_folds)


def _open_set(cfg: Config, request: Request) -> Path:
    set_dir = tuning_dir(cfg) / request.name
    path = set_dir / SET_NAME
    if path.is_file() and RECORD_DEFAULTS | json.loads(path.read_text())["request"] != request.settings_record():
        raise ValueError(f"tuning set {request.name} exists with other settings; give another --set-name")
    if (set_dir / TP.SHARED / TP.PREPARED).is_file():
        try:
            repeats.require_samples(cfg, set_dir)
        except ValueError:
            raise ValueError(
                f"tuning set {request.name} was prepared from other samples (another run's, or this run's before "
                "they changed); give another --set-name"
            ) from None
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
    shares = _cap(cfg, request)
    set_dir = _open_set(cfg, request)
    started = time.monotonic()
    record = {"schema": SET_SCHEMA, "request": request.settings_record(), "complete": False, "group_cap": shares}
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


def _inputs(args: argparse.Namespace, request: dict[str, Any], full: bool = False) -> T.Inputs:
    known = RECORD_DEFAULTS | request
    return T.load_inputs(
        args.config, args.set, args.seed, args.fold, args.model, full, known["inner"], known["inner_repeats"]
    )


def _study_task(args: argparse.Namespace, request: dict[str, Any]) -> None:
    inputs = _inputs(args, request)
    index = request["models"].index(args.model)
    journal = args.set / RESULTS / f"journal_seed{args.seed}_fold{args.fold}_{args.model}.log"
    result = T.run_study(inputs, trials_for(request, args.model), journal, index)
    if request["pilot"]:
        result["pilot_spread"] = T.pilot_spread(inputs, int(request["pilot_assignments"]))
    T.write_json(result, args.set / RESULTS / study_name(args.seed, args.fold, args.model))


def _full_task(args: argparse.Namespace, request: dict[str, Any]) -> None:
    sampled, full = _inputs(args, request), _inputs(args, request, full=True)
    params = TS.to_params(args.model, TS.trial_zero(sampled.cfg, args.model))
    a, b = T.score(sampled, params), T.score(full, params)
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
        _full_task(args, request)
    return 0


# --------------------------------------------------------------------------- the command


def _parser() -> argparse.ArgumentParser:
    from landrelease.cli import add_tune_arguments

    p = argparse.ArgumentParser(prog="python -m landrelease.tuning_runner")
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a tuning set (a pilot with --pilot)")
    run.add_argument("--config", type=Path, required=True)
    add_tune_arguments(run)
    summary = sub.add_parser("summary", help="print a tuning set's summary")
    summary.add_argument("--set", type=Path, required=True)
    return p


def _request(args: argparse.Namespace) -> Request:
    settings = TP.Settings(km=args.km, n_folds=args.n_outer, outer_seed=args.outer_seed, background=args.background)
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    return Request(
        Path(args.config),
        args.seeds,
        args.outer_folds,
        models,
        args.trials,
        args.workers,
        args.set_name,
        args.pilot,
        settings,
        inner=args.inner,
        model_trials=tuple(args.model_trials),
        inner_repeats=args.inner_repeats,
        max_group_share=args.max_group_share,
    )


def summary_command(set_dir: Path) -> int:
    """Print a tuning set's summary; exit 1, naming no path, when the folder holds no readable set."""
    from landrelease import tuning_summary

    try:
        lines = tuning_summary.pilot_lines(Path(set_dir))
    except FileNotFoundError:
        log.error("tune summary refused: the folder holds no %s", SET_NAME)
        return 1
    except (KeyError, ValueError) as exc:
        log.error("tune summary refused: the set record is unreadable (%s)", type(exc).__name__)
        return 1
    print("\n".join(lines))
    return 0


def command(args: argparse.Namespace) -> int:
    """Run a tuning set from parsed options; exit 1 on a refusal, a cap failure or an incomplete set."""
    try:
        set_dir = run_set(_request(args))
    except CapError as refused:
        print("\n".join(["group cap: nothing was trained", *refused.lines]))
        return 1
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        log.error("tune refused: %s", exc)
        return 1
    record = json.loads((set_dir / SET_NAME).read_text())
    failed = [t["label"] for t in record["tasks"] if t["exit"] != 0]
    print(
        f"tuning set {args.set_name}: complete {'yes' if record['complete'] else 'no'}; failed tasks {failed or 'none'}"
    )
    return 0 if record["complete"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["task"]:
        configure_logging(logging.WARNING, "%(levelname)s %(name)s: %(message)s")
        return _task(argv[1:])
    args = _parser().parse_args(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    return summary_command(args.set) if args.command == "summary" else command(args)


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``landrelease repeat``: a set of repeats run as subprocesses, at most ``--workers`` at once, each one measured.

Every task of :mod:`landrelease.repeats` - one ``prepare``, one ``fit`` per (seed, model), one ``assemble`` per seed
- runs in its own process, started with :func:`os.posix_spawn` and reaped with :func:`os.wait4`, so the peak
resident memory of each is known (``ru_maxrss``; bytes on macOS, KiB on Linux). Processes, not a pool: the session
sandbox refuses the semaphores a pool needs, and a process's peak is the figure ``--workers`` is chosen from (plan
section 6.4; owner, 2026-11-25: ``--workers`` = min(cores, floor((memory - 8 GB) / largest peak))). Results do not
depend on the number of workers: every model runs on one thread and every task reads and writes its own files.

A task waits for those it depends on; when one fails, nothing new starts, the running ones finish, and the set is
recorded as failed. ``repeat_set.json`` links the repeats: the base run's ``run_id``, the samples' sha256 before and
after, the config fingerprint, the seeds, the mode, the cell-cache key and each repeat's ``run_id`` and wall time,
and every task's exit, wall time and peak memory. Nothing it prints names a path.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from landrelease import baselines, cell_features, repeats
from landrelease.config import Config, load_config
from landrelease.digest import sha256
from landrelease.pipeline import Pipeline, _development_fingerprint

log = logging.getLogger(__name__)

SET_SCHEMA = "landrelease/repeat_set/1"
SET_NAME = "repeat_set.json"
LOGS = "logs"
#: ``ru_maxrss`` is in bytes on macOS and in KiB elsewhere.
MAXRSS_UNIT = 1 if sys.platform == "darwin" else 1024
GB = 1e9


@dataclass(frozen=True)
class Task:
    label: str
    task: str
    model: str | None
    argv: list[str]
    after: tuple[str, ...] = ()


@dataclass(frozen=True)
class Finished:
    label: str
    task: str
    model: str | None
    exit: int
    started: float
    ended: float
    wall_s: float
    peak_bytes: int


# --------------------------------------------------------------------------- the scheduler


def _spawn(task: Task, log_dir: Path) -> int:
    log_dir.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    actions = [(os.POSIX_SPAWN_OPEN, 1, str(log_dir / f"{task.label}.log"), flags, 0o644), (os.POSIX_SPAWN_DUP2, 1, 2)]
    return os.posix_spawn(task.argv[0], task.argv, dict(os.environ), file_actions=actions)


def _ready(pending: list[Task], done: dict[str, Finished]) -> Task | None:
    return next((t for t in pending if all(d in done and done[d].exit == 0 for d in t.after)), None)


def run_tasks(tasks: Sequence[Task], workers: int, log_dir: Path) -> list[Finished]:
    """Run ``tasks`` in order of readiness, at most ``workers`` at once; stop starting new ones after a failure."""
    pending = list(tasks)
    running: dict[int, tuple[Task, float, float]] = {}
    done: dict[str, Finished] = {}
    while True:
        failed = any(f.exit != 0 for f in done.values())
        task = None if failed or len(running) >= workers else _ready(pending, done)
        if task is not None:
            pending.remove(task)
            running[_spawn(task, log_dir)] = (task, time.time(), time.monotonic())
            continue
        if not running:
            return list(done.values())
        pid, status, usage = os.wait4(-1, 0)
        if pid not in running:
            continue
        task, started, clock = running.pop(pid)
        done[task.label] = Finished(
            task.label,
            task.task,
            task.model,
            os.waitstatus_to_exitcode(status),
            started,
            time.time(),
            time.monotonic() - clock,
            int(usage.ru_maxrss) * MAXRSS_UNIT,
        )


def largest_concurrent(rows: Sequence[dict[str, Any]]) -> float:
    """The largest sum of peaks over tasks running at one moment (each task's peak taken as its whole run's)."""
    return max(
        (
            sum(r["peak_bytes"] for r in rows if r["started"] <= start < r["ended"])
            for start in (r["started"] for r in rows)
        ),
        default=0.0,
    )


def peak_lines(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Per task kind and model: the largest and the median peak; then the largest concurrent total. No path."""
    lines = []
    kinds = sorted({(r["task"], r["model"] or "") for r in rows})
    for task, model in kinds:
        peaks = [r["peak_bytes"] for r in rows if r["task"] == task and (r["model"] or "") == model]
        label = f"{task} {model}".strip()
        lines.append(
            f"peak memory {label}: largest {max(peaks) / GB:.2f} GB, median {statistics.median(peaks) / GB:.2f} GB "
            f"over {len(peaks)} subprocess(es)"
        )
    lines.append(f"largest total of subprocesses running at once: {largest_concurrent(rows) / GB:.2f} GB")
    return lines


# --------------------------------------------------------------------------- a set


def _models(cfg: Config, mode: str, models: Sequence[str] | None) -> list[str]:
    if mode == repeats.MODEL_SEED_ONLY:
        chosen = [repeats.SEED_DEPENDENT_MODEL]
    else:
        chosen = list(models) if models else list(cfg.models.enabled)
    stray = sorted(set(chosen) - set(cfg.models.enabled))
    if stray:
        raise ValueError(f"not enabled in this config: {stray}")
    return chosen


def _seeds(mode: str, seeds: Sequence[int]) -> list[int | None]:
    if mode == repeats.LEGACY:
        if seeds:
            raise ValueError("a legacy repeat sets no seed")
        return [None]
    if not seeds:
        raise ValueError(f"mode {mode} needs at least one seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError("a seed is given twice")
    return list(seeds)


def _task_argv(config: Path, set_dir: Path, mode: str, models: list[str], *rest: str) -> list[str]:
    head = [sys.executable, "-m", "landrelease.repeat_runner", "--config", str(config), "--set", str(set_dir)]
    return [*head, "--mode", mode, "--models", ",".join(models), *rest]


def _baseline_args(baseline: baselines.Choice | None) -> tuple[str, ...]:
    if baseline is None:
        return ()
    reference = () if baseline.reference is None else ("--reference", str(Path(baseline.reference).resolve()))
    return ("--baseline", baseline.name, *reference)


def _tasks(
    config: Path,
    set_dir: Path,
    mode: str,
    models: list[str],
    runs: list[tuple[int | None, str]],
    baseline: baselines.Choice | None = None,
) -> list[Task]:
    tasks = [Task("prepare", "prepare", None, _task_argv(config, set_dir, mode, models, "prepare"))]
    extra = _baseline_args(baseline)
    for seed, run_id in runs:
        name = repeats.repeat_dir_name(seed)
        seed_args = ("--seed", "none" if seed is None else str(seed), "--run-id", run_id, *extra)
        fits = []
        for model in models:
            key = model if baseline is None else baselines.model_key(baseline.name)
            label = f"{name}_fit_{key}"
            argv = _task_argv(config, set_dir, mode, models, "fit", *seed_args, "--model", model)
            tasks.append(Task(label, "fit", key, argv, ("prepare",)))
            fits.append(label)
        argv = _task_argv(config, set_dir, mode, models, "assemble", *seed_args)
        tasks.append(Task(f"{name}_assemble", "assemble", None, argv, tuple(fits)))
    return tasks


def run_set(
    config: Path,
    mode: str,
    seeds: Sequence[int],
    workers: int,
    name: str,
    models: Sequence[str] | None = None,
    baseline: baselines.Choice | None = None,
) -> Path:
    """Run one repeat set and write its record; returns the set's directory. Raises before starting on bad input.

    ``baseline`` runs one of :data:`landrelease.baselines.NAMES`, or a named form (:data:`landrelease.baselines.FORMS`),
    instead of the models (Gate 2 item 2).
    """
    config = Path(config).resolve()
    cfg = load_config(config)
    chosen, chosen_seeds = _models(cfg, mode, _baseline_models(mode, models, baseline)), _seeds(mode, seeds)
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    cache = cell_features.require(cfg)
    samples_sha = sha256(cfg.path("samples"))
    reference = None if baseline is None else baseline.check([s for s in chosen_seeds if s is not None], samples_sha)
    if baseline is not None:
        baselines.require_columns(cfg, baseline.name)
    set_dir = cfg.path("repeats") / name
    if set_dir.exists():
        raise FileExistsError(f"repeat set {name!r} exists already")
    set_dir.mkdir(parents=True)
    runs = [(seed, Pipeline(repeats.repeat_config(cfg, mode, seed, chosen)).run_id) for seed in chosen_seeds]
    started = time.monotonic()
    tasks = _tasks(config, set_dir, mode, chosen, runs, baseline)
    finished = run_tasks(tasks, workers, set_dir / LOGS)
    rows = [asdict(f) for f in finished]
    record = {
        "schema": SET_SCHEMA,
        "mode": mode,
        "seeds": [s for s in chosen_seeds if s is not None],
        "models": chosen if baseline is None else [baselines.model_key(baseline.name)],
        "baseline": None if baseline is None else baseline.name,
        "reference": reference,
        "workers": workers,
        "base_run_id": _base_run_id(cfg),
        "config_fingerprint": _development_fingerprint(cfg),
        "samples_sha256": samples_sha,
        "samples_unchanged": sha256(cfg.path("samples")) == samples_sha,
        "cell_cache": cache.name,
        "complete": len(finished) == len(tasks) and all(f.exit == 0 for f in finished),
        "wall_s": time.monotonic() - started,
        "repeats": [_repeat_entry(seed, run_id, rows) for seed, run_id in runs],
        "tasks": rows,
    }
    (set_dir / SET_NAME).write_text(json.dumps(record, indent=2))
    return set_dir


def _baseline_models(
    mode: str, models: Sequence[str] | None, baseline: baselines.Choice | None
) -> Sequence[str] | None:
    """The models a set fits: a baseline set fits the forest alone, its subset or none of it decided per task."""
    if baseline is None:
        return models
    if mode != repeats.SEEDED or models:
        raise ValueError("--baseline runs seeded, on its own model; no --legacy, --model-seed-only or --models")
    return [baselines.FOREST]


def _base_run_id(cfg: Config) -> str | None:
    path = cfg.path("metrics")
    return json.loads(path.read_text()).get("run_id") if path.is_file() else None


def _repeat_entry(seed: int | None, run_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    prefix = f"{repeats.repeat_dir_name(seed)}_"
    own = [r for r in rows if r["label"].startswith(prefix)]
    span = max((r["ended"] for r in own), default=0.0) - min((r["started"] for r in own), default=0.0)
    return {
        "seed": seed,
        "run_id": run_id,
        "dir": repeats.repeat_dir_name(seed),
        "complete": any(r["task"] == "assemble" and r["exit"] == 0 for r in own),
        "wall_s": span,
        "cpu_task_s": sum(r["wall_s"] for r in own),
    }


def summary_lines(set_dir: Path) -> list[str]:
    """What the command prints at the end: counts, times and peaks, never a path."""
    record = json.loads((set_dir / SET_NAME).read_text())
    failed = [r["label"] for r in record["tasks"] if r["exit"] != 0]
    baseline = f", baseline {record['baseline']}" if record.get("baseline") else ""
    head = (
        f"repeat set {set_dir.name}: mode {record['mode']}{baseline}, {len(record['repeats'])} repeat(s), "
        f"models {', '.join(record['models'])}, {record['workers']} worker(s); complete: "
        f"{'yes' if record['complete'] else 'no'}; samples unchanged: {'yes' if record['samples_unchanged'] else 'no'}"
    )
    lines = [head, f"wall time {record['wall_s']:.1f} s"]
    lines += [
        f"repeat {r['dir']}: wall {r['wall_s']:.1f} s, task time {r['cpu_task_s']:.1f} s" for r in record["repeats"]
    ]
    lines += peak_lines(record["tasks"])
    lines += [f"failed task: {label} (its log is in the set's logs folder)" for label in failed]
    return lines


# --------------------------------------------------------------------------- one task, in its own process


def _task_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="one task of a repeat set (started by `landrelease repeat`)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--mode", choices=repeats.MODES, required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("task", choices=("prepare", "fit", "assemble"))
    parser.add_argument("--seed", default="none")
    parser.add_argument("--run-id")
    parser.add_argument("--model")
    parser.add_argument("--baseline", type=baselines.checked)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args(argv)
    from landrelease.safe_text import configure_logging

    configure_logging(logging.INFO, "%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Its writers log each file's full path; a task's log names none (owner, 2026-11-26). Its warnings stay.
    logging.getLogger("landrelease.oof_io").setLevel(logging.WARNING)
    base = load_config(args.config)
    seed = None if args.seed == "none" else int(args.seed)
    cfg = repeats.repeat_config(base, args.mode, seed, args.models.split(","))
    if args.task == "prepare":
        repeats.prepare(cfg, args.set)
        return 0
    repeat_dir = args.set / repeats.repeat_dir_name(seed)
    if args.baseline is not None:
        return _baseline_task(cfg, args, repeat_dir, seed)
    if args.task == "fit":
        repeats.fit(cfg, args.set, repeat_dir, args.model, args.run_id)
        return 0
    surface = repeats.assemble(cfg, args.set, repeat_dir, args.run_id)
    if args.mode == repeats.LEGACY:
        repeats.write_surface(surface, repeat_dir, args.run_id)
    return 0


def _baseline_task(cfg: Config, args: argparse.Namespace, repeat_dir: Path, seed: int | None) -> int:
    if seed is None:
        raise ValueError("a baseline runs on seeds")
    if args.task == "fit":
        baselines.fit_task(cfg, args.set, repeat_dir, args.baseline, args.run_id, seed)
        return 0
    choice = baselines.Choice(args.baseline, args.reference)
    baselines.assemble_task(cfg, args.set, repeat_dir, args.run_id, seed, choice)
    return 0


if __name__ == "__main__":
    sys.exit(_task_main())

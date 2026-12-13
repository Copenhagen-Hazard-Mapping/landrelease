# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface.

Exposes the pipeline stages as subcommands:

    landrelease check    --config configs/default.yaml
    landrelease synth    --config configs/default.yaml
    landrelease sample   --config configs/default.yaml
    landrelease features --config configs/default.yaml
    landrelease train    --config configs/default.yaml
    landrelease predict  --config configs/default.yaml [--model random_forest]
    landrelease run-all  --config configs/default.yaml
    landrelease experiment --config configs/default.yaml
    landrelease repeat   --config configs/default.yaml --seeds 42,1,2 [--legacy | --model-seed-only] [--workers N]
    landrelease repeat-summary --config configs/default.yaml --set <set> [--legacy <set>] [--pair <set> ...]
    landrelease tune     --config configs/default.yaml --seeds 42 --outer-folds 0 --set-name <name> [--pilot]
                         [--inner blocks|regions] [--inner-repeats N] [--max-group-share S] [--model-trials lightgbm=80]
    landrelease tune-summary --config configs/default.yaml --set <tuning set>
    landrelease record-years --config configs/default.yaml --sites <sites> --out <table> [--min-share 0.9]
    landrelease time-split   --config configs/default.yaml --record-years <table> --cut-year 2014 --seeds 42,1
                             --set-name <name> [--bootstrap-seed 42] [--draws 1000]
    landrelease time-split-pair --config configs/default.yaml --set <time-split set> --pair <time-split set>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

from landrelease import __version__, records, time_cli
from landrelease import evaluation as E
from landrelease.config import FEATURE_SETS, load_config
from landrelease.pipeline import Pipeline
from landrelease.safe_text import configure_logging, terminal_safe

log = logging.getLogger("landrelease")
#: Commands whose output is pasted back as aggregates: they log the config line, which names the workspace, at
#: debug only (owner, 2026-11-26).
AGGREGATE_ONLY = frozenset(
    {"repeat", "repeat-summary", "tune", "tune-summary", "record-years", "time-split", "time-split-pair"}
)
#: ``landrelease.baselines.NAMES``, spelled out so that the parser needs no import of the pipeline (a test checks).
BASELINE_NAMES = "population_rank, rf_population, rf_population_roads, rf_without_population_roads, nearest_positive"
BASELINE_FORMS = "rank:<feature>:<asc|desc>, rf_without:<column>[,<column>...]"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="landrelease", description="LandRelease geospatial risk pipeline")
    parser.add_argument("--version", action="version", version=f"landrelease {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", "-c", default="configs/default.yaml", help="path to the YAML config")
        p.add_argument("--verbose", "-v", action="store_true", help="enable debug logging")

    for name, help_text in [
        ("synth", "generate the synthetic scene into data/raw"),
        ("sample", "sample labelled points"),
        ("features", "build the feature matrix"),
        ("run-all", "sample -> features -> train -> predict"),
        ("audit", "recompute every number in oof_metrics.json from the artefacts; non-zero exit on a difference"),
        ("cell-features", "build the prediction grid's features once, for every repeat and trial to read"),
    ]:
        p = sub.add_parser(name, help=help_text)
        add_common(p)

    p_exp = sub.add_parser("experiment", help="reproduce the paper's sampling / feature-set experiments")
    add_common(p_exp)
    p_exp.add_argument(
        "--holdout",
        action="store_true",
        help="also score the declared study areas. Every run of this spends part of what makes "
        "them held out, so it is opt-in and each use is appended to paths.holdout_log.",
    )

    _add_repeat_parsers(sub, add_common)
    _add_tune_parsers(sub, add_common)
    time_cli.add_parsers(sub, add_common)

    p_check = sub.add_parser("check", help="validate the configured input layers without running a stage")
    add_common(p_check)
    p_check.add_argument(
        "--json", dest="json_out", default=None, metavar="PATH", help="also write the findings as JSON"
    )

    p_train = sub.add_parser("train", help="train models with spatial cross-validation")
    add_common(p_train)
    p_train.add_argument(
        "--feature-set",
        choices=list(FEATURE_SETS),
        default=None,
        help="7-feature base set or 18-feature expanded set (defaults to the config)",
    )

    p_pred = sub.add_parser("predict", help="export the risk grid")
    add_common(p_pred)
    p_pred.add_argument("--model", default=None, help="model name to predict with (defaults to first enabled)")

    p_field = sub.add_parser("field-map", help="the field map: priority classes, styles, lookup and legend")
    add_common(p_field)
    p_field.add_argument("--model", required=True, help="the model whose final surface the map classes")
    band = p_field.add_mutually_exclusive_group(required=True)
    band.add_argument("--noise", help="noise band file (repeat-summary); the words are rounded to its band")
    band.add_argument(
        "--no-noise-band",
        action="store_true",
        help="no noise band: every class on the coarsest ladder, and the legend says the spread was not measured",
    )
    p_field.add_argument("--summary-only", action="store_true", help="print the class numbers, write nothing")
    p_field.add_argument(
        "--records-up-to",
        required=True,
        type=_iso_date,
        help="YYYY-MM-DD: the last date the hazard records cover (no run records it); the face says so in words",
    )
    p_field.add_argument("--area-name", help="the area's name on the face (one line); without it a blank is left")
    p_field.add_argument(
        "--boundary-source", help="one line for the notes file: the boundary's source and its attribution requirement"
    )
    p_field.add_argument(
        "--hazard-source", help="one neutral line on the hazard data, at the foot of the face and in the notes"
    )
    _add_field_options(p_field)

    return parser


def _add_field_options(p_field: argparse.ArgumentParser) -> None:
    """The field map's options (owner, 2026-12-11), each off by default; and a folder of its own to write to."""
    p_field.add_argument(
        "--later-test", type=Path, help="a time-split set's folder: one legend line on the later hazard ground"
    )
    p_field.add_argument(
        "--hazard-on-record", action="store_true", help="draw the cells over ground with a hazard on record"
    )
    p_field.add_argument(
        "--distant-km", type=float, help="draw the cells farther than this many km from every recorded hazard"
    )
    p_field.add_argument("--out-dir", type=Path, help="write into this new folder instead of paths.field_map")


def _add_repeat_parsers(sub: argparse._SubParsersAction, add_common: Callable[[argparse.ArgumentParser], None]) -> None:
    """``repeat`` and ``repeat-summary``: item 1 of the Gate 2 plan."""
    p_rep = sub.add_parser("repeat", help="item 1: refit the run's samples under other fold and model seeds")
    add_common(p_rep)
    mode = p_rep.add_mutually_exclusive_group()
    mode.add_argument("--legacy", action="store_true", help="no seed set: must reproduce the run's oof_metrics.json")
    mode.add_argument("--model-seed-only", action="store_true", help="legacy folds, model seed varied (random forest)")
    p_rep.add_argument("--seeds", type=_seed_list, default=[], help="comma-separated seeds, e.g. 42,1,2")
    p_rep.add_argument("--models", type=lambda s: [m for m in s.split(",") if m], help="default: every enabled model")
    p_rep.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="subprocesses at once (default: cores)")
    p_rep.add_argument("--set-name", help="the set's directory under paths.repeats (default: mode and UTC time)")
    helps = f"item 2: run a baseline instead of the models, one of {BASELINE_NAMES}, or {BASELINE_FORMS}"
    p_rep.add_argument("--baseline", help=helps)
    p_rep.add_argument("--reference", type=Path, help="a rank baseline: the seeded set whose forest it is matched to")

    p_sum = sub.add_parser("repeat-summary", help="item 1: figures over a repeat set's repeats, aggregated only")
    add_common(p_sum)
    p_sum.add_argument("--set", required=True, type=Path, help="a seeded repeat set's folder (or its repeat_set.json)")
    p_sum.add_argument("--legacy", type=Path, help="a legacy set: its values beside the table")
    p_sum.add_argument("--model-seed-only", type=Path, help="a model-seed-only set: its own small table")
    p_sum.add_argument("--pair", type=Path, action="append", default=[], help="paired against the set before it")
    p_sum.add_argument("--bootstrap", type=int, metavar="SEED", help="the bootstrap over sites of this seed's repeat")
    p_sum.add_argument("--noise-band", action="store_true", help="also write noise_band.json for the field map")
    helps = "a baseline set: its figures, and it minus the forest"
    p_sum.add_argument("--baseline", type=Path, action="append", default=[], help=helps)


def add_tune_arguments(p: argparse.ArgumentParser) -> None:
    """The options of a tuning set but ``--config``; ``python -m landrelease.tuning_runner run`` takes the same."""
    p.add_argument("--seeds", type=_ints, required=True, help="comma-separated search seeds")
    p.add_argument("--outer-folds", type=_ints, required=True, help="comma-separated outer folds")
    p.add_argument("--models", default="random_forest,lightgbm")
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--model-trials", type=_model_trials, default=(), help="a model's own trials, e.g. lightgbm=80")
    p.add_argument(
        "--inner", choices=("blocks", "regions"), default="blocks", help="inner folds by group blocks or by regions"
    )
    p.add_argument(
        "--inner-repeats", type=int, default=1, help="inner assignments the objective averages (owner, 2026-12-03)"
    )
    p.add_argument(
        "--max-group-share",
        type=float,
        default=records.MAX_GROUP_SHARE,
        help="the group cap on each outer training set (default 0.1)",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--set-name", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--km", type=float, default=100.0, help="region size, km (owner, 2026-12-01: 100)")
    p.add_argument("--n-outer", type=int, default=5)
    p.add_argument("--outer-seed", type=int, default=42)
    p.add_argument("--background", type=int, default=225_000, help="background cells per sample")


def _add_tune_parsers(sub: argparse._SubParsersAction, add_common: Callable[[argparse.ArgumentParser], None]) -> None:
    """``tune`` and ``tune-summary``: item 3 of the Gate 2 plan, the nested search (needs the ``tuning`` extra)."""
    p_tune = sub.add_parser("tune", help="item 3: the nested search, whole regions held out (a pilot with --pilot)")
    add_common(p_tune)
    add_tune_arguments(p_tune)
    p_sum = sub.add_parser("tune-summary", help="item 3: a tuning set's summary, counts and spreads only")
    add_common(p_sum)
    p_sum.add_argument("--set", required=True, type=Path, help="a tuning set's folder")


def _model_trials(text: str) -> tuple[tuple[str, int], ...]:
    pairs = [part.split("=") for part in text.split(",") if part.strip()]
    try:
        return tuple((name.strip(), int(count)) for name, count in pairs)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected model=trials separated by commas, got {text!r}") from None


def _ints(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected whole numbers separated by commas, got {text!r}") from None


def _run_tune(args: argparse.Namespace, summary: bool) -> int:
    """``tune`` or ``tune-summary``; exit 1 when the ``tuning`` extra is missing or the runner refuses."""
    try:
        from landrelease import tuning_runner
    except ImportError as exc:
        log.error("tune refused: %s", exc)
        return 1
    return tuning_runner.summary_command(args.set) if summary else tuning_runner.command(args)


def _run_check(cfg, json_out: str | None) -> int:
    """Print the pre-flight report; non-zero exit when something would stop a run.

    Written to stdout rather than the log so it can be piped, and returned as an exit code so
    it can gate a pipeline step in CI or a shell script.
    """
    from landrelease.check import check_config

    report = check_config(cfg)
    print(report.render())
    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report.to_dict(), indent=2))
        log.info("check report -> %s", path)
    return 0 if report.ok else 1


def _fmt(value, digits: int = 3) -> str:
    """Numbers a person reads; `undefined` for the ones that have no value rather than zero."""
    if value is None:
        return "undefined"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt(v, digits) for v in value) + "]"
    return f"{value:.{digits}f}"


def _print_metrics(metrics: dict, cfg) -> None:
    """The gate metrics, at their operating point, under the label policy that produced them.

    PoD and FAR are the **pooled** figures - recomputed from the summed fold counts - not the
    mean of the per-fold ratios. A mean of ratios weights a fold holding three positives as
    heavily as one holding three hundred, and is not what "PoD over this dataset" means.
    """
    threshold = cfg.evaluation.threshold
    band = E.flagged_band_min(threshold, cfg.evaluation.risk_thresholds)
    log.info("operating threshold %.3f (flagged = risk band %r and above)", threshold, band)
    log.info(
        "positive label policy: %s - every figure below was produced under it",
        ", ".join(cfg.sampling.positive_label_states) or "(none declared)",
    )
    for model_name, cv in metrics.items():
        if not isinstance(cv, dict):  # pragma: no cover - defensive
            continue
        pooled = cv.get("pooled", {})
        mean = cv.get("mean", {})
        log.info(
            "[%s] PoD %s %s | FAR rate %s | f1_macro %s | roc_auc %s",
            model_name,
            _fmt(pooled.get("pod")),
            _fmt(pooled.get("pod_ci95")),
            _fmt(pooled.get("far_rate")),
            _fmt(mean.get("f1_macro")),
            _fmt(mean.get("roc_auc")),
        )
        # Only where it says something: a metric averaged over every fold needs no footnote,
        # one averaged over three of five does.
        partial = {key: n for key, n in (cv.get("n_folds") or {}).items() if n < len(cv.get("folds") or [])}
        if partial:
            log.info(
                "[%s] averaged over fewer folds than were scored (%d): %s",
                model_name,
                len(cv.get("folds") or []),
                json.dumps(partial, sort_keys=True),
            )


def _run_audit(cfg) -> int:
    """Print what the audit checked and every difference; non-zero exit when any number disagrees."""
    from landrelease.audit import run

    result = run(cfg)
    for difference in result.differences:  # names files and values read from the artefacts: escaped (L-16)
        print(f"DIFFERENT  {terminal_safe(difference)}")
    print(f"audit: {len(result.checked)} value(s) checked, {len(result.differences)} different")
    return 1 if result.differences else 0


def _run_cell_features(cfg) -> int:
    """Build the cell-feature cache; exit 1 when one exists for these settings already (it is never overwritten)."""
    from landrelease import cell_features

    try:
        target = cell_features.build(cfg)
    except FileExistsError as exc:
        log.error("%s", exc)
        return 1
    log.info("cell features -> %s", target)
    return 0


def _seed_list(text: str) -> list[int]:
    try:
        return [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"seeds must be whole numbers separated by commas, got {text!r}") from None


def _run_repeat_summary(cfg, args: argparse.Namespace) -> int:
    """The summary of a repeat set; exit 1 when a set cannot be summarised. Prints aggregated figures only."""
    from landrelease import repeat_summary

    request = repeat_summary.Request(
        args.set,
        args.legacy,
        args.model_seed_only,
        tuple(args.pair),
        args.bootstrap,
        cfg.field_map if args.noise_band else None,
        tuple(args.baseline),
    )
    try:
        lines = repeat_summary.summary(request)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        log.error("repeat summary refused: %s", exc)
        return 1
    for line in lines:
        print(line)
    return 0


def _run_repeat(args: argparse.Namespace) -> int:
    """A repeat set; exit 1 when it is refused or a task fails. Prints counts, times and peaks only."""
    from datetime import UTC, datetime

    from landrelease import baselines, repeat_runner, repeats

    mode = repeats.LEGACY if args.legacy else repeats.MODEL_SEED_ONLY if args.model_seed_only else repeats.SEEDED
    name = args.set_name or f"{mode}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    baseline = None if args.baseline is None else baselines.Choice(args.baseline, args.reference)
    try:
        if args.reference is not None and baseline is None:
            raise ValueError("--reference goes with --baseline")
        set_dir = repeat_runner.run_set(Path(args.config), mode, args.seeds, args.workers, name, args.models, baseline)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        log.error("repeat refused: %s", exc)
        return 1
    lines = repeat_runner.summary_lines(set_dir)
    for line in lines:
        print(line)
    return 0 if json.loads((set_dir / repeat_runner.SET_NAME).read_text())["complete"] else 1


def _iso_date(text: str) -> date:
    """A date written exactly YYYY-MM-DD (``date.fromisoformat`` alone would also take 20260630)."""
    try:
        day = date.fromisoformat(text)
    except ValueError:
        day = None
    if day is None or day.isoformat() != text:
        raise argparse.ArgumentTypeError(f"a date must be written YYYY-MM-DD, got {text!r}")
    return day


def _run_field_map(cfg, args: argparse.Namespace) -> int:
    """Write the field map, or print its summary; exit 1 when the run, the band or the place cannot be read."""
    from landrelease import field_output
    from landrelease.field_overlays import Options
    from landrelease.field_render import Place

    model = args.model
    band = None if args.noise is None else Path(args.noise)  # None: --no-noise-band, the only other way argparse allows
    try:
        place = Place(args.records_up_to, args.area_name, args.boundary_source, args.hazard_source)
        options = Options(args.later_test, args.hazard_on_record, args.distant_km)
        if args.summary_only:
            for line in field_output.summary_lines(cfg, model, band, place, options):
                print(line)
            return 0
        written = field_output.run_field_map(cfg, model, band, place, options, args.out_dir)
    except (FileExistsError, FileNotFoundError, KeyError, ValueError) as exc:
        log.error("field map refused: %s", exc)
        return 1
    log.info("field map -> %d file(s) in %s", len(written), args.out_dir or cfg.path("field_map"))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(
        logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    command = args.command
    # Stated on every run but those of AGGREGATE_ONLY: which workspace a run read and wrote comes first in a log.
    level = logging.DEBUG if command in AGGREGATE_ONLY else logging.INFO
    log.log(level, "config %s -> workspace root %s", Path(args.config).resolve(), cfg.root)

    standalone = {
        "check": lambda: _run_check(cfg, getattr(args, "json_out", None)),
        "audit": lambda: _run_audit(cfg),
        "cell-features": lambda: _run_cell_features(cfg),
        "field-map": lambda: _run_field_map(cfg, args),
        "repeat": lambda: _run_repeat(args),
        "repeat-summary": lambda: _run_repeat_summary(cfg, args),
        "tune": lambda: _run_tune(args, summary=False),
        "tune-summary": lambda: _run_tune(args, summary=True),
    } | time_cli.commands(cfg, args)
    if command in standalone:  # none runs a stage, so none needs a Pipeline
        return standalone[command]()

    pipe = Pipeline(cfg)

    if command == "synth":
        pipe.generate_synthetic()
        log.info("synthetic scene written under %s", cfg.path("hazards").parent)
    elif command == "sample":
        samples = pipe.run_sampling()
        log.info("wrote %d samples -> %s", len(samples), cfg.path("samples"))
    elif command == "features":
        feats = pipe.run_features()
        log.info("wrote features %s -> %s", tuple(feats.shape), cfg.path("features"))
    elif command == "train":
        result = pipe.run_training(feature_set=getattr(args, "feature_set", None))
        _print_metrics(result.metrics, cfg)
        log.info("models -> %s", cfg.path("models"))
    elif command == "predict":
        path = pipe.run_predict(model_name=args.model)
        log.info("risk grid -> %s", path)
    elif command == "run-all":
        result = pipe.run_all()
        _print_metrics(result.metrics, cfg)
        log.info("predictions -> %s", result.predictions_path)
    elif command == "experiment":
        report = pipe.run_experiments(holdout=getattr(args, "holdout", False))
        for feature_set, block in report.get("feature_sets", {}).items():
            for model_name, mean in block.get("models", {}).items():
                log.info(
                    "[%s/%s] spatial-CV f1_macro=%.3f roc_auc=%.3f",
                    feature_set,
                    model_name,
                    mean.get("f1_macro", float("nan")),
                    mean.get("roc_auc", float("nan")),
                )
        log.info("experiment report -> %s", cfg.path("experiments"))
    else:  # pragma: no cover - argparse enforces choices
        raise SystemExit(f"unknown command: {command}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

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
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from landrelease import __version__
from landrelease import evaluation as E
from landrelease.config import FEATURE_SETS, load_config
from landrelease.pipeline import Pipeline
from landrelease.safe_text import configure_logging, terminal_safe

log = logging.getLogger("landrelease")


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

    return parser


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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(
        logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    # Stated on every run: with one checkout shared by several deployments, which workspace a
    # run read and wrote is the first thing anyone reading a log needs to know.
    log.info("config %s -> workspace root %s", Path(args.config).resolve(), cfg.root)
    command = args.command

    if command in ("check", "audit"):  # neither runs a stage, so neither needs a Pipeline
        return _run_check(cfg, getattr(args, "json_out", None)) if command == "check" else _run_audit(cfg)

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

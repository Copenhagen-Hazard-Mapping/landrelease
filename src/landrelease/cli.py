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
from typing import List, Optional

from landrelease import __version__
from landrelease.config import FEATURE_SETS, load_config
from landrelease.pipeline import Pipeline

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
    p_check.add_argument("--json", dest="json_out", default=None, metavar="PATH",
                         help="also write the findings as JSON")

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


def _run_check(cfg, json_out: Optional[str]) -> int:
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


def _print_metrics(metrics: dict) -> None:
    for model_name, cv in metrics.items():
        mean = cv.get("mean", {}) if isinstance(cv, dict) else {}
        log.info("[%s] spatial-CV mean: %s", model_name, json.dumps(mean, sort_keys=True))


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    # Stated on every run: with one checkout shared by several deployments, which workspace a
    # run read and wrote is the first thing anyone reading a log needs to know.
    log.info("config %s -> workspace root %s", Path(args.config).resolve(), cfg.root)
    command = args.command

    if command == "check":
        return _run_check(cfg, getattr(args, "json_out", None))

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
        _print_metrics(result.metrics)
        log.info("models -> %s", cfg.path("models"))
    elif command == "predict":
        path = pipe.run_predict(model_name=args.model)
        log.info("risk grid -> %s", path)
    elif command == "run-all":
        result = pipe.run_all()
        _print_metrics(result.metrics)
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

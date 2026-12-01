# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""A synthetic run for the tuning tests: the small config with the forest and LightGBM, its cell-feature cache built.

The regions are 5 km squares (the synthetic scene is about 20 km across, so it has several), three outer folds; the
LightGBM settings are small so that a trial takes well under a second, and lie inside the search space.
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
from conftest import _small_config_dict

from landrelease import cell_features
from landrelease.config import Config, load_config
from landrelease.pipeline import Pipeline

KM = 5.0
N_OUTER = 3
OUTER_SEED = 42
MODELS = ("random_forest", "lightgbm")
LIGHTGBM = {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 8, "class_weight": "balanced"}


def config_dict() -> dict:
    d = _small_config_dict()
    d["models"]["enabled"] = list(MODELS)
    d["models"]["random_forest"]["n_estimators"] = 30
    d["models"]["lightgbm"] = dict(LIGHTGBM)
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    return d


def build_run(root: Path) -> tuple[Path, Config]:
    """Write the config under ``root``, run the synthetic pipeline and build the cell-feature cache."""
    logging.disable(logging.WARNING)
    try:
        path = root / "configs" / "run.yaml"
        path.parent.mkdir(parents=True)
        path.write_text(yaml.safe_dump(config_dict()))
        cfg = load_config(path)
        pipe = Pipeline(cfg)
        pipe.generate_synthetic()
        pipe.run_all()
        cell_features.build(cfg)
        return path, cfg
    finally:
        logging.disable(logging.NOTSET)

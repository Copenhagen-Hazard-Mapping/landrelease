#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Explain the mapped score of the cells inside an area budget, with path contributions.

For the config it is given, the script takes the cells of ``predictions.gpkg`` inside the budget (10 % by
default; one of 1, 2, 5 or 10 %), ranked as the heat maps rank them: score descending, ties by cell id.
It recomputes those cells' features with the builder ``predict`` uses, and scores them with the final
model ``predictions.gpkg`` holds, loaded through the digest-checked loader. Each cell is then explained
with :mod:`landrelease.explain`, in the words of :func:`landrelease.layer_labels.labels` (the code's labels, and for a
layer the config adds its ``feature_labels`` entry or a fallback naming the layer). It writes, beside
``predictions.gpkg``:

* ``explanations_<config stem>.gpkg``: per cell its id and point, ``risk``, ``budget_rank`` (1 = highest),
  ``budget_class`` (1-4, the heat map's class), ``bias``, ``reference_score``, up to three raising factors
  and the most lowering one with their contributions against the reference and against the bias, and a
  sentence. The layer metadata names the run, the model, the budget, the method, the reference and the
  limits;
* ``explanations_<config stem>.json``: the same metadata, the reference (its cells, seed and per-feature
  means), and per feature or group the mean absolute contribution over the explained cells, against the
  reference and against the bias - the global rankings by group.

**The reference.** :data:`REFERENCE_CELLS` assessed cells drawn at random (``project.seed``), or all of them
if fewer, are explained with the budget's cells and pass the same check. Their mean contribution per
feature or group is subtracted from every explained cell's, so the named factors are those that set the
cell apart from the country average, not from the model's bias (the training balance, about 0.5).

**No per-cell feature value is written.** A distance to an AOAV-derived town point would give the town away, and
the sentence needs only directions. ``--sample n`` explains only the n highest-ranked cells, to time a run.

Refused, with exit 1 and nothing written: a budget that is not one of the four; a sample below 1; a
model other than the one ``predictions.gpkg`` maps; a model bundle of another run; a missing or altered
artefact; and any explained cell whose recomputed score, or bias plus contributions, differs from its
mapped ``risk`` by more than 1e-12. That last check is what makes the explanation one of the mapped score.

This script does not explain the out-of-fold surface, other model families, or any cell outside the
budget, and it computes no Shapley value. Exit codes: 0 written; 1 refused.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from landrelease import explain, heatmap, io, layer_labels, oof_metrics
from landrelease import features as F
from landrelease.config import Config, load_config
from landrelease.model_store import ModelIntegrityError, load_model
from landrelease.models import Model
from landrelease.pipeline import Pipeline
from landrelease.safe_text import configure_logging

log = logging.getLogger(__name__)

#: Largest allowed difference between the explained score and the mapped ``risk``.
TOLERANCE = 1e-12
#: Cells per path-contribution call. The decision-path indicator holds cells × trees × path length entries.
CONTRIBUTION_CHUNK = 2000
LAYER = "explanations"
#: Assessed cells drawn at random to estimate the country average's contributions.
REFERENCE_CELLS = 100_000
SLOTS = ("raise1", "raise2", "raise3", "lower1")


class Refused(Exception):
    """The request cannot be explained as asked; the message names why, and the offending values."""


def read_mapped(cfg: Config) -> tuple[gpd.GeoDataFrame, str, str]:
    """``predictions.gpkg``'s cells in cell-id order (``cell_id``, ``risk``, point), its run id and its model."""
    path = cfg.path("predictions")
    if not path.exists():
        raise Refused(f"no predictions at {path.name}: run `landrelease predict` first")
    source = io.vector_source(path)
    run_id = (pyogrio.read_info(source).get("layer_metadata") or {}).get("run_id")
    mapped = gpd.read_file(source, columns=["cell_id", "risk", "model"])
    models = sorted(set(mapped["model"]))
    if not run_id or len(models) != 1:
        raise Refused(f"{path.name} carries run id {run_id!r} and models {models}; expected one run and one model")
    mapped = mapped.sort_values("cell_id").reset_index(drop=True)
    return mapped[["cell_id", "risk", "geometry"]], str(run_id), models[0]


def select_budget(mapped: gpd.GeoDataFrame, share: float, sample: int | None) -> tuple[gpd.GeoDataFrame, int]:
    """The budget's cells best first, with ``budget_rank`` and ``budget_class``; and the budget's cell count.

    ``mapped`` is in cell-id order, so position breaks ties exactly as the heat maps do.
    """
    if share not in oof_metrics.BUDGETS:
        raise Refused(f"budget {share} is not one of {list(oof_metrics.BUDGETS)}: only those have heat-map classes")
    if sample is not None and sample < 1:
        raise Refused(f"--sample {sample}: give a number of cells of at least 1, or leave it out")
    risk = mapped["risk"].to_numpy(dtype="float64")
    order = oof_metrics.rank_order(risk)
    count = oof_metrics.budget_count(share, len(order))
    chosen = order[:count] if sample is None else order[: min(sample, count)]
    cells = mapped.iloc[chosen].reset_index(drop=True)
    cells["budget_rank"] = np.arange(1, len(cells) + 1)
    cells["budget_class"] = heatmap.budget_classes(risk)[chosen].astype(int)
    return cells, count


def reference_cells(mapped: gpd.GeoDataFrame, n: int, seed: int) -> gpd.GeoDataFrame:
    """``n`` distinct assessed cells drawn at random with ``seed`` (all assessed cells if fewer), in cell-id order."""
    assessed = np.flatnonzero(np.isfinite(mapped["risk"].to_numpy(dtype="float64")))
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(assessed, size=min(n, len(assessed)), replace=False))
    return mapped.iloc[chosen].reset_index(drop=True)


def load_checked(cfg: Config, model_name: str, run_id: str) -> tuple[Model, list[str]]:
    """The final model and its feature columns, refused unless the bundle comes from ``run_id``."""
    try:
        bundle = load_model(cfg, model_name)
    except (OSError, ValueError, ModelIntegrityError) as exc:
        raise Refused(f"model {model_name!r} cannot be loaded: {exc}") from exc
    if str(bundle["run_id"]) != run_id:
        raise Refused(
            f"model {model_name!r} is from run {bundle['run_id']}, but predictions.gpkg is from run {run_id}: "
            "explain the model that made the map, or predict again with this one"
        )
    return bundle["model"], list(bundle["feature_columns"])


def build_features(cfg: Config, cells: gpd.GeoDataFrame, columns: list[str]) -> pd.DataFrame:
    """The cells' features, built in ``predict.chunk_size`` chunks with the builder ``predict`` uses."""
    builder = F.FeatureBuilder(cfg, crs=Pipeline(cfg).crs)
    chunk = max(int(cfg.predict.chunk_size), 1)
    parts = [builder.transform(cells.iloc[start : start + chunk]) for start in range(0, len(cells), chunk)]
    return pd.concat(parts)[columns]


def contributions(model: Model, feats: pd.DataFrame) -> tuple[float, pd.DataFrame, np.ndarray]:
    """Bias, grouped contributions and the recomputed score, in chunks of :data:`CONTRIBUTION_CHUNK` cells."""
    bias, frames, scores = 0.0, [], []
    for start in range(0, len(feats), CONTRIBUTION_CHUNK):
        part = feats.iloc[start : start + CONTRIBUTION_CHUNK]
        result = explain.path_contributions(model, part)
        bias = result.bias
        frames.append(explain.group_contributions(result.by_feature))
        scores.append(model.positive_proba(part))
    return bias, pd.concat(frames), np.concatenate(scores)


def check_scores(cells: gpd.GeoDataFrame, score: np.ndarray, total: np.ndarray) -> None:
    """Refuse when the recomputed score, or bias plus contributions, is not the mapped ``risk``."""
    risk = cells["risk"].to_numpy(dtype="float64")
    for what, value in (("recomputed score", score), ("bias + contributions", total)):
        off = np.flatnonzero(np.abs(value - risk) > TOLERANCE)
        if len(off):
            shown = ", ".join(f"cell {cells['cell_id'].iat[i]}: {value[i]!r} vs {risk[i]!r}" for i in off[:5])
            raise Refused(
                f"{len(off)} cell(s) whose {what} differs from the mapped risk by more than {TOLERANCE}: {shown}. "
                "The features or the model are not those that made the map."
            )


def build_layer(
    cells: gpd.GeoDataFrame,
    bias: float,
    ref: explain.Reference,
    centred: pd.DataFrame,
    count: int,
    share: float,
    labels: Mapping[str, str] = explain.LABELS,
):
    """The output layer: the cells, bias and reference, the named factors and the sentence (in ``labels``' words).

    No per-cell feature value.
    """
    top = explain.strongest(centred.reset_index(drop=True))
    layer = cells[["cell_id", "risk", "budget_rank", "budget_class"]].copy()
    layer["bias"] = bias
    layer["reference_score"] = ref.score
    for slot in SLOTS:
        layer[slot] = top[slot]
        layer[f"{slot}_contribution"] = top[f"{slot}_contribution"]
        layer[f"{slot}_contribution_vs_bias"] = top[f"{slot}_contribution"] + top[slot].map(ref.means)
    layer["sentence"] = [_sentence(row, count, share, ref.score, labels) for row in layer.itertuples(index=False)]
    return gpd.GeoDataFrame(layer, geometry=cells.geometry.to_numpy(), crs=cells.crs)


def _sentence(row, count: int, share: float, reference_score: float, labels: Mapping[str, str]) -> str:
    named = [(slot, getattr(row, slot), getattr(row, f"{slot}_contribution")) for slot in SLOTS]
    raising = [(name, value) for slot, name, value in named if slot != "lower1" and pd.notna(name)]
    lowering = [(name, value) for slot, name, value in named if slot == "lower1" and pd.notna(name)]
    rank, budget_class = int(row.budget_rank), int(row.budget_class)
    return explain.sentence(rank, count, share, budget_class, reference_score, raising, lowering, labels)


def ranking(grouped: pd.DataFrame, labels: Mapping[str, str] = explain.LABELS) -> list[dict[str, object]]:
    """Mean absolute contribution per feature or group over the explained cells, largest first, labelled."""
    means = grouped.abs().mean().sort_values(ascending=False, kind="stable")
    return [
        {"name": name, "label": explain.label(name, labels), "mean_abs_contribution": float(value)}
        for name, value in means.items()
    ]


def write(layer: gpd.GeoDataFrame, summary: dict[str, object], gpkg: Path, summary_path: Path) -> None:
    """Both outputs, each through a ``.partial`` file and a rename."""
    keys = ("run_id", "model", "budget", "method", "limits", "n_explained", "reference_score")
    metadata = {key: str(summary[key]) for key in keys}
    metadata["reference"] = str(summary["reference"]["definition"])
    partial = gpkg.with_name(gpkg.stem + ".partial.gpkg")
    partial.unlink(missing_ok=True)
    io.write_vec(layer, partial, layer=LAYER, layer_metadata=metadata)
    text = json.dumps(summary, indent=2) + "\n"
    summary_partial = summary_path.with_name(summary_path.name + ".partial")
    summary_partial.write_text(text, encoding="utf-8")
    partial.replace(gpkg)
    summary_partial.replace(summary_path)


def explain_budget(cfg: Config, stem: str, model_name: str | None, share: float, sample: int | None) -> Path:
    """Select, recompute, check, explain and write; returns the layer's path. Raises :class:`Refused`."""
    labels = layer_labels.labels(cfg)  # before any work: a malformed label section refuses here
    mapped, run_id, mapped_model = read_mapped(cfg)
    if model_name not in (None, mapped_model):
        raise Refused(f"--model {model_name}: predictions.gpkg maps {mapped_model}, and only that score is explained")
    cells, count = select_budget(mapped, share, sample)
    reference = reference_cells(mapped, REFERENCE_CELLS, cfg.project.seed)
    model, columns = load_checked(cfg, mapped_model, run_id)
    both = pd.concat([cells[["cell_id", "risk", "geometry"]], reference], ignore_index=True)
    bias, grouped, score = contributions(model, build_features(cfg, both, columns))
    check_scores(both, score, bias + grouped.sum(axis=1).to_numpy())
    grouped = grouped.reset_index(drop=True)
    explained, ref = grouped.iloc[: len(cells)], explain.reference(bias, grouped.iloc[len(cells) :])
    centred = explain.rereference(explained, ref)
    summary = {
        "run_id": run_id,
        "model": mapped_model,
        "budget": share,
        "budget_count": count,
        "n_explained": len(cells),
        "method": explain.METHOD,
        "limits": " ".join(explain.LIMITS),
        **reference_summary(ref, cfg.project.seed),
        "ranking_reference": explain.REFERENCE,
        "ranking": ranking(centred, labels),
        "ranking_vs_bias": ranking(explained, labels),
    }
    out = cfg.path("predictions").parent
    gpkg = out / f"explanations_{stem}.gpkg"
    layer = build_layer(cells, bias, ref, centred, count, share, labels)
    write(layer, summary, gpkg, out / f"explanations_{stem}.json")
    return gpkg


def reference_summary(ref: explain.Reference, seed: int) -> dict[str, object]:
    """The reference as the metadata and the summary state it."""
    return {
        "reference_score": ref.score,
        "reference": {
            "name": explain.REFERENCE,
            "definition": explain.reference_note(ref.score, ref.n_cells, seed),
            "score": ref.score,
            "n_cells": ref.n_cells,
            "seed": seed,
            "feature_means": {name: float(value) for name, value in ref.means.items()},
        },
    }


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="explain_cells.py", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="the run's config")
    parser.add_argument("--model", default=None, help="the mapped model (default: the one predictions.gpkg holds)")
    parser.add_argument("--budget", type=float, default=0.10, help="area budget: 0.01, 0.02, 0.05 or 0.10")
    parser.add_argument("--sample", type=int, default=None, help="explain only the n highest-ranked cells")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging(logging.INFO, "%(levelname)s %(message)s")
    args = _parse_args(argv)
    started = time.perf_counter()
    try:
        cfg = load_config(args.config)
        gpkg = explain_budget(cfg, args.config.stem, args.model, args.budget, args.sample)
    except (Refused, OSError, TypeError, ValueError) as exc:
        log.error("explain_cells refused: %s", exc)
        return 1
    log.info("explained cells -> %s (%.1f s)", gpkg, time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())

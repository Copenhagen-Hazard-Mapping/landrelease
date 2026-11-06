#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Describe a run's training data: feature statistics by class, correlation matrices, the hazard layer.

Reads three paths of the config: ``metrics`` (for the run_id, the feature set and the hazard layer's
recorded sha256), ``features`` and ``hazards``. Writes into ``<metrics directory>/describe/``, every
file named ``describe_<run_id>_<table>``: CSV and Markdown tables, ``describe_<run_id>.json`` with the
inputs, the limits and the features that carry no information, and ``describe_<run_id>_spearman.png``,
the heat map of the primary matrix. Pearson is the appendix (``..._appendix_pearson...``). Outputs hold
aggregates only - no sample or record identifier, no coordinate. Each file is written to a
``.partial`` file first and renamed.

The hazard layer's sha256 must equal the one the run recorded (``input_digests.hazards``): otherwise
the script would describe a layer the run did not use, and it stops.

Exit codes: 0 written; 1 an input is missing or unreadable, lacks a column, or does not match the run.

The figure needs matplotlib, from the ``analysis`` extra.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from landrelease import crs as crs_mod
from landrelease import describe as D
from landrelease import io
from landrelease.config import Config, load_config
from landrelease.features import feature_columns
from landrelease.model_store import MODEL_NAME_RE
from landrelease.safe_text import configure_logging, csv_safe

log = logging.getLogger(__name__)

OUTPUT_DIR = "describe"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def run_record(cfg: Config) -> dict:
    """The run's ``metrics`` record. Raises ``ValueError`` if it names no run_id or hazard digest.

    The run_id goes into every output file name, so one that is no safe file name (``MODEL_NAME_RE``) is refused
    before anything is written.
    """
    record = json.loads(cfg.path("metrics").read_text())
    if not record.get("run_id") or "hazards" not in record.get("input_digests", {}):
        raise ValueError(f"{cfg.path('metrics').name} names no run_id or hazard digest; run `train` first")
    if not MODEL_NAME_RE.fullmatch(str(record["run_id"])):
        raise ValueError(
            f"{cfg.path('metrics').name}: run_id {record['run_id']!r} is no safe file name "
            f"(letters, digits, '_' and '-' only)"
        )
    return record


def check_hazards(cfg: Config, record: dict) -> str:
    """The hazard layer's sha256, after checking it equals the run's. Raises ``ValueError`` if not."""
    found = sha256(cfg.path("hazards"))
    expected = record["input_digests"]["hazards"]["sha256"]
    if found != expected:
        raise ValueError(
            f"hazard layer {cfg.path('hazards').name} has sha256 {found}, but run {record['run_id']} used "
            f"{expected}; describe the layer the run used, or re-run the pipeline"
        )
    return found


def check_sample_columns(features: pd.DataFrame) -> None:
    """Raises ``ValueError`` naming the columns :func:`D.sample_counts` needs that the feature table lacks."""
    missing = [column for column in D.SAMPLE_COUNT_COLUMNS if column not in features.columns]
    if missing:
        raise ValueError(
            f"the feature table lacks {missing}: the run data predates them; re-run `features` and `train`"
        )


def tables(features: pd.DataFrame, kinds: D.FeatureKinds, summary: D.HazardSummary) -> dict[str, pd.DataFrame]:
    """Every table, by the name that goes into its file names. Appendix tables say so in the name.

    The two nominal tables are left out when the feature set holds no nominal feature (``base``): there is
    nothing to tabulate, and the JSON record's ``features.nominal`` already says so.
    """
    spearman = {
        name: D.correlation(part, D.varying(part, kinds.numeric), "spearman") for name, part in D.class_parts(features)
    }
    pearson = D.correlation(features, kinds.numeric, "pearson")
    named = {
        "summary_by_label": D.summary_by_label(features, kinds.numeric).set_index(["feature", "class"]),
        "single_feature_auc": D.single_feature_auc(features, kinds.numeric).set_index("feature"),
        "spearman": spearman[D.ALL],
        "spearman_positive": spearman[D.POSITIVE],
        "spearman_negative": spearman[D.NEGATIVE],
        "strong_pairs_spearman": D.strong_pairs(spearman[D.ALL]),
    }
    if kinds.nominal:
        named["nominal_shares"] = D.nominal_shares(features, kinds.nominal).set_index(["feature", "category"])
        named["cramers_v"] = D.cramers_v(features, kinds.nominal).set_index("feature")
    named |= {
        "hazards_by_state_org": summary.by_state_org,
        "hazards_by_layer": summary.by_layer,
        "hazard_areas_m2": summary.areas,
        "appendix_pearson": pearson,
        "appendix_strong_pairs_pearson": D.strong_pairs(pearson),
    }
    return named


def _csv_labels(index: pd.Index) -> pd.Index:
    """Index or column labels through :func:`csv_safe`, every level of a MultiIndex; level names kept."""
    if isinstance(index, pd.MultiIndex):
        levels = [index.get_level_values(i).map(csv_safe) for i in range(index.nlevels)]
        return pd.MultiIndex.from_arrays(levels, names=index.names)
    return index.map(csv_safe).rename(index.name)


def csv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` as it may go into a CSV an analyst opens in a spreadsheet: text that would run as a formula
    defused in every non-numeric cell, index level and column label. Numeric columns are never touched - a
    negative correlation must stay a number."""
    safe = frame.copy()
    for column in safe.columns:
        if not pd.api.types.is_numeric_dtype(safe[column]):
            safe[column] = safe[column].map(csv_safe)
    safe.index = _csv_labels(safe.index)
    safe.columns = _csv_labels(safe.columns)
    return safe


def write_tables(out: Path, prefix: str, named: dict[str, pd.DataFrame]) -> None:
    for name, frame in named.items():
        _write(out / f"{prefix}_{name}.csv", csv_frame(frame).to_csv())
        _write(out / f"{prefix}_{name}.md", D.markdown_table(frame))


def write_figure(path: Path, corr: pd.DataFrame, no_information: Sequence[str], run_id: str) -> None:
    """The pooled Spearman matrix as a heat map; the no-information features named in the caption."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    size = 4 + 0.35 * len(corr)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.set_title(f"Spearman rank correlation of the numeric features, all samples\nrun {run_id}", fontsize=9)
    image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7)
    fig.colorbar(image, ax=ax, shrink=0.7, label="Spearman rho")
    caption = f"No information (constant on this deployment, not shown): {', '.join(no_information) or 'none'}. "
    ax.set_xlabel(textwrap.fill(caption + D.LIMITS, width=int(size * 14)), fontsize=7, loc="left", labelpad=10)
    partial = path.with_name(path.name + ".partial")
    fig.savefig(partial, format="png", dpi=150, bbox_inches="tight", pad_inches=0.2, metadata={"Software": None})
    plt.close(fig)
    partial.replace(path)


def describe_record(**fields: object) -> str:
    return json.dumps(fields, indent=2, sort_keys=True, default=str) + "\n"


def run(cfg: Config, revision: str) -> Path:
    """Describe the run's inputs; returns the output directory. Raises on any input problem.

    The tables and the full record are built before anything is written: if building fails, nothing is.
    """
    record = run_record(cfg)
    hazards_sha = check_hazards(cfg, record)
    features = pd.read_parquet(cfg.path("features"))
    check_sample_columns(features)
    kinds = D.split_features(features, feature_columns(cfg, record["feature_set"]))
    hazards = io.read_vec(cfg.path("hazards"), repair=False, assume_crs=cfg.declared_crs("hazards"))
    crs_metric = crs_mod.resolve(cfg.project.crs_metric, hazards, strict=cfg.project.strict_crs)
    summary = D.hazard_summary(hazards, crs_metric)
    named = tables(features, kinds, summary)
    text = describe_record(
        run_id=record["run_id"],
        revision=revision or None,
        created_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        inputs={"features_sha256": sha256(cfg.path("features")), "hazards_sha256": hazards_sha},
        feature_set=record["feature_set"],
        crs_metric=crs_metric,
        limits=D.LIMITS,
        cramers_v_note=D.CRAMERS_V_NOTE,
        features={"numeric": kinds.numeric, "nominal": kinds.nominal, "no_information": kinds.no_information},
        constant_within_class={
            name: sorted(set(kinds.numeric) - set(D.varying(part, kinds.numeric)))
            for name, part in D.class_parts(features)
            if name != D.ALL
        },
        samples=D.sample_counts(features),
        hazards={
            **summary.repair,
            "absent_fields": [name for name in D.HAZARD_FIELDS if name not in hazards.columns],
        },
        strong_pairs_spearman=named["strong_pairs_spearman"].to_dict(orient="records"),
    )
    out = cfg.path("metrics").parent / OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"describe_{record['run_id']}"
    write_tables(out, prefix, named)
    write_figure(out / f"{prefix}_spearman.png", named["spearman"], kinds.no_information, record["run_id"])
    _write(out / f"{prefix}.json", text)
    return out


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="describe_run.py", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="the run's config")
    parser.add_argument("--revision", default="", help="the code revision, recorded as given")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging(logging.INFO, "%(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        out = run(load_config(args.config), args.revision)
    except (OSError, KeyError, ValueError) as exc:
        log.error("describe_run: %s", exc)
        return 1
    log.info("described -> %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Feature-importance tables and a bar chart from a run's ``metrics.json``, for a report.

``metrics.json`` holds two importances per model under separate keys, and this script keeps them
separate:

* **permutation**, ``models.<m>.cv.importance``: the mean drop in the recorded scorer when one input column
  is shuffled, on the held-out half of each spatial cross-validation fold. One value per input feature;
* **impurity**, ``models.<m>.impurity_importance``: the final model's split importances, fitted on every
  sample, so in-sample. One value per *encoded* column. A categorical's one-hot columns are summed back
  to it here; impurity is additive, so the sum is exact. ``null`` for a model without it.

For each model it writes ``importance_<model>.md``: one row per input feature, ranked by permutation, with
its plain-language label, both values and its group. For the chosen model it also writes
``importance_groups_<model>.md``, the two groups of correlated features. Impurity is summed per group;
permutation is listed per member and **not summed**, because correlated columns stand in for each other.
It also writes ``importance_<model>.png``, the permutation ranking as a bar chart.

Labels are :data:`explain.LABELS`; with ``--config`` also the run's own layers, each by its ``feature_labels``
entry or a fallback naming the layer (:mod:`landrelease.layer_labels`). Without ``--config`` a column the code
cannot label is refused, as before.

Model names become file names, so each must match ``MODEL_NAME_RE``; text from the file reaches the Markdown
through ``md_cell``. It does not compute any importance; it reformats what the run recorded. Exit codes: 0 written;
1 refused.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from landrelease import explain, layer_labels
from landrelease.config import load_config
from landrelease.model_store import MODEL_NAME_RE
from landrelease.safe_text import configure_logging, md_cell

log = logging.getLogger(__name__)

#: Chart colours: one series in one hue on a light surface, with recessive chrome.
BAR, SURFACE, INK, MUTED, GRID = "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
#: What the impurity column says where it has no value: a feature without a column, or a model without impurity.
NO_COLUMN = "— (no encoded column: all missing at fit)"
NOT_RECORDED = "— (not recorded for this model)"


class Refused(Exception):
    """The metrics file cannot be reported as asked; the message names why."""


def impurity_by_feature(encoded: list[dict] | None, features: Sequence[str]) -> dict[str, float | None] | None:
    """Impurity per input feature: a column under its own name, a one-hot column under its categorical.

    ``None`` when the model records no impurity. A feature that owns no encoded column (dropped as all
    missing at fit) maps to ``None``. Raises :class:`Refused` for a column no feature owns, or more than one.
    """
    if encoded is None:
        return None
    totals: dict[str, float | None] = dict.fromkeys(features)
    for row in encoded:
        name = row["feature"]
        owners = [name] if name in totals else [f for f in features if name.startswith(f + "_")]
        if len(owners) != 1:
            raise Refused(f"encoded column {name!r} belongs to {len(owners)} input features {owners}; expected one")
        totals[owners[0]] = (totals[owners[0]] or 0.0) + float(row["value"])
    return totals


def group_of(feature: str) -> str | None:
    """The group a feature belongs to, by :data:`explain.GROUPS`, or ``None``."""
    return next((group for group, members in explain.GROUPS.items() if feature in members), None)


def rows(model: dict, labels: Mapping[str, str] = explain.LABELS) -> list[dict[str, object]]:
    """One row per input feature, in the permutation ranking's order (largest drop first), labelled by ``labels``."""
    ranking = model["cv"]["importance"]["ranking"]
    features = [r["feature"] for r in ranking]
    impurity = impurity_by_feature(model.get("impurity_importance"), features)
    return [
        {
            "feature": r["feature"],
            "label": explain.label(r["feature"], labels),
            "permutation": float(r["value"]),
            "impurity": None if impurity is None else impurity[r["feature"]],
            "group": group_of(r["feature"]),
        }
        for r in ranking
    ]


def _number(value: float | None, missing: str) -> str:
    return missing if value is None else f"{value:.6f}"


def model_table(name: str, run_id: str, importance: dict, table: list[dict[str, object]], missing: str) -> str:
    """Markdown: the provenance of both measures, then one row per feature; ``missing`` stands for no impurity."""
    lines = [
        f"# Feature importance — {name}",
        "",
        (
            f"Run `{md_cell(run_id)}`. Permutation: {md_cell(importance['units'])}; "
            f"{md_cell(importance['computed_on'])}; {md_cell(importance['n_repeats'])} repeats, seed "
            f"{md_cell(importance['seed'])}. Impurity: the final model, fitted on "
            "every sample (in-sample); one-hot columns summed to their feature."
        ),
        "",
        "| # | feature | label | permutation (out of fold) | impurity (final model, in-sample) | group |",
        "|---:|---|---|---:|---:|---|",
    ]
    for i, row in enumerate(table, start=1):
        group = "" if row["group"] is None else md_cell(explain.label(row["group"]))
        lines.append(
            f"| {i} | `{md_cell(row['feature'])}` | {md_cell(row['label'])} | {row['permutation']:.6f} | "
            f"{_number(row['impurity'], missing)} | {group} |"
        )
    return "\n".join(lines) + "\n"


def groups_table(name: str, table: list[dict[str, object]]) -> str:
    """Markdown: per group, its members' permutation values (not summed) and the exact impurity sum."""
    by_feature = {row["feature"]: row for row in table}
    lines = [
        f"# Correlated groups — {name}",
        "",
        (
            "Permutation values are listed per member and not summed: correlated columns stand in for each other, "
            "so a single column's drop understates the group's. Impurity is additive, so its sum is exact."
        ),
        "",
        "| group | members | permutation per member (not summed) | impurity, summed |",
        "|---|---|---|---:|",
    ]
    for group, members in explain.GROUPS.items():
        present = [by_feature[m] for m in members if m in by_feature]
        if not present:
            continue
        perms = " / ".join(f"`{md_cell(r['feature'])}` {r['permutation']:.6f}" for r in present)
        impurities = [r["impurity"] for r in present]
        total = None if any(v is None for v in impurities) else sum(impurities)
        names = ", ".join(f"`{md_cell(r['feature'])}`" for r in present)
        lines.append(f"| {md_cell(explain.label(group))} | {names} | {perms} | {_number(total, '—')} |")
    return "\n".join(lines) + "\n"


def figure(table: list[dict[str, object]], title: str, caption: str, path: Path) -> None:
    """Horizontal bars of the permutation ranking, largest at the top; group members tagged.

    matplotlib is imported here, as in ``describe_run.py``: it comes from the ``analysis`` extra.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    labels = [
        f"{row['feature']}" + ("" if row["group"] is None else f"  [{row['group'].removeprefix('group_')} group]")
        for row in table
    ]
    values = [row["permutation"] for row in table]
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(table) + 1.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    positions = range(len(table))[::-1]
    ax.barh(list(positions), values, height=0.6, color=BAR)
    ax.set_yticks(list(positions), labels, fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("mean drop in ROC AUC when the feature is shuffled (out of fold)", color=MUTED, fontsize=8)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    fig.text(0.01, 0.005, caption, color=MUTED, fontsize=7, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def write_report(metrics: dict, chart_model: str, out: Path, labels: Mapping[str, str] = explain.LABELS) -> list[Path]:
    """Every output into ``out``, features named by ``labels``; returns the paths written."""
    models = metrics["models"]
    if not isinstance(models, dict):
        raise TypeError(f"'models' must map each model name to its record, got {type(models).__name__}")
    unsafe = sorted(str(name) for name in {*models, chart_model} if not MODEL_NAME_RE.fullmatch(str(name)))
    if unsafe:
        raise Refused(f"model name(s) {unsafe} cannot go into file names: letters, digits, '_' and '-' only")
    if chart_model not in models:
        raise Refused(f"model {chart_model!r} is not in the metrics file; it holds {sorted(models)}")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    tables = {name: rows(model, labels) for name, model in models.items()}  # every label resolved before a write
    for name, model in models.items():
        table = tables[name]
        missing = NO_COLUMN if model.get("impurity_importance") is not None else NOT_RECORDED
        text = model_table(name, metrics["run_id"], model["cv"]["importance"], table, missing)
        written.append(_write(out / f"importance_{name}.md", text))
    table = tables[chart_model]
    written.append(_write(out / f"importance_groups_{chart_model}.md", groups_table(chart_model, table)))
    png = out / f"importance_{chart_model}.png"
    caption = f"Run {metrics['run_id']}. Importance shows what the model uses, not what causes contamination."
    figure(table, f"{chart_model}: permutation importance, out of fold", caption, png)
    written.append(png)
    return written


def _write(path: Path, text: str) -> Path:
    """Write ``<name>.partial``, then rename it into place; an interrupted write leaves neither file behind."""
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_text(text, encoding="utf-8")
        partial.replace(path)
    except OSError:
        partial.unlink(missing_ok=True)
        raise
    return path


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="importance_report.py", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--metrics", required=True, type=Path, help="the run's metrics.json")
    parser.add_argument("--out", required=True, type=Path, help="the directory to write the tables and chart into")
    parser.add_argument("--model", default="random_forest", help="the model for the group table and the chart")
    parser.add_argument(
        "--config", type=Path, default=None, help="the run's config, for the labels of the layers it adds (optional)"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging(logging.INFO, "%(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        labels = explain.LABELS if args.config is None else layer_labels.labels(load_config(args.config))
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        written = write_report(metrics, args.model, args.out, labels)
    except (Refused, OSError, ValueError, KeyError, TypeError) as exc:
        log.error("importance_report refused: %s", exc)
        return 1
    log.info("%d file(s) -> %s", len(written), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

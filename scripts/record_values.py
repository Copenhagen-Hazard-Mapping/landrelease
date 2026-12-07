# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Two local reads of the run's hazard layer, for the owner's checks with the data's owners (owner, 2026-12-04).

- ``states``: per raw status (``--status-column``; the merged layer's ``source_status``), its records and how many
  of them carry each ``label_state`` and ``label_evidence``. The label state is derived from the raw fields by
  ``scripts/merge_hazards.py`` (``label_for``); state and evidence names are printed only when they are the code's
  own (:data:`STATES`, :data:`EVIDENCE`), anything else as ``other``. A status is a category index (the sorted
  labels, missing last); its label only with ``--show-labels``, for local use.
- ``family-template``: the template of the hazard-family map (:mod:`landrelease.hazard_family`) for
  ``--type-column`` (the merged layer's ``source_type``), written to ``--out``, a file in the workspace that the
  owner fills in; never over an existing file. It prints counts only.

Every record of the layer counts, whatever its state. Nothing else is written; no path, place or coordinate is
printed.

    python scripts/record_values.py states --config RUN.yaml [--status-column source_status] [--show-labels]
    python scripts/record_values.py family-template --config RUN.yaml --out FAMILIES.csv [--type-column source_type]
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from landrelease import hazard_family as HF
from landrelease import heldout_refit as HR
from landrelease import io
from landrelease.config import load_config
from landrelease.safe_text import configure_logging

#: The label states the code writes (``merge_hazards.label_for``, ``hazards.label_state``, ``sampling``).
STATES = ("positive", "zero", "unknown", "undeclared")
#: The label evidence ``merge_hazards.label_for`` writes.
EVIDENCE = ("finds", "cancellation", "cleared_no_finds", "contradictory", "cha_class", "remaining_cha", "none")
STATE_COLUMN, EVIDENCE_COLUMN = "label_state", "label_evidence"


def _counts(values: pd.Series, known: Sequence[str]) -> str:
    named = Counter(str(v) if str(v) in known else "other" for v in values)
    order = [*known, "other"]
    return ", ".join(f"{name} {named[name]}" for name in order if named[name])


def _column_text(frame: pd.DataFrame, mask: np.ndarray, column: str, known: Sequence[str]) -> str:
    if column not in frame.columns:
        return f"{column} (no column)"
    return f"{column} {_counts(frame.loc[mask, column], known)}"


def state_lines(frame: pd.DataFrame, status_column: str, show_labels: bool) -> list[str]:
    """Per raw status: records, label states and label evidence."""
    codes, labels = HR.category_codes(frame[status_column])
    n_missing = int((codes == len(labels)).sum())
    lines = [f"records {len(frame)}; raw statuses {len(labels)}, records without a status {n_missing}"]
    for code in np.unique(codes).tolist():
        mask = codes == code
        index = str(code) if code < len(labels) else "missing"
        name = f"status {labels[code]} [{index}]" if show_labels and code < len(labels) else f"status [{index}]"
        states = _column_text(frame, mask, STATE_COLUMN, STATES)
        evidence = _column_text(frame, mask, EVIDENCE_COLUMN, EVIDENCE)
        lines.append(f"{name}: records {int(mask.sum())}; {states}; {evidence}")
    return lines


def read_layer(config: Path) -> pd.DataFrame:
    """The run's hazard layer, its attributes as read (every record)."""
    cfg = load_config(config)
    return io.read_vec(cfg.path("hazards"), assume_crs=cfg.declared_crs("hazards"))


def states(args: argparse.Namespace) -> int:
    frame = read_layer(args.config)
    if args.status_column not in frame.columns:
        sys.stderr.write("the hazard layer has no column of that name (--status-column)\n")
        return 1
    print("\n".join(state_lines(frame, args.status_column, args.show_labels)))
    return 0


def family_template(args: argparse.Namespace) -> int:
    frame = read_layer(args.config)
    if args.type_column not in frame.columns:
        sys.stderr.write("the hazard layer has no column of that name (--type-column)\n")
        return 1
    positive = frame[STATE_COLUMN].astype(str).eq("positive").to_numpy() if STATE_COLUMN in frame.columns else None
    positive = positive if positive is not None else np.ones(len(frame), dtype=bool)
    table = HF.template(frame[args.type_column], positive)
    try:
        HF.write_template(table, args.out)
    except FileExistsError as error:
        sys.stderr.write(f"{error}\n")
        return 1
    missing = HF.n_missing(frame[args.type_column])
    print(
        f"records {len(frame)}; distinct type values {len(table)}, records without a type {missing}; "
        f"template written with {len(table)} rows; families: {', '.join(HF.FAMILIES)}"
    )
    return 0


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("states", help="raw status against label state and evidence")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--status-column", default="source_status")
    s.add_argument("--show-labels", action="store_true", help="the raw statuses' labels; local use only")
    t = sub.add_parser("family-template", help="write the template of the hazard-family map")
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--type-column", default="source_type")
    t.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    return states(args) if args.command == "states" else family_template(args)


if __name__ == "__main__":
    sys.exit(main())

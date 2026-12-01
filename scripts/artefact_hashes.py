# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Print the sha256 of the artefacts a pinned-copy comparison reads, each path taken from the run's config.

The guard around a run with a copy of a config (owner, 2026-11-24): the original run's compared artefacts are
hashed before and after, and the two listings must be equal. Run before and after, the listings are compared with
``diff``.

``--config X`` prints one line per artefact: its label and its sha256, or ``absent``. Labels are the path keys
``metrics``, ``oof_metrics``, ``areal_metrics`` and ``fold_assignment`` (``<models>/folds/assignment.json``). No
path and nothing of the content is printed. Exit 0 when every artefact exists, 1 otherwise.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from landrelease.config import Config, load_config
from landrelease.digest import sha256
from landrelease.safe_text import configure_logging

#: The compared artefacts' path keys, in the comparison's order.
KEYS = ("metrics", "oof_metrics", "areal_metrics")


def artefacts(cfg: Config) -> list[tuple[str, Path]]:
    """Label and path of every compared artefact, as ``scripts/compare_metrics.py`` is given them."""
    return [(key, cfg.path(key)) for key in KEYS] + [
        ("fold_assignment", cfg.path("models") / "folds" / "assignment.json")
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    configure_logging(logging.WARNING, "%(levelname)s %(message)s")
    found = True
    for label, path in artefacts(load_config(args.config)):
        exists = path.is_file()
        found = found and exists
        print(f"{label} {sha256(path) if exists else 'absent'}")
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())

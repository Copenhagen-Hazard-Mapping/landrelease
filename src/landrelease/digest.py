# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The one sha256 of a file that the package and its scripts use.

Imports nothing from the package, so any module can import it without forming a cycle, and a test can reach every
caller through one patch target, ``landrelease.digest.sha256``. What it deliberately does not do: decide what a
digest is checked against, or where it is recorded - that is each caller's business.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256(path: Path) -> str:
    """The hex sha256 of the file at ``path``, read in 1 MiB blocks so a large raster is not held in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

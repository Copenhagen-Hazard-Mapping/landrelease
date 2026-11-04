# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""How a path is recorded in an artefact: relative to a base that holds it, never absolute, never ``..``.

An absolute path names a machine and the person who uses it, and an artefact travels further than the machine
it was written on. Recording the path relative to the workspace (or another base) keeps what a reader needs -
which file - and drops what they must not see.

What this module deliberately does not do: it never opens a path, never checks that it exists, and never turns
a recorded string back into a path. A file outside every base keeps only its name; that loss is intended.
"""

from __future__ import annotations

from pathlib import Path

#: Stands in for every directory outside the bases, so a recorded path never reveals where it was.
OUTSIDE = "<outside>"


def shown(path: Path, *bases: Path) -> str:
    """``path`` relative to the first of ``bases`` that holds it, else ``<outside>/<name>``.

    Both sides are resolved first, so ``..`` and symlinks cannot make a path look inside a base it is not in.
    """
    resolved = path.resolve()
    for base in bases:
        if resolved.is_relative_to(base.resolve()):
            return resolved.relative_to(base.resolve()).as_posix()
    return f"{OUTSIDE}/{resolved.name}"

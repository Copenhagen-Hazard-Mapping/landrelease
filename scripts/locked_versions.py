# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Show whether the locked versions of the model libraries changed between two ``uv.lock`` files.

For the pinning test of a reference run (owner, 2026-11-24): when today's run of the reference config differs
from the reference run's artefacts, a changed library is one of the possible causes. ``--lock OLD --lock NEW`` prints,
per package of :data:`PACKAGES`, the version in each lock, the version installed in the running environment, and
``changed: yes`` or ``no`` between the two locks. A package locked at several versions (per platform or Python) is
shown with all of them; one not in a lock is shown as ``absent``.

The old lock is the owner's to produce (``git show <revision>:./uv.lock``); this script runs no git and reads
nothing but the two files. Exit 0 when no package changed, 1 when one did, 2 on usage.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

PACKAGES = ("scikit-learn", "lightgbm", "xgboost", "numpy")


def locked(path: Path) -> dict[str, str]:
    """Each package of :data:`PACKAGES` with its locked version(s), comma-joined and sorted, or ``absent``."""
    with path.open("rb") as f:
        entries = tomllib.load(f).get("package", [])
    found: dict[str, set[str]] = {name: set() for name in PACKAGES}
    for entry in entries:
        if entry.get("name") in found and "version" in entry:
            found[entry["name"]].add(str(entry["version"]))
    return {name: ", ".join(sorted(versions)) or "absent" for name, versions in found.items()}


def installed(name: str) -> str:
    """The version installed in the running environment, or ``absent``."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "absent"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lock", action="append", required=True, type=Path, help="the old lock, then the new one")
    args = parser.parse_args(argv)
    if len(args.lock) != 2:
        parser.error("give exactly two --lock files: the old one, then the new one")
    old, new = (locked(path) for path in args.lock)
    changed = [name for name in PACKAGES if old[name] != new[name]]
    for name in PACKAGES:
        print(
            f"{name}: old lock {old[name]}; new lock {new[name]}; installed {installed(name)}; "
            f"changed: {'yes' if name in changed else 'no'}"
        )
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())

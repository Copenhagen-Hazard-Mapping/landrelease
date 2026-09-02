#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Check - or with ``--fix``, insert - the SPDX licence header on our own Python files.

Both directions live here deliberately. The pre-commit hook and the inserter key on the same
definition of "has a header" and the same idea of where a header goes; two implementations
would drift, and the one that drifts is the check.

``inherited/`` is excluded and must stay excluded: that code was written by someone else, and
stamping our copyright on it would be a false claim of authorship, not a formatting detail.

    python scripts/check_spdx_headers.py [--fix] [paths...]

With no paths, walks the directories in DEFAULT_ROOTS. Exits non-zero if any file is missing
a header (after fixing, if --fix was given).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

HEADER = (
    "# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH\n"
    "# SPDX-License-Identifier: Apache-2.0\n"
)

MARKER = "SPDX-License-Identifier"

#: Our code. `inherited/` is absent by intent, not by oversight - see the module docstring.
DEFAULT_ROOTS = ("src", "tests", "parser", "scripts")

EXCLUDED_PARTS = {"inherited", ".venv", "__pycache__", ".git", "build", "dist"}


def is_ours(path: Path) -> bool:
    """False for anything under `inherited/` or a build/tooling directory."""
    try:
        parts = path.resolve().relative_to(REPO).parts
    except ValueError:  # outside the repository entirely
        return False
    return not (set(parts) & EXCLUDED_PARTS)


def has_header(text: str) -> bool:
    """The marker is searched for anywhere, so a hand-placed header still counts."""
    return MARKER in text


def insertion_point(lines: list[str]) -> int:
    """Index of the line the header goes before.

    After a shebang and an encoding declaration, which must stay on lines 1 and 2 to work,
    and before the module docstring, so the docstring remains the first statement.
    """
    index = 0
    if index < len(lines) and lines[index].startswith("#!"):
        index += 1
    if index < len(lines) and "coding" in lines[index] and lines[index].lstrip().startswith("#"):
        index += 1
    return index


def add_header(text: str) -> str:
    lines = text.splitlines(keepends=True)
    index = insertion_point(lines)
    rest = lines[index:]
    # Collapse blank lines that already follow the insertion point so the header is separated
    # from what comes next by exactly one, however the file was spaced before.
    while rest and not rest[0].strip():
        rest.pop(0)
    return "".join(lines[:index]) + HEADER + "\n" + "".join(rest)


def collect(paths: list[str]) -> list[Path]:
    if paths:
        candidates = [Path(p) for p in paths]
    else:
        candidates = [f for root in DEFAULT_ROOTS for f in (REPO / root).rglob("*.py")]
    # Resolved, because pre-commit hands the hook paths relative to the repository root and
    # every later step - the exclusion check and the reporting - is expressed against REPO.
    return sorted(
        {f.resolve() for f in candidates if f.suffix == ".py" and f.is_file() and is_ours(f)}
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fix", action="store_true", help="insert the header where missing")
    parser.add_argument("paths", nargs="*", help="files to check (default: our source roots)")
    args = parser.parse_args()

    missing = []
    for path in collect(args.paths):
        text = path.read_text()
        if has_header(text):
            continue
        if args.fix:
            path.write_text(add_header(text))
            print(f"added header: {path.relative_to(REPO)}")
        else:
            missing.append(path.relative_to(REPO))

    if missing:
        print(
            "missing the SPDX licence header - run "
            "`python scripts/check_spdx_headers.py --fix`:",
            file=sys.stderr,
        )
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

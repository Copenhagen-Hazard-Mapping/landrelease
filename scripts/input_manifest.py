#!/usr/bin/env python3
# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Record every input a run reads, with its digest, so someone else can check they hold the same files.

The run artefacts digest only the hazard layer and the boundary: hashing country-scale rasters on
every artefact write costs more than it gives. This script does the rest on demand. For the config it
is given it writes ``<metrics directory>/input_manifest_<config stem>.json`` with:

* every input key the run may read (:meth:`Config.input_keys`, the order the run records them): the
  path relative to the workspace, whether it exists, its size and sha256;
* every ``*.provenance.json`` record found in a directory that holds an input, with its sha256;
* the config chain (``extends``), each file relative to the repository, with its sha256, and
  ``uv.lock``'s sha256;
* the Python and landrelease versions, the name and version of every installed distribution, two
  revisions as given and the time: ``run_revision``, the code the run was made with, and
  ``script_revision``, the code this script ran from. They differ when the manifest is written after
  later commits; the run's artefacts do not record a revision themselves.

No path in the output is absolute, and none climbs out with ``..``: a path is written relative to the
workspace or the repository, whichever holds it, and a file outside both as ``<outside>/<name>``. A
missing input is recorded as absent, not raised: an optional
layer may be missing, and ``check`` is what judges a run. The file goes through a ``.partial`` file
and a rename.

Exit codes: 0 written; 1 the config cannot be read or a layer stem is ambiguous.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import logging
import platform
import sys
from collections.abc import Sequence
from pathlib import Path

from landrelease import __version__
from landrelease.config import EXTENDS_KEY, Config, load_config, read_cfg

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
PROVENANCE_GLOB = "*.provenance.json"
OUTSIDE = "<outside>"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shown(path: Path, *bases: Path) -> str:
    """``path`` relative to the first of ``bases`` that holds it, else ``<outside>/<name>``."""
    resolved = path.resolve()
    for base in bases:
        if resolved.is_relative_to(base.resolve()):
            return resolved.relative_to(base.resolve()).as_posix()
    return f"{OUTSIDE}/{resolved.name}"


def input_record(cfg: Config, key: str) -> dict[str, object]:
    """One input: relative path, presence, size and sha256. Raises on an ambiguous stem."""
    path = cfg.path(key)
    record: dict[str, object] = {"key": key, "path": shown(path, cfg.root, REPO), "exists": path.is_file()}
    if path.is_file():
        record.update(size_bytes=path.stat().st_size, sha256=sha256(path))
    return record


def provenance_records(cfg: Config, inputs: Sequence[dict[str, object]]) -> list[dict[str, str]]:
    """Every provenance record in a directory that holds a present input, sorted by path."""
    folders = {cfg.path(str(item["key"])).parent for item in inputs if item["exists"]}
    found = sorted({sidecar for folder in folders for sidecar in folder.glob(PROVENANCE_GLOB)})
    return [{"path": shown(sidecar, cfg.root, REPO), "sha256": sha256(sidecar)} for sidecar in found]


def config_chain(cfg: Config, config: Path) -> list[dict[str, str]]:
    """The config and every file it extends, nearest first, each relative to the repository (or the
    workspace, for a workspace outside it)."""
    chain = []
    current: Path | None = config.resolve()
    while current is not None:
        chain.append({"path": shown(current, REPO, cfg.root), "sha256": sha256(current)})
        parent = (read_cfg(current) or {}).get(EXTENDS_KEY)
        current = (current.parent / parent).resolve() if parent else None
    return chain


def installed_packages() -> list[dict[str, str]]:
    """Name and version of every distribution in the running environment, sorted by name."""
    versions = {dist.metadata["Name"].lower(): dist.version for dist in importlib.metadata.distributions()}
    return [{"name": name, "version": versions[name]} for name in sorted(versions)]


def manifest(cfg: Config, config: Path, run_revision: str, script_revision: str) -> dict[str, object]:
    inputs = [input_record(cfg, key) for key in cfg.input_keys()]
    lock = REPO / "uv.lock"
    return {
        "config": shown(config, REPO, cfg.root),
        "config_chain": config_chain(cfg, config),
        "uv_lock_sha256": sha256(lock) if lock.is_file() else None,
        "inputs": inputs,
        "provenance_records": provenance_records(cfg, inputs),
        "python": platform.python_version(),
        "landrelease_version": __version__,
        "packages": installed_packages(),
        "run_revision": run_revision or None,
        "script_revision": script_revision or None,
        "created_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="input_manifest.py", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="the run's config")
    parser.add_argument("--run-revision", default="", help="the revision the run was made with, recorded as given")
    parser.add_argument("--script-revision", default="", help="the revision this script runs from, recorded as given")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        cfg = load_config(args.config)
        payload = manifest(cfg, args.config, args.run_revision, args.script_revision)
        out = cfg.path("metrics").parent / f"input_manifest_{args.config.stem}.json"
        write(out, payload)
    except (OSError, ValueError) as exc:
        log.error("input_manifest: %s", exc)
        return 1
    present = sum(1 for item in payload["inputs"] if item["exists"])
    log.info("%d input(s), %d present -> %s", len(payload["inputs"]), present, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

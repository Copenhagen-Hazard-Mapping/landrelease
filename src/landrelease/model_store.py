# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Model bundles on disk: the one path that pickles a model, and the one that unpickles it.

A bundle is written with a sha256 digest beside it and loaded only if the digest matches, under a
name that must look like a model name and resolve inside the models directory. What it
deliberately does not do: make an untrusted bundle safe - ``joblib.load`` runs code from the file,
and the digest only proves the file is the one this pipeline wrote. It builds no bundle either;
what goes into one is the pipeline's business.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import joblib

from landrelease.config import Config

#: A model artifact is named after a model, never after a path. Validated before the name is
#: joined onto the models directory, so ``--model ../../etc/whatever`` cannot walk out of it.
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

#: Suffix of the digest written beside every ``.joblib``.
DIGEST_SUFFIX = ".sha256"


class ModelIntegrityError(RuntimeError):
    """Raised when a model artifact does not match the digest recorded beside it."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_path(models_dir: Path, model_name: str) -> Path:
    """Resolve ``model_name`` to an artifact path inside ``models_dir``.

    Two independent checks, because either alone is easy to defeat: the name must look like a
    name, and the resolved path must still sit under the models directory. Loading a joblib
    bundle executes whatever is pickled inside it, so the set of files reachable from a CLI
    flag has to be exactly the set of files this pipeline wrote.
    """
    if not MODEL_NAME_RE.fullmatch(model_name or ""):
        raise ValueError(
            f"invalid model name {model_name!r}: expected letters, digits, '_' or '-' (a model name, not a path)"
        )
    base = models_dir.resolve()
    path = (base / f"{model_name}.joblib").resolve()
    if base not in path.parents:
        raise ValueError(f"model {model_name!r} resolves outside {base}")
    return path


def _write_model(bundle: dict[str, Any], path: Path) -> Path:
    """Write a model bundle and record its digest beside it."""
    joblib.dump(bundle, path)
    path.with_suffix(path.suffix + DIGEST_SUFFIX).write_text(f"{_sha256(path)}  {path.name}\n")
    return path


def _load_model(path: Path) -> dict[str, Any]:
    """Load a model bundle, verifying the digest written beside it.

    ``joblib.load`` is ``pickle.load``: it runs code from the file. The digest does not make
    an untrusted artifact safe - it only proves the file is byte-for-byte the one this
    pipeline produced, so a swapped or truncated artifact fails loudly instead of executing.
    An artifact arriving from outside still needs provenance established out of band.
    """
    digest_path = path.with_suffix(path.suffix + DIGEST_SUFFIX)
    if not digest_path.exists():
        raise ModelIntegrityError(
            f"{path.name} has no {DIGEST_SUFFIX} beside it; refusing to unpickle an artifact "
            f"whose origin cannot be checked. Re-run training, or write the digest deliberately "
            f"if you trust this file."
        )
    fields = digest_path.read_text().split()
    recorded = fields[0] if fields else ""
    actual = _sha256(path)
    if recorded != actual:
        raise ModelIntegrityError(
            f"{path.name} does not match its recorded digest "
            f"(expected {recorded[:16]}..., got {actual[:16]}...); refusing to load."
        )
    return joblib.load(path)


def load_model(cfg: Config, model_name: str) -> dict[str, Any]:
    """The final model bundle ``model_name`` of ``cfg``'s run, name- and digest-checked as ``predict`` loads it."""
    return _load_model(_model_path(cfg.path("models"), model_name))

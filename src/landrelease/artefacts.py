# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What every run artefact carries, and how it is written.

The header each metrics artefact shares (run id, operating point, label policy, the inputs it was
computed from with their digests, the caveats), the run's identifiers and timestamps, and the strict
JSON writer that rounds floats on the way out. What it deliberately does not do: compute a metric,
or decide which artefacts a stage writes - that is the pipeline's business.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from landrelease import digest, sampling
from landrelease import evaluation as E
from landrelease import features as F
from landrelease.config import AmbiguousLayerPathError
from landrelease.paths import shown

if TYPE_CHECKING:
    from landrelease.pipeline import Pipeline

log = logging.getLogger(__name__)


#: Stated beside every false-alarm figure this pipeline writes, in one wording.
FAR_UPPER_BOUND = (
    "Both false-alarm figures are an upper bound. Negative labels are not ground truth: ground "
    "outside a recorded hazard polygon may be uncharted contamination rather than clear land, so "
    "a counted false alarm may be a true detection nobody has surveyed yet."
)


#: What `areal_metrics.json` measures, stated in the file. The out-of-fold figures are in `oof_metrics.json`.
AREAL_BASIS = (
    "in-sample: the final model, fitted on every sample, scored against the hazard layer that "
    "supplied its positives - inside known hazards it reflects the training labels, so no figure "
    "here is a detection rate"
)


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat()


def _input_provenance(pipe: Pipeline) -> tuple[dict[str, str | None], dict[str, dict[str, Any]]]:
    """Which file each input key resolved to, and the bytes behind the two that matter.

    Computed once per run and reused, so training two models does not digest the hazard
    layer twice.

    **Every input key appears, and one that resolved to nothing is ``None``.** Omitting it
    would leave a reader unable to tell "this deployment has no conflict data" from "nobody
    looked". A key that cannot be resolved at all - a stem that became ambiguous after the
    run had already read what it needed - is also ``None``, with the reason logged: the run
    genuinely did not read a file for it, and failing an artefact write over a directory
    that changed underneath is the wrong moment to raise.

    Paths come from :meth:`Config.path`, which answers from its resolution cache, so this
    records what the run actually read rather than a second glob that might disagree.

    Rasters declared under ``paths.rasters`` follow the input keys, and only when declared: a
    config without them keeps the record it always had.
    """
    if pipe._input_provenance_cache is not None:
        return pipe._input_provenance_cache

    already = pipe.cfg.resolved_paths()
    resolved: dict[str, str | None] = {}
    digests: dict[str, dict[str, Any]] = {}
    for key in pipe.cfg.input_keys():
        path = already.get(key)
        if path is None:
            # Never resolved during this run, so there is nothing to preserve: look now.
            try:
                candidate = pipe.cfg.path(key)
            except AmbiguousLayerPathError as exc:
                log.warning("input %r cannot be resolved for the record: %s", key, exc)
                resolved[key] = None
                continue
            path = candidate if candidate.exists() else None
        if path is None:
            resolved[key] = None
            continue
        # Relative to the workspace root, never absolute (L-14): the artefacts are shared, and an absolute
        # path carries the home directory. An input outside the root is `<outside>/<name>`.
        resolved[key] = shown(path, pipe.cfg.root)
        # `exists` is checked again only to decide whether the file can still be hashed: a
        # layer read earlier in the run and removed since is still the layer that was read,
        # and recording it as absent would be a lie about what produced these numbers.
        if key in pipe.DIGESTED_INPUTS and path.exists():
            digests[key] = {"size_bytes": path.stat().st_size, "sha256": digest.sha256(path)}

    pipe._input_provenance_cache = (resolved, digests)
    return pipe._input_provenance_cache


def _artefact_header(pipe: Pipeline, run_id: str, threshold: float, risk_thresholds: list[float]) -> dict[str, Any]:
    """What every metrics artefact must carry to be readable on its own.

    Mission principle 2: a metric that does not name the label policy it was produced under
    is not a result. The operating point travels with it for the same reason - a PoD without
    a threshold is not a number anyone can act on.
    """
    resolved, digests = _input_provenance(pipe)
    return {
        "run_id": run_id,
        "created_utc": _now(),
        "landrelease_version": _version(),
        "threshold": float(threshold),
        "risk_thresholds": [float(v) for v in risk_thresholds],
        "flagged_band_min": E.flagged_band_min(threshold, risk_thresholds),
        "positive_label_states": list(pipe.cfg.sampling.positive_label_states),
        # Next to the label policy on purpose: `positive_label_states` governs which hazard
        # records supplied training positives, `hazard_filter` which ones the areal metrics
        # are scored against. They are not the same set, and the header would otherwise
        # imply the label policy applied to both.
        "hazard_filter": pipe.HAZARD_FILTER,
        # Input paths are outside `run_id`: `_development_fingerprint` digests the method,
        # not the data. Two runs can therefore read different files under one identical id,
        # which is exactly what declaring a layer by stem makes possible. Recording the
        # resolution is what closes the hole that resolution opens.
        "resolved_inputs": resolved,
        "input_digests": digests,
        "caveats": [FAR_UPPER_BOUND],
    }


def _write_json(payload: Any, path: Path) -> None:
    """Round, serialise strictly, then write. Never the other way round.

    ``allow_nan=False`` refuses to emit the ``NaN`` and ``Infinity`` literals, which are not
    JSON and which a strict parser on the other end will reject - after the file has been
    handed to a partner. Because the whole string is built before anything is written, a
    refusal leaves no half-written artefact behind. Floats are rounded to
    :data:`ARTEFACT_DECIMALS` on the way out (:func:`_round_floats`) - at the boundary
    only, never in the computation.
    """
    text = json.dumps(_round_floats(payload), indent=2, default=_json_default, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _run_stamp() -> str:
    """UTC, whole seconds, ISO 8601 basic form with a trailing ``Z`` - e.g. ``20260908T103818Z``.

    Microseconds and a ``+00:00`` offset add nothing to an identifier and make it awkward to
    quote, sort by eye, or paste into a file name.
    """
    return _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def _label_state_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Positives broken down by the evidence behind them, so a metric can be read in context."""
    if sampling.LABEL_STATE_COL not in frame.columns:
        return {}
    positives = frame[frame[sampling.LABEL_COL] == 1]
    return {str(k): int(v) for k, v in positives[sampling.LABEL_STATE_COL].value_counts().items()}


#: Decimal places every float is rounded to when it is written to an artefact.
ARTEFACT_DECIMALS = 6


def _round_floats(value: Any) -> Any:
    """Round every float in a payload, uniformly, as the last step before serialisation.

    Two figures that are equal in principle can differ in the fifteenth decimal for no better
    reason than the order the floating-point additions happened in - the clipped hazard area
    is summed cell by cell, the total is one polygon operation. Printing that difference
    invites a reader to look for meaning in noise. Six decimals is finer than anything here is
    measured to: a square metre in km2 is 1e-6.

    One rule for every float, not a list of keys to treat specially, so a field added later
    cannot be forgotten. The rounding happens **only on the way out**: nothing computed from
    these values is ever rounded, and the ordering of a ranking is fixed before this runs.
    """
    if isinstance(value, float):
        return round(value, ARTEFACT_DECIMALS)
    if isinstance(value, dict):
        return {k: _round_floats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(v) for v in value]
    if isinstance(value, np.floating):
        return round(float(value), ARTEFACT_DECIMALS)
    return value


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if np.isfinite(value) else str(value)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, F.FeatureSpec):
        return {"numeric": obj.numeric, "categorical": obj.categorical}
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


#: Distributions whose versions decide what a model resolved to: an unnamed parameter is the library's default.
LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "catboost", "optuna")


def library_versions() -> dict[str, str]:
    """The installed version of each of :data:`LIBRARIES`; a library that is not installed is left out."""
    import importlib.metadata

    versions: dict[str, str] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue  # an optional extra not installed: nothing built with it, so nothing to record
    return versions


def _version() -> str:
    from landrelease import __version__

    return __version__

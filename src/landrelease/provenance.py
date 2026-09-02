# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Data provenance enforcement.

Fabricated hazard data is more dangerous than missing hazard data: a missing layer
stops the pipeline, a fabricated one produces a plausible risk map over places nobody
surveyed. This module makes that failure mode loud.

Four rules, all of them hard errors rather than warnings:

1. **Every hazard dataset must declare its provenance.** ``dataProvenance`` is either
   ``real`` or ``synthetic``. A missing value is an error - there is no default, because
   the safe default and the convenient default point in opposite directions.
2. **Synthetic data raises.** Any record ID matching ``^SYN-``, or any input path
   containing ``synthetic``, or a declared provenance of ``synthetic``, raises
   :class:`SyntheticDataError`.
3. **The override is not configurable.** ``allow_synthetic=True`` is a keyword-only
   argument that must be typed at the call site. It is deliberately impossible to set from
   a YAML file, an environment variable or a mapping dict: :func:`require_provenance`
   rejects a config that even mentions it. A guard that can be switched off by editing a
   config file is not a guard, because the config is exactly what a careless refactor
   changes.
4. **Real data is not overwritten by fabricated data.** The mirror of rule 2:
   :class:`RealDataOverwriteError` stops the synthetic scene generator writing over a layer
   that declares ``real`` provenance. Rule 2 protects a *conclusion* from fabricated input;
   this protects the *evidence* from being destroyed, which is the less recoverable of the
   two. Its override is call-site only for the same reason rule 3 gives.

The rules are intentionally over-broad. A real dataset that happens to live under a path
containing the word "synthetic", or whose IDs begin with ``SYN-``, will be refused. That is
the correct trade: the cost of a false positive is a one-line explicit override, and the
cost of a false negative is a fabricated minefield map.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

#: Property every hazard dataset must carry, in its mapping YAML and in its output.
PROVENANCE_FIELD = "dataProvenance"

REAL = "real"
SYNTHETIC = "synthetic"
VALID_PROVENANCE = (REAL, SYNTHETIC)

#: Record-ID prefix used by the fabricated MineHazard datasets (``SYN-HA-6237``).
SYNTHETIC_ID_PATTERN = re.compile(r"^\s*SYN[-_]", re.IGNORECASE)

#: Any path component containing this substring is treated as synthetic.
SYNTHETIC_PATH_PATTERN = re.compile(r"synthetic", re.IGNORECASE)

#: Keys that must never appear in a config file - the override is call-site only.
FORBIDDEN_CONFIG_KEYS = ("allow_synthetic", "allowSynthetic", "allow-synthetic")

#: Entity types for which declaring provenance is mandatory. A fabricated road is a
#: nuisance; a fabricated hazard area sends a clearance team to the wrong field.
HAZARD_TYPE_PATTERN = re.compile(r"hazard", re.IGNORECASE)

#: How many offending IDs to name in an error message before truncating.
_MAX_REPORTED = 5


class ProvenanceError(ValueError):
    """Raised when provenance is missing, invalid, or smuggled in through a config."""


class SyntheticDataError(ProvenanceError):
    """Raised when synthetic data reaches a path that has not explicitly opted in."""


class RealDataOverwriteError(ProvenanceError):
    """Raised when fabricated data is about to be written over data that is not fabricated.

    The mirror image of :class:`SyntheticDataError`. That one stops fabricated data being
    *read* as if it were evidence; this one stops evidence being *destroyed* by fabricated
    data. The second failure is the worse of the two: a refused read is an error message,
    an overwritten hazard layer is a corpus that has to be re-imported from source documents
    - and a scene that still looks entirely plausible until someone checks.
    """


def _describe(items: Sequence[str]) -> str:
    shown = list(items)[:_MAX_REPORTED]
    suffix = f" (+{len(items) - len(shown)} more)" if len(items) > len(shown) else ""
    return ", ".join(repr(s) for s in shown) + suffix


def reject_config_override(config: Mapping[str, Any], source: str = "config") -> None:
    """Refuse a config that tries to carry the synthetic override.

    Checked separately from :func:`require_provenance` so it can be applied to any mapping -
    a YAML file, a CLI namespace, a nested block - not just to ones declaring provenance.
    """
    present = [key for key in FORBIDDEN_CONFIG_KEYS if key in config]
    if present:
        raise ProvenanceError(
            f"{source}: {_describe(present)} must not be set from configuration. "
            "Allowing synthetic data is a call-site decision and has to be passed "
            "explicitly as allow_synthetic=True in code."
        )


def require_provenance(config: Mapping[str, Any], source: str = "config") -> str:
    """Return the declared provenance, raising if it is missing or invalid.

    ``config`` is normally a parsed mapping YAML. The function also rejects a config that
    tries to set the synthetic override, so a single call covers both rules.
    """
    reject_config_override(config, source)
    if PROVENANCE_FIELD not in config:
        raise ProvenanceError(
            f"{source}: missing required field {PROVENANCE_FIELD!r}. "
            f"Every hazard dataset must declare one of {list(VALID_PROVENANCE)}; "
            "there is no default."
        )
    value = config[PROVENANCE_FIELD]
    if value is None or str(value).strip() == "":
        raise ProvenanceError(f"{source}: {PROVENANCE_FIELD!r} is empty; expected one of {list(VALID_PROVENANCE)}")
    normalised = str(value).strip().lower()
    if normalised not in VALID_PROVENANCE:
        raise ProvenanceError(
            f"{source}: {PROVENANCE_FIELD}={value!r} is not valid; expected one of {list(VALID_PROVENANCE)}"
        )
    return normalised


def path_looks_synthetic(path: str | Path) -> bool:
    """True if any part of ``path`` contains 'synthetic' (case-insensitive)."""
    return bool(SYNTHETIC_PATH_PATTERN.search(str(path)))


def synthetic_ids(ids: Iterable[Any]) -> list:
    """Every ID matching the synthetic prefix, in input order."""
    out = []
    for value in ids:
        if value is None:
            continue
        if SYNTHETIC_ID_PATTERN.match(str(value)):
            out.append(str(value))
    return out


def declares_real(values: Iterable[Any]) -> bool:
    """True when any value in ``values`` declares :data:`REAL` provenance.

    Deliberately an *any* rather than an *all*: a layer that is even partly real evidence is
    not something to write over. Normalisation matches :func:`require_provenance`, so
    ``"Real"`` and ``" real "`` count exactly as ``"real"`` does.
    """
    for value in values:
        if value is None:
            continue
        if str(value).strip().lower() == REAL:
            return True
    return False


def requires_provenance(entity_type: Optional[str]) -> bool:
    """True when this NGSI-LD entity type must declare provenance."""
    return bool(entity_type and HAZARD_TYPE_PATTERN.search(str(entity_type)))


def synthetic_reasons(
    *,
    provenance: Optional[str] = None,
    path: Optional[str | Path] = None,
    ids: Optional[Iterable[Any]] = None,
    source: str = "dataset",
) -> List[str]:
    """Every reason to believe this dataset is fabricated, as human-readable strings.

    Does not raise, so a reporting caller (``validate.py``) can print all of them and decide
    the exit code itself. :func:`guard` is this plus a raise.
    """
    reasons: List[str] = []
    if provenance is not None:
        normalised = str(provenance).strip().lower()
        if normalised not in VALID_PROVENANCE:
            raise ProvenanceError(
                f"{source}: {PROVENANCE_FIELD}={provenance!r} is not valid; expected one of {list(VALID_PROVENANCE)}"
            )
        if normalised == SYNTHETIC:
            reasons.append(f"declared {PROVENANCE_FIELD}={SYNTHETIC!r}")
    if path is not None and path_looks_synthetic(path):
        reasons.append(f"input path contains 'synthetic': {str(path)!r}")
    if ids is not None:
        offenders = synthetic_ids(ids)
        if offenders:
            reasons.append(f"{len(offenders)} record ID(s) match '^SYN-': {_describe(offenders)}")
    return reasons


def frame_id_values(frame, id_column: Optional[str] = None, source: str = "dataset") -> List[Any]:
    """Values to scan for the synthetic marker.

    With no ``id_column`` this returns every non-geometry cell. That breadth is deliberate:
    the fabricated datasets carry their ``SYN-`` marker in whichever column happens to be
    their key (``polyId``, ``kmzId``, ``globalid``, ...), and there is no dtype filter because
    on pandas builds that give string columns a ``str`` dtype an object-only scan inspects
    nothing and reports success.
    """
    if id_column is not None:
        if id_column not in frame.columns:
            raise ProvenanceError(f"{source}: id column {id_column!r} not found in {list(frame.columns)}")
        return frame[id_column].tolist()
    geometry_column = getattr(getattr(frame, "geometry", None), "name", None)
    values: List[Any] = []
    for column in frame.columns:
        if column == geometry_column:
            continue
        values.extend(frame[column].tolist())
    return values


def guard(
    *,
    provenance: Optional[str] = None,
    path: Optional[str | Path] = None,
    ids: Optional[Iterable[Any]] = None,
    source: str = "dataset",
    allow_synthetic: bool = False,
) -> Dict[str, Any]:
    """Raise :class:`SyntheticDataError` if anything about this dataset looks fabricated.

    All three signals are evaluated before raising, so the error names every reason at once
    rather than making the caller fix them one at a time. Returns a findings dict when the
    dataset passes (or when ``allow_synthetic`` is set), which callers can log.

    ``allow_synthetic`` is keyword-only by construction: there is no positional form, and
    :func:`require_provenance` refuses a config that tries to supply it.
    """
    reasons = synthetic_reasons(provenance=provenance, path=path, ids=ids, source=source)
    findings: Dict[str, Any] = {
        "source": source,
        "allow_synthetic": bool(allow_synthetic),
        "reasons": reasons,
    }
    if provenance is not None:
        findings["provenance"] = str(provenance).strip().lower()
    if path is not None:
        findings["path"] = str(path)
    if ids is not None:
        findings["n_synthetic_ids"] = len(synthetic_ids(ids))

    if reasons and not allow_synthetic:
        raise SyntheticDataError(
            f"{source}: refusing to use synthetic data - "
            + "; ".join(reasons)
            + ". If this is deliberate, pass allow_synthetic=True explicitly at the call site "
            "(it cannot be set from a config file)."
        )
    return findings


def guard_frame(
    frame,
    *,
    provenance: Optional[str] = None,
    path: Optional[str | Path] = None,
    id_column: Optional[str] = None,
    source: str = "dataset",
    allow_synthetic: bool = False,
) -> Dict[str, Any]:
    """:func:`guard` for a (Geo)DataFrame; see :func:`frame_id_values` for what is scanned."""
    return guard(
        provenance=provenance,
        path=path,
        ids=frame_id_values(frame, id_column, source),
        source=source,
        allow_synthetic=allow_synthetic,
    )

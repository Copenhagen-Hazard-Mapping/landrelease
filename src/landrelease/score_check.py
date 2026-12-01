# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Compare two runs' per-row scores, one model at a time, rows matched by their key.

Built for the pinning comparison (owner, 2026-11-24, ``scripts/compare_metrics.py --config-a --config-b``). A random
forest on all cores sums its trees in thread order, so its scores differ between runs by about 2e-16; that moves
ties and thresholds, and with them metrics by any amount. Checking the scores themselves shows whether that is all
that happened:

* the random forest's scores must agree within :data:`TOLERANCE`; every other model's must be bit-identical;
* rows are matched by their key (:data:`FILES`), never by position; a key on one side only, a duplicated key, or a
  model on one side only fails the file;
* a score missing (NaN) on both sides is equal; on one side only it is a differing row.

Each file is read one model at a time (a row filter on ``model``), so memory holds two copies of one model's keys
and scores, not the file. A file missing on a side, or lacking a column, is reported and not compared: the JSON
artefacts computed from it (:data:`SOURCES`) then fall back to the comparison's bounds.

What is printed is counts and differences per file and model; never a key, a coordinate or a path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

FOREST = "random_forest"
#: The forest's scores may differ by at most this much; every other model's not at all.
TOLERANCE = 1e-12
#: Score file (its path key) -> its key column and score column.
FILES = {
    "oof_predictions": ("sample_id", "probability"),
    "final_surface": ("cell_id", "score"),
    "oof_surface": ("cell_id", "score"),
}
#: JSON artefact (its path key) -> the score files it is computed from (``oof_metrics.report`` reads both of its).
SOURCES = {
    "metrics": ("oof_predictions",),
    "oof_metrics": ("oof_surface", "oof_predictions"),
    "areal_metrics": ("final_surface",),
}
MODEL_COL = "model"


@dataclass(frozen=True)
class ModelResult:
    model: str
    rows: int
    differing: int
    nan_one_side: int
    largest: float
    only_a: int
    only_b: int
    duplicated: int

    @property
    def held(self) -> bool:
        return not (self.differing or self.only_a or self.only_b or self.duplicated)


@dataclass(frozen=True)
class FileResult:
    name: str
    #: Why the file was not compared; ``None`` when it was.
    not_compared: str | None = None
    models: list[ModelResult] = field(default_factory=list)
    models_only_a: list[str] = field(default_factory=list)
    models_only_b: list[str] = field(default_factory=list)

    @property
    def compared(self) -> bool:
        return self.not_compared is None

    @property
    def held(self) -> bool:
        one_sided = self.models_only_a or self.models_only_b
        return self.compared and not one_sided and all(m.held for m in self.models)


def check_file(name: str, path_a: Path, path_b: Path) -> FileResult:
    """Compare one score file of two runs, model by model."""
    key, score = FILES[name]
    reason = _not_comparable(path_a, path_b, (key, score, MODEL_COL))
    if reason is not None:
        return FileResult(name, not_compared=reason)
    models_a, models_b = _models(path_a), _models(path_b)
    results = []
    for model in sorted(models_a & models_b):
        a = _read_model(path_a, key, score, model)
        b = _read_model(path_b, key, score, model)
        results.append(compare_model(model, a, b))
    return FileResult(name, None, results, sorted(models_a - models_b), sorted(models_b - models_a))


def _not_comparable(path_a: Path, path_b: Path, columns: tuple[str, ...]) -> str | None:
    missing = [side for side, path in (("a", path_a), ("b", path_b)) if not path.is_file()]
    if missing:
        return f"missing in {' and '.join(missing)}"
    for side, path in (("a", path_a), ("b", path_b)):
        names = set(pq.ParquetFile(path).schema_arrow.names)
        lacking = [column for column in columns if column not in names]
        if lacking:
            return f"{side} lacks column {', '.join(lacking)}"
    return None


def _models(path: Path) -> set[str]:
    """The file's models, read one row group at a time."""
    found: set[str] = set()
    for batch in pq.ParquetFile(path).iter_batches(columns=[MODEL_COL]):
        found.update(str(v) for v in pc.unique(batch.column(0)).to_pylist())
    return found


def _read_model(path: Path, key: str, score: str, model: str) -> tuple[np.ndarray, np.ndarray]:
    """One model's keys and scores, the file filtered on ``model`` as it is read."""
    table = pq.read_table(path, columns=[key, score], filters=[(MODEL_COL, "==", model)])
    keys = table.column(key).to_numpy()
    scores = table.column(score).cast("float64").to_numpy(zero_copy_only=False)
    return keys, scores


def compare_model(model: str, a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> ModelResult:
    """One model's scores on both sides, matched by key."""
    (keys_a, scores_a), (keys_b, scores_b) = a, b
    duplicated = (len(keys_a) - len(np.unique(keys_a))) + (len(keys_b) - len(np.unique(keys_b)))
    common, at_a, at_b = np.intersect1d(keys_a, keys_b, assume_unique=False, return_indices=True)
    x, y = scores_a[at_a], scores_b[at_b]
    nan_x, nan_y = np.isnan(x), np.isnan(y)
    one_side = nan_x != nan_y
    both = ~(nan_x | nan_y)
    gap = np.abs(x[both] - y[both])
    beyond = gap > TOLERANCE if model == FOREST else x[both] != y[both]
    return ModelResult(
        model=model,
        rows=len(common),
        differing=int(beyond.sum() + one_side.sum()),
        nan_one_side=int(one_side.sum()),
        largest=float(gap.max()) if len(gap) else 0.0,
        only_a=len(np.setdiff1d(keys_a, common)),
        only_b=len(np.setdiff1d(keys_b, common)),
        duplicated=int(duplicated),
    )


def lines(result: FileResult) -> list[str]:
    """The printed lines of one file: one per model, or the reason it was not compared."""
    if not result.compared:
        return [f"score check {result.name}: {result.not_compared}; not compared"]
    out = []
    for side, models in (("a", result.models_only_a), ("b", result.models_only_b)):
        if models:
            out.append(f"score check {result.name}: models only in {side}: {', '.join(models)}; FAILED")
    for m in result.models:
        rule = f"within {TOLERANCE:g}" if m.model == FOREST else "bit-identical"
        out.append(
            f"score check {result.name} {m.model}: rows {m.rows} matched by key ({rule}); differing rows {m.differing} "
            f"(missing score on one side {m.nan_one_side}); largest difference {m.largest:.3g}; "
            f"keys only in a {m.only_a}, keys only in b {m.only_b}, duplicated keys {m.duplicated}; "
            f"{'held' if m.held else 'FAILED'}"
        )
    return out


def fallback(artefact: str, results: dict[str, FileResult]) -> str | None:
    """Why ``artefact``'s forest values fall back to the bounds, or ``None`` when every source held."""
    reasons = [
        f"{name} {results[name].not_compared}" if not results[name].compared else f"{name} failed"
        for name in SOURCES[artefact]
        if not results[name].held
    ]
    return "; ".join(reasons) or None

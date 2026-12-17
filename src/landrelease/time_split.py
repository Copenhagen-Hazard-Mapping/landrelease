# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""The test by time (owner, 2026-12-09): ``landrelease time-split --cut-year Y``. The question: can the model point
to ground that was contaminated but not yet cleared at the cut, and does it add anything to a plain distance to the
known sites? The measures are :mod:`landrelease.time_metrics`'.

**Who plays which part** (:func:`roles`), from each record's year (:mod:`landrelease.record_years`, the year clearance
started), its ``label_state`` and the run's ``sampling.positive_label_states``:

* ``train``: a positive record dated up to the cut year (the cut year included);
* ``test``: a positive record dated after it;
* ``known``: any other record dated up to the cut (released land, say): the sampler knows it as the run's does;
* ``later``: any other record dated after the cut: unknown at the cut, neither trained on nor tested;
* ``excluded``: an undated record, of any state, and a record of state ``unknown``: neither trained on nor tested,
  and its ground taken out of the ranked ground.

**The sampler** runs as the run's (``sampling.build_samples``, the run's settings and seed) on the ``train`` and
``known`` records alone: positives, hard-negative rings, the exclusion buffer and released land are drawn as if
later and undated records did not exist, so a negative may fall on a later site, as it would in real use. The
features are computed at the new points (``features.build_features``); the cells are the run's cell-feature cache.

**The negatives** (``--negatives``, owner 2026-12-10), for this command only, the config file untouched
(:func:`sampling_variant`): ``as-configured`` (the default) samples as the run does; ``random`` draws every negative
of the strategy's quota at random (under ``hybrid``, ``random_fraction`` 1; under ``hard``, strategy ``random``);
``far-rings`` keeps the hard negatives on the largest configured ring only (``ring_line`` mode alone: in ``annulus``
mode the one ring left would reach to the records), the random share as configured. The number of negatives stays
the same: the positives are drawn first, from the same records and seed, so they are the same points, and the quota
is their number times ``negatives_per_positive`` in every variant; released land (``zero_land_fraction``) is drawn on
top as configured. A ring or area too small for its quota leaves the sampler's shortfall warning, and the counts by
source are printed and written.

**The guard** (:func:`require_known_at_cut`) fails the command when a record key of a sample, or a record of the
distance, is anything but ``train`` (positives, the distance) or ``train``/``known`` (any other key).

**forest_static**: the forest without the columns of the rasters named ``ndvi*`` and ``lulc*`` and of the incident
layers, measured after the cut year; listed by name in the output. The incident layers are the built-in names
(:data:`INCIDENT_LAYERS`) and those a config adds, ``time_split: {incident_layers: [<layer>, ...]}``
(:func:`incident_layers`); any other layer, one of recorded incidents included, counts as static.

**A config made for one cut year** (owner, 2026-12-10): a config whose layers hold what was known up to a year
states it, ``time_split: {cut_year: 2014}``; the command then refuses any other ``--cut-year``
(:func:`configured_cut_year`). The block, with either key or both, is read here only: no fingerprint, cache key or
stage sees it.

Nothing of the run is written: the output is its own folder, ``<repeats>/../time_split/<set name>``, refused when it
exists, and the command prints counts and figures only.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from landrelease import cell_features as CF
from landrelease import features as F
from landrelease import record_years as RY
from landrelease import records, repeats, sampling
from landrelease import time_metrics as TM
from landrelease import time_zones as TZ
from landrelease.config import Config, LayerCfg, load_config
from landrelease.models import build_model
from landrelease.pipeline import Pipeline
from landrelease.repeat_summary import _num, _row

log = logging.getLogger(__name__)

TRAIN, TEST, KNOWN, LATER, EXCLUDED = "train", "test", "known", "later", "excluded"
ROLES = (TRAIN, TEST, KNOWN, LATER, EXCLUDED)
#: The parts a sample's record key may belong to: the guard's, fixed here, whatever the sampler is given.
ALLOWED = (TRAIN, KNOWN)
UNKNOWN_STATE = "unknown"
#: Vector layers that record incidents, by the names the shipped method configs give them; their columns are left
#: out of forest_static. A config names further ones under ``time_split.incident_layers`` (:func:`incident_layers`).
INCIDENT_LAYERS = ("conflicts", "aoav_mine", "aoav_any")
STATIC_RASTER_PREFIXES = ("ndvi", "lulc")
FOLDER, DOCUMENT, SAMPLES, PARTS = "time_split", "time_split.json", "samples.parquet", "roles.parquet"
#: 2 (owner, 2026-12-10): the negatives' variant, the zones, ``zoned``; ``combined`` left out of the pairs.
#: 3 (owner, 2026-12-10, later): each zone's figures per seed as well, for ``time-split-pair``.
SCHEMA = "landrelease/time_split/3"
#: The config block: the cut year a config is made for (:func:`configured_cut_year`) and the incident layers it adds
#: (:func:`incident_layers`).
CONFIG_KEY, CUT_YEAR_KEY, INCIDENT_KEY = "time_split", "cut_year", "incident_layers"
AS_CONFIGURED, RANDOM_NEGATIVES, FAR_RINGS = "as-configured", "random", "far-rings"
NEGATIVES = (AS_CONFIGURED, RANDOM_NEGATIVES, FAR_RINGS)


class LeakError(ValueError):
    """A later or undated record entered the sampling or the distance."""


def roles(states: np.ndarray, positive: np.ndarray, years: pd.Series | np.ndarray, cut: int) -> np.ndarray:
    """Each record's part (see the module's docstring)."""
    states = np.asarray(states, dtype=object)
    positive = np.asarray(positive, dtype=bool)
    year = pd.array(years, dtype="Int64")
    dated = ~np.asarray(pd.isna(year))
    early = dated & (np.asarray(year.fillna(cut + 1)) <= cut)
    out = np.full(len(states), LATER, dtype=object)
    out[early] = KNOWN
    out[early & positive] = TRAIN
    out[dated & ~early & positive] = TEST
    out[~dated | (states == UNKNOWN_STATE)] = EXCLUDED
    return out


def sampler_roles() -> tuple[str, ...]:
    """The parts the sampler is given."""
    return (TRAIN, KNOWN)


def require_known_at_cut(samples: pd.DataFrame, parts: dict[str, str], distance_ids: Iterable[str]) -> None:
    """Fail when a sample names a record not known at the cut, a positive one not trained on, or the distance one."""
    keys = samples[sampling.RECORDS_COL]
    named = {str(k) for row in keys for k in (row if row is not None else ())}
    unknown_at_cut = named - {r for r, p in parts.items() if p in ALLOWED}
    if unknown_at_cut:
        raise LeakError(f"{len(unknown_at_cut)} later, test or undated record(s) entered the sampling")
    positive = samples[sampling.LABEL_COL].to_numpy() == 1
    from_positives = {str(k) for row in keys[positive] for k in (row if row is not None else ())}
    if any(parts.get(r) != TRAIN for r in from_positives):
        raise LeakError("a positive sample was drawn from a record that is no training record")
    if any(parts.get(str(r)) != TRAIN for r in distance_ids):
        raise LeakError("a record other than a training record entered the distance")


def sampling_variant(cfg: Config, variant: str) -> Config:
    """``cfg`` with the negatives of ``variant`` (see the module's docstring); ``cfg`` itself as configured."""
    s = cfg.sampling
    if variant == AS_CONFIGURED:
        return cfg
    if variant == RANDOM_NEGATIVES:
        changed = {"random_fraction": 1.0} if s.strategy == sampling.HYBRID else {"strategy": sampling.RANDOM}
    elif variant == FAR_RINGS:
        if s.hard_mode != "ring_line":
            raise ValueError("--negatives far-rings needs sampling.hard_mode ring_line")
        changed = {"hard_buffers_m": [max(float(b) for b in s.hard_buffers_m)]}
    else:
        raise ValueError(f"--negatives must be one of {', '.join(NEGATIVES)}, got {variant!r}")
    return dataclasses.replace(cfg, sampling=dataclasses.replace(s, **changed))


def _negatives(cfg: Config, variant: str) -> dict:
    s = sampling_variant(cfg, variant).sampling
    random_share = {sampling.RANDOM: 1.0, sampling.HARD: 0.0}.get(s.strategy, s.random_fraction)
    hard = [] if random_share >= 1.0 else [float(b) for b in s.hard_buffers_m]
    return {"variant": variant, "strategy": s.strategy, "random_fraction": random_share, "hard_buffers_m": hard}


# --------------------------------------------------------------------------- the run's parts


def read_hazards(cfg: Config) -> gpd.GeoDataFrame:
    """The run's hazard layer in its metric CRS, as the sampler reads it."""
    return sampling._read_hazards(cfg)


def output_dir(cfg: Config, name: str) -> Path:
    return cfg.path("repeats").parent / FOLDER / name


def _layer_columns(layer: LayerCfg) -> list[str]:
    return [F.dist_column(layer), *layer.value_fields, *([F.cat_column(layer)] if layer.type_field else [])]


def static_columns(cfg: Config) -> tuple[list[str], list[str]]:
    """The forest's columns kept and dropped for forest_static, in the set's order."""
    incident = incident_layers(cfg)
    later = {c for layer in cfg.features.layers if layer.name in incident for c in _layer_columns(layer)}
    later |= {r.name for r in cfg.features.rasters if r.name.startswith(STATIC_RASTER_PREFIXES)}
    columns = F.feature_spec(cfg, cfg.features.feature_set).columns
    return [c for c in columns if c not in later], [c for c in columns if c in later]


def _years(cfg: Config, hazards: gpd.GeoDataFrame, path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    ids = records.record_ids(hazards)
    table = RY.read(path)
    if set(table["record_id"]) != set(ids) or len(table) != len(ids):
        raise ValueError("the record-year table was made from another hazard layer; run record-years for this run")
    return ids, table.set_index("record_id").loc[ids].reset_index()


def _training_rows(cfg: Config, layer: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    samples = sampling.build_samples(cfg, layer)
    spec = F.feature_spec(cfg, cfg.features.feature_set)
    clean = Pipeline(cfg)._usable_rows(F.build_features(cfg, samples), spec)
    return samples, clean


def _scene(cfg: Config, geoms: dict[str, np.ndarray], tested: pd.DataFrame, clean: pd.DataFrame) -> TM.Scene:
    grid = repeats._cached_grid(cfg)
    feats = CF.load(cfg)[1]
    spec = F.feature_spec(cfg, cfg.features.feature_set)
    kept, dropped = static_columns(cfg)
    return TM.Scene(
        x=grid["x"].to_numpy(dtype="float64"),
        y=grid["y"].to_numpy(dtype="float64"),
        step_m=float(cfg.predict.grid_resolution_m),
        features=feats,
        usable=feats[spec.columns].notna().any(axis=1).to_numpy(),
        population=feats["population"].to_numpy(dtype="float64") if "population" in feats.columns else None,
        train=geoms[TRAIN],
        test=geoms[TEST],
        excluded=geoms[EXCLUDED],
        test_years=tested["record_year"].to_numpy(dtype="float64", na_value=np.nan),
        test_devices=tested["record_devices"].to_numpy(dtype="float64", na_value=np.nan),
        samples=clean,
        columns=spec.columns,
        static_columns=kept if dropped and kept else None,
    )


@dataclasses.dataclass(frozen=True)
class Request:
    config: Path
    record_years: Path
    cut_year: int
    seeds: tuple[int, ...]
    set_name: str
    bootstrap_seed: int = 42
    draws: int = 1000
    negatives: str = AS_CONFIGURED
    zone_edges: tuple[float, ...] = TM.EDGES_M


def _config_block(cfg: Config) -> dict:
    """The config's ``time_split`` block, empty when unset; a block that is not a mapping of known keys is refused."""
    block = cfg.raw.get(CONFIG_KEY)
    if block is None:
        return {}
    if not isinstance(block, dict) or not block or not set(block) <= {CUT_YEAR_KEY, INCIDENT_KEY}:
        raise ValueError(f"{CONFIG_KEY}: {CUT_YEAR_KEY}, {INCIDENT_KEY} or both expected")
    return block


def configured_cut_year(cfg: Config) -> int | None:
    """The cut year the config is made for (``time_split.cut_year``), or ``None``; a malformed block is refused."""
    block = _config_block(cfg)
    if CUT_YEAR_KEY not in block:
        return None
    year = block[CUT_YEAR_KEY]
    if type(year) is not int:  # a bool is an int to isinstance, not a year
        raise ValueError(f"{CONFIG_KEY}.{CUT_YEAR_KEY} must be a whole year, got {year!r}")
    return year


def incident_layers(cfg: Config) -> frozenset[str]:
    """The layers whose columns forest_static leaves out: :data:`INCIDENT_LAYERS` and ``time_split.incident_layers``.

    Each added name must be a layer of the config: a misspelt one would leave its layer in forest_static unnoticed.
    """
    added = _config_block(cfg).get(INCIDENT_KEY, [])
    if not isinstance(added, list) or not all(isinstance(name, str) and name for name in added):
        raise ValueError(f"{CONFIG_KEY}.{INCIDENT_KEY} must be a list of layer names, got {added!r}")
    unknown = sorted(set(added) - {layer.name for layer in cfg.features.layers})
    if unknown:
        raise ValueError(f"{CONFIG_KEY}.{INCIDENT_KEY} names no layer of this config: {', '.join(unknown)}")
    return frozenset(INCIDENT_LAYERS) | frozenset(added)


def _check(request: Request, cfg: Config) -> Path:
    out = output_dir(cfg, request.set_name)
    if out.exists():
        raise FileExistsError(f"time-split set {request.set_name!r} exists already")
    made_for = configured_cut_year(cfg)
    if made_for is not None and made_for != request.cut_year:
        raise ValueError(
            f"this config is made for cut year {made_for} ({CONFIG_KEY}.{CUT_YEAR_KEY}), not {request.cut_year}"
        )
    incident_layers(cfg)
    sampling_variant(cfg, request.negatives)
    TZ.check_edges(request.zone_edges)
    if not request.seeds or len(set(request.seeds)) != len(request.seeds):
        raise ValueError("--seeds: one or more seeds, none twice")
    if request.bootstrap_seed not in request.seeds:
        raise ValueError(f"the bootstrap's seed {request.bootstrap_seed} is not among --seeds")
    return out


def run(request: Request) -> list[str]:
    """The test by time for one run and cut year; returns the lines to print. Writes only its own folder."""
    cfg = load_config(request.config)
    out = _check(request, cfg)
    hazards = read_hazards(cfg)
    ids, years = _years(cfg, hazards, request.record_years)
    states = sampling.hazard_label_states(hazards).to_numpy(dtype=object)
    positive = sampling.positive_source_mask(hazards, cfg.sampling.positive_label_states).to_numpy()
    part = roles(states, positive, years["record_year"], request.cut_year)
    keyed = hazards.assign(**{records.RECORD_ID_COL: ids})  # a subset keys its records as the whole layer does
    samples, clean = _training_rows(sampling_variant(cfg, request.negatives), keyed[np.isin(part, sampler_roles())])
    require_known_at_cut(samples, dict(zip(ids, part, strict=True)), ids[part == TRAIN])
    geoms = {p: np.asarray(hazards.geometry.to_numpy()[part == p], dtype=object) for p in ROLES}
    scene = _scene(cfg, geoms, years[part == TEST], clean)

    def factory(seed: int, columns: list[str]):
        seeded = repeats.repeat_config(cfg, repeats.SEEDED, seed, [TM.FOREST])
        return build_model(seeded, TM.FOREST, cfg.features.feature_set, columns)

    seeds, edges = list(request.seeds), request.zone_edges
    document = TZ.run(scene, seeds, factory, request.bootstrap_seed, request.draws, edges)
    head = {"schema": SCHEMA, "cut_year": request.cut_year, "seeds": seeds}
    document = head | {"negatives": _negatives(cfg, request.negatives), **document}
    document["counts"] |= {"records": {p: int((part == p).sum()) for p in ROLES}, **_sample_counts(clean)}
    document["static_dropped"] = static_columns(cfg)[1] if scene.static_columns else []
    document["label_policy"] = list(cfg.sampling.positive_label_states or [])
    document["hazard_filter"] = "train: positive records dated up to the cut; test: positive records dated after it"
    _write(out, document, samples, pd.DataFrame({"record_id": ids, "role": part, "record_year": years["record_year"]}))
    return lines(document, request.set_name)


def _sample_counts(clean: pd.DataFrame) -> dict[str, int]:
    labels = clean[sampling.LABEL_COL].to_numpy()
    sources = clean[sampling.SOURCE_COL].astype(str).value_counts().sort_index()
    return {
        "samples_positive": int((labels == 1).sum()),
        "samples_negative": int((labels == 0).sum()),
        "samples_by_source": {str(k): int(v) for k, v in sources.items()},
    }


def _write(out: Path, document: dict, samples: gpd.GeoDataFrame, parts: pd.DataFrame) -> None:
    out.mkdir(parents=True)
    (out / DOCUMENT).write_text(json.dumps(document, indent=2))
    pd.DataFrame(samples.drop(columns="geometry")).to_parquet(out / SAMPLES, index=False)
    parts.to_parquet(out / PARTS, index=False)


# --------------------------------------------------------------------------- what is printed


def _cells(values: Sequence[float | None]) -> list[str]:
    return [_num(v) for v in values]


def lines(doc: dict, name: str) -> list[str]:
    """Counts and figures only: no path, id, coordinate or place."""
    c = doc["counts"]
    parts = ", ".join(f"{p} {n}" for p, n in c["records"].items())
    sources = ", ".join(f"{s} {n}" for s, n in c["samples_by_source"].items())
    out = [
        f"time split {name}: cut year {doc['cut_year']}; seeds {', '.join(map(str, doc['seeds']))}",
        f"records by part: {parts}",
        _negatives_line(doc["negatives"]),
        f"training samples: {c['samples_positive']} positive, {c['samples_negative']} negative; by source: {sources}",
        (
            f"ranked cells {c['ranked_cells']}; test records {c['test_records']} ({c['test_records_with_ground']} "
            f"with ground left), sites {c['test_sites']} ({c['test_sites_with_ground']} with ground); test ground "
            f"{c['test_ground_km2']:.3f} km2"
        ),
        "forest_static drops " + (", ".join(doc["static_dropped"]) or "nothing (no such column)"),
        "the sd over seeds is model noise only (one split); the bootstrap below is the comparison's uncertainty",
    ]
    out.append(_row("capture of the test ground, mean over seeds", [f"{p} %" for p in TM.PERCENTS] + ["mean"]))
    for score, figures in doc["summary"].items():
        out.append(_row(score, _cells([figures[k]["mean"] for k in TM.KEYS[:5]])))
        out.append(_row("  sd over seeds", _cells([figures[k]["sd"] for k in TM.KEYS[:5]])))
        out.append(_row("  sites touched", _cells([figures[k]["mean"] for k in TM.KEYS[5:]])))
    for pair, rows in doc["pairs"].items():
        out += [f"pair {pair}", _row("  difference", ["mean", "sd", "min", "max", "same sign", "|mean|:sd", "beyond"])]
        for key in TM.KEYS[:5]:
            p = rows[key]
            beyond = "n.a." if p["beyond_noise"] is None else ("yes" if p["beyond_noise"] else "no")
            ratio = "n.a." if p["ratio"] is None else f"{p['ratio']:.2f}"
            cells = [*_cells([p["mean"], p["sd"], p["min"], p["max"]]), f"{p['same_sign']} of {p['n']}", ratio, beyond]
            out.append(_row(f"  {key}", cells))
    tail = _bootstrap_lines(doc["bootstrap"]) + _breakdown_lines(doc["breakdowns"])
    return out + tail + TZ.lines(doc["zones"], doc["bootstrap"]["seed"])


def _negatives_line(n: dict) -> str:
    rings = ", ".join(f"{b:g}" for b in n["hard_buffers_m"]) or "none"
    return (
        f"negatives: {n['variant']} (strategy {n['strategy']}, random share {n['random_fraction']:g}, "
        f"hard rings (m): {rings})"
    )


def _interval(s: dict) -> str:
    return f"{_num(s['point'])} [{_num(s['low'])}, {_num(s['high'])}]"


def _bootstrap_lines(boot: dict) -> list[str]:
    head = (
        f"bootstrap over sites, seed {boot['seed']}: {boot['draws']} draws of {boot['n_sites']} site(s) with ground "
        "(overlapping test records are one site); point [2.5 %, 97.5 %]"
    )
    out = [head]
    for group in ("scores", "pairs"):
        for name, rows in boot[group].items():
            budgets = ", ".join(f"{p} % {_interval(rows[f'capture_{p}'])}" for p in TM.PERCENTS)
            out.append(f"  {name}: capture mean {_interval(rows['capture_mean'])}; {budgets}")
    return out


def _breakdown_lines(breakdowns: dict) -> list[str]:
    out = []
    for name, rows in breakdowns.items():
        for row in rows:
            figures = "; ".join(f"{s} {_num(row[s]['capture_mean'])}" for s in TM.BROKEN_DOWN)
            out.append(
                f"by {name}, {row['label']}: {row['n_records']} test record(s), ground {row['ground_km2']:.3f} km2; "
                f"capture mean {figures}"
            )
    return out

# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Typed configuration loader.

The whole pipeline is driven by a single YAML file (see ``configs/default.yaml``).
This module parses that YAML into frozen dataclasses so that the rest of the code can rely
on validated, attribute-accessible settings instead of raw dictionaries.

Relative paths in the config are resolved against a ``root`` directory (by default the
directory that *contains* the config file, i.e. the project root), so the pipeline can be
run from anywhere.

The feature block understands two spellings:

* the short form (``distance_layers`` / ``raster_layers``), which is enough for a minimal
  scene, and
* the long form (``layers`` / ``rasters``), which carries the extra metadata the reference
  paper's feature table needs - the nearest-hub *type* of a categorical layer, numeric attributes
  carried over from the nearest feature, and whether a layer belongs to the paper's 7-feature
  base set or only to the 18-feature expanded set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml
from pyproj import CRS
from pyproj.exceptions import CRSError

from landrelease.field_config import FieldCfg

#: Paper feature sets (Table 1). ``base`` is the seven starred features, ``expanded`` adds
#: the eleven remaining ones for eighteen in total.
FEATURE_SETS = ("base", "expanded")

#: Key naming a config this one layers on top of, resolved against the *declaring* file's
#: directory. Lets a per-workspace config carry only what is specific to that deployment.
EXTENDS_KEY = "extends"

#: Key naming the directory relative paths resolve against, itself resolved against the
#: config file's directory. Only honoured in the top-level config - see :func:`load_config`.
ROOT_KEY = "root"

#: Directory a config is expected to live in. The fallback root derivation assumes it.
CONFIG_DIR_NAME = "configs"

#: Label states :func:`landrelease.hazards.label_state` assigns to a hazard record.
#:
#: ``positive``  items were found - contamination is evidenced.
#: ``zero``      the area was surveyed and found clear: a findings list was parsed and it was
#:               empty, or - for the survey-status layers - the record was cancelled after a
#:               non-technical survey with no confirmed-hazard evidence, which IMAS 07.11 treats
#:               as evidence of absence. Evidence of absence, not absence of evidence.
#: ``unknown``   no findings list was parsed, or the count was missing. The report does not
#:               say what was found.
LABEL_STATES = ("positive", "zero", "unknown")


class _NoAliasLoader(yaml.SafeLoader):
    """``SafeLoader`` refusing aliases (``*name``, and so the merge key ``<<: *name``).

    ``safe_load`` keeps an alias as a shared reference; ``dataclasses.asdict`` and ``json.dumps`` in the settings
    fingerprint expand every one, so a chain of aliases each doubling the last grows exponentially (L-07). An
    anchor without an alias is harmless and loads.
    """

    def compose_node(self, parent: yaml.Node | None, index: object) -> yaml.Node | None:
        if self.check_event(yaml.AliasEvent):
            event = self.peek_event()
            raise yaml.composer.ComposerError(
                None, None, f"YAML aliases are not allowed ({event.anchor!r}); write the value out", event.start_mark
            )
        return super().compose_node(parent, index)


def read_cfg(path: str | Path) -> dict[str, Any]:
    """Return the raw YAML content of a single file, without resolving ``extends``. Aliases are refused."""
    text = Path(path).read_text()
    # Bandit B506 does not apply: _NoAliasLoader is a SafeLoader subclass, so safe_load's rules apply.
    return yaml.load(text, Loader=_NoAliasLoader)  # nosec B506


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` onto ``base``, returning a new dict.

    Mappings merge key by key; everything else replaces wholesale. Lists deliberately do not
    concatenate: ``models.enabled`` and ``evaluation.study_areas`` are complete statements of
    intent, and a workspace that names two models means two, not two appended to five.
    """
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _chain_link(path: Path, chain: list[Path]) -> Path:
    """``path`` resolved, after checking it may follow ``chain`` (the files that led to it, top-level first).

    The one place an ``extends`` link is checked, for :func:`_load_layered` and :func:`config_files` alike: a file
    already in the chain is a cycle (``ValueError`` naming the trail), a missing file a ``FileNotFoundError`` naming
    the file that referenced it.
    """
    path = path.resolve()
    if path in chain:
        trail = " -> ".join(p.name for p in [*chain, path])
        raise ValueError(f"circular {EXTENDS_KEY!r} in config: {trail}")
    if not path.is_file():
        if chain:
            raise FileNotFoundError(
                f"config not found: {path}\n"
                f"  referenced by {EXTENDS_KEY!r} in {chain[-1]}\n"
                f"  {EXTENDS_KEY!r} is relative to the file that declares it, so a workspace "
                f"moved out of the checkout no longer reaches the shared method config. Keep "
                f"workspaces inside the repository, or make the {EXTENDS_KEY!r} path absolute."
            )
        raise FileNotFoundError(f"config not found: {path}")
    return path


def _extends_target(path: Path, parent_ref: str) -> Path:
    """The file ``extends: parent_ref`` in ``path`` names: relative to ``path``'s directory unless absolute."""
    parent_path = Path(parent_ref)
    return parent_path if parent_path.is_absolute() else path.parent / parent_path


def config_files(path: str | Path) -> list[Path]:
    """The config at ``path`` and every file it extends, nearest first, each resolved.

    The same resolution, cycle check and errors as :func:`load_config`, which shares :func:`_chain_link` and
    :func:`_extends_target` with it.
    """
    chain: list[Path] = []
    current = Path(path)
    while True:
        current = _chain_link(current, chain)
        chain.append(current)
        parent_ref = (read_cfg(current) or {}).get(EXTENDS_KEY)
        if parent_ref is None:
            return chain
        current = _extends_target(current, parent_ref)


def _load_layered(path: Path, _chain: list[Path] | None = None) -> dict[str, Any]:
    """Load a config and everything it extends, nearest file winning.

    ``extends`` is resolved against the directory of the file that declares it, so a chain
    stays valid however the tree is relocated.
    """
    chain = list(_chain or [])
    path = _chain_link(path, chain)
    data = read_cfg(path) or {}
    parent_ref = data.pop(EXTENDS_KEY, None)
    if parent_ref is None:
        return data
    if chain and ROOT_KEY in data:
        raise ValueError(
            f"{path.name}: {ROOT_KEY!r} may only be set in the top-level config, not in one "
            f"reached through {EXTENDS_KEY!r}; it would silently re-root the caller."
        )
    base = _load_layered(_extends_target(path, parent_ref), [*chain, path])
    base.pop(ROOT_KEY, None)  # a base config never dictates the caller's root
    return deep_merge(base, data)


@dataclass(frozen=True)
class ProjectCfg:
    name: str = "landrelease"
    seed: int = 42
    #: Projected, metre-denominated CRS for every geometric operation. ``auto`` picks the
    #: UTM zone covering the data (see :mod:`landrelease.crs`).
    crs_metric: str = "auto"
    #: Raise instead of warning when the metric CRS is a global Mercator. A CRS not in metres
    #: is refused either way.
    strict_crs: bool = False


@dataclass(frozen=True)
class PathsCfg:
    #: Inputs are declared as extension-less **stems**: the run reads whichever allowed
    #: extension is present, so a deployment holding GeoJSON needs no config edit. Outputs
    #: below keep their extensions - they name a file this pipeline is about to write, and
    #: the writer picks its driver from that extension.
    boundary: Path = Path("data/raw/boundary")
    hazards: Path = Path("data/raw/hazards")
    roads: Path = Path("data/raw/roads")
    waterways: Path = Path("data/raw/waterways")
    buildings: Path = Path("data/raw/buildings")
    financial: Path = Path("data/raw/financial")
    education: Path = Path("data/raw/education")
    airports: Path = Path("data/raw/airports")
    health: Path = Path("data/raw/health")
    control_areas: Path = Path("data/raw/control_areas")
    conflicts: Path = Path("data/raw/conflicts")
    elevation: Path = Path("data/raw/elevation")
    population: Path = Path("data/raw/population")
    samples: Path = Path("data/processed/samples.parquet")
    features: Path = Path("data/processed/features.parquet")
    #: The prediction grid's features, built once per feature configuration (`landrelease cell-features`) and read
    #: by every repeat and trial; one subdirectory per cache key, see :mod:`landrelease.cell_features`.
    cell_features: Path = Path("data/interim/cell_features")
    #: Item 1's repeat sets (`landrelease repeat`): one directory per set, one per repeat inside it.
    repeats: Path = Path("data/outputs/repeats")
    #: The split as GeoJSON, written beside the samples: one point per sample with its block
    #: and fold, so a reviewer can open the partition in QGIS without reading the parquet.
    splits: Path = Path("data/processed/splits.geojson")
    models: Path = Path("data/outputs/models")
    predictions: Path = Path("data/outputs/predictions.gpkg")
    metrics: Path = Path("data/outputs/metrics.json")
    #: Areal metrics, written by `predict`: they need the grid, so they cannot come from `train`.
    areal_metrics: Path = Path("data/outputs/areal_metrics.json")
    #: Out-of-fold evaluation: per-sample probabilities from `train`; the grid surface, the
    #: hazard-cell incidence and the metrics from `predict`; the heat-map rasters' folder. The
    #: final surface holds every enabled tabular model's final score per cell, which the final
    #: rasters are drawn from (`predictions` holds one model).
    oof_predictions: Path = Path("data/outputs/oof_predictions.parquet")
    oof_surface: Path = Path("data/outputs/oof_surface.parquet")
    final_surface: Path = Path("data/outputs/final_surface.parquet")
    hazard_cells: Path = Path("data/outputs/hazard_cells.parquet")
    oof_metrics: Path = Path("data/outputs/oof_metrics.json")
    #: The field map's folder (`landrelease field-map`): priority classes, styles, lookup and legend.
    field_map: Path = Path("data/outputs/field")
    heatmap: Path = Path("data/outputs/heatmap")
    experiments: Path = Path("data/outputs/experiments.json")
    report: Path = Path("data/outputs/report.json")
    #: Append-only record of every held-out study-area evaluation. A holdout is spent by
    #: being looked at, so the number of looks has to be countable after the fact.
    holdout_log: Path = Path("data/outputs/holdout_evaluations.jsonl")
    #: Further rasters by name, each a file: the land-cover shares and NDVI percentiles of a
    #: remote-sensing method config. A map rather than a field per raster, so a new source year
    #: needs no code change; ``paths`` is not in the settings fingerprint, so declaring none leaves
    #: an existing config's digest as it was.
    rasters: dict[str, Path] = field(default_factory=dict)
    #: The CRS of an input whose file declares none, by path key or ``paths.rasters`` name (D3, L-15), e.g.
    #: ``{roads: "EPSG:32642"}``. A file without a CRS and without an entry here stops the run: a CRS is never
    #: guessed. Like ``rasters``, outside the settings fingerprint.
    crs: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shadowed = sorted(set(self.rasters) & self.keys())
        if shadowed:
            raise ValueError(f"paths.rasters may not redeclare a path key: {shadowed}")
        for key, value in self.crs.items():
            if not self.has(key):
                raise ValueError(
                    f"paths.crs names {key!r}, which is not a path key or a paths.rasters name; "
                    f"expected one of {sorted(self.keys() | set(self.rasters))}"
                )
            try:
                CRS.from_user_input(value)
            except (CRSError, TypeError) as exc:
                raise ValueError(f"paths.crs.{key}: {value!r} is not a CRS pyproj can read ({exc})") from exc

    @classmethod
    def keys(cls) -> frozenset:
        """The declared path keys - the only names :meth:`get` will resolve besides ``rasters``'."""
        return frozenset(f.name for f in fields(cls) if f.name not in ("rasters", "crs"))

    def get(self, name: str) -> Path:
        """Look up a layer path by name (used by the feature builder).

        ``path_key`` comes from the config file, so the lookup is restricted to the declared
        fields rather than going through a bare ``getattr``. Without that, a ``path_key`` of
        ``get`` or ``__class__`` resolves to a method or a type and travels on into
        ``Path(...)`` and the readers, failing somewhere far from the config that caused it.
        A name that is no field is looked up in ``rasters``.
        """
        if name in self.keys():
            return getattr(self, name)
        if name in self.rasters:
            return self.rasters[name]
        raise KeyError(f"Unknown path key: {name!r}; expected one of {sorted(self.keys() | set(self.rasters))}")

    def has(self, name: str) -> bool:
        return name in self.keys() or name in self.rasters


#: Path keys naming an **input** the pipeline reads. Only these are stem-resolved.
#:
#: An explicit list, not a rule inferred from the path string. Every other key names something
#: the pipeline is about to *write* - ``predictions``, ``metrics``, ``models`` - and globbing a
#: path before writing it is meaningless at best; against a directory left over from an earlier
#: run it would pick up a stale file and call it this run's output.
INPUT_KEYS = frozenset(
    {
        "boundary",
        "hazards",
        "roads",
        "waterways",
        "buildings",
        "financial",
        "education",
        "airports",
        "health",
        "control_areas",
        "conflicts",
        "elevation",
        "population",
    }
)


class AmbiguousLayerPathError(ValueError):
    """Raised when a layer stem matches more than one file and no choice can be made for you."""


def resolve_stem(path: Path) -> Path | None:
    """The one file ``path`` names, when ``path`` carries no extension.

    Returns the matching file, or ``None`` when nothing matches - the caller keeps the stem so
    that the "missing layer" report names something a person can go and look for.

    Raises :class:`AmbiguousLayerPathError` on two or more matches, **naming every candidate**.
    There is deliberately no preference order: not GeoJSON over GeoPackage, not the reverse, not
    alphabetical, not newest. A rule that is right most of the time is the worst option here,
    because the run would train on one file while the analyst believes it used the other. Which
    file is meant is a question only the deployment can answer.

    A candidate must carry **exactly one** suffix: ``hazards.gpkg`` matches the stem
    ``hazards``, and ``hazards.import.json`` does not. The allowlist alone is not enough here,
    because that sidecar's suffix *is* ``.json`` - the importer writes it beside every hazard
    layer it produces, so without this rule the shipped configs would refuse to load on the
    project's own data. Shapefile companions need no such rule: ``.dbf``, ``.shx``, ``.prj``
    and ``.cpg`` are not layer extensions at all.
    """
    # Imported here, not at module scope: `import landrelease` pulls in this module, and
    # `landrelease.io` pulls in geopandas and rasterio. Keeping that cost out of the package's
    # entry point matters more than the tidiness of a top-level import (39 ms today, measured).
    from landrelease import io

    allowed = io.VECTOR_SUFFIXES | io.RASTER_SUFFIXES
    candidates = sorted(
        candidate
        for candidate in path.parent.glob(f"{path.name}.*")
        if io.matches_stem(candidate, path.name) and candidate.suffix.lower() in allowed and candidate.is_file()
    )
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    names = ", ".join(candidate.name for candidate in candidates)
    raise AmbiguousLayerPathError(
        f"{path.name!r} matches {len(candidates)} files in {path.parent}: {names}. "
        f"Name the one you mean in the config (for example {candidates[0].name!r}), or move the "
        f"others out of that directory. No file is chosen for you: the two would train different "
        f"models under the same run."
    )


def _is_finite_number(value: object) -> bool:
    """An ``int`` or ``float`` (never a ``bool``) that is not NaN or infinite."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _require_at_least(key: str, value: object, minimum: float) -> None:
    """Refuse anything but a finite number ``>= minimum``, naming the key. ``int`` passes for a float key."""
    if not _is_finite_number(value) or value < minimum:
        raise ValueError(f"{key} must be >= {minimum:g} and finite, got {value!r}")


def _require_positive(key: str, value: object) -> None:
    """Refuse anything but a finite number ``> 0``, naming the key."""
    if not _is_finite_number(value) or value <= 0:
        raise ValueError(f"{key} must be > 0 and finite, got {value!r}")


def _require_int(key: str, value: object, low: int, high: int | None = None) -> None:
    """Refuse anything but an integer in ``[low, high]`` (``high`` ``None``: no upper bound), naming the key."""
    is_int = isinstance(value, int) and not isinstance(value, bool)
    if is_int and value >= low and (high is None or value <= high):
        return
    allowed = f">= {low}" if high is None else f"from {low} to {high}"
    raise ValueError(f"{key} must be an integer {allowed}, got {value!r}")


def _require_seed(key: str, value: object) -> None:
    """Refuse a seed that is set but not an integer every random generator here accepts; ``None`` is unset."""
    if value is not None:
        _require_int(key, value, 0, 2**32 - 1)


def _require_fraction(key: str, value: float) -> None:
    """Refuse a ``sampling`` share outside ``[0, 1]``, naming the key."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"sampling.{key} must be in [0, 1]")


@dataclass(frozen=True)
class SamplingCfg:
    """Point sampling settings.

    ``hard_mode`` selects how hard negatives are placed relative to the hazard polygons:

    ``ring_line``
        Points spaced along the *offset line* at exactly ``buffer`` metres from the polygon
        boundary. This reproduces the paper's QGIS recipe (Buffer -> polygons-to-lines ->
        QChainage) and gives each buffer size a clean, separable dataset.
    ``annulus``
        Points drawn uniformly inside the area between consecutive buffer radii. Denser
        coverage, but a point's buffer label then only bounds its distance from above.
    """

    positives_per_polygon: int = 2
    negatives_per_positive: int = 1
    strategy: str = "hybrid"
    hard_buffers_m: list[float] = field(default_factory=lambda: [50.0, 500.0, 5000.0])
    hard_mode: str = "ring_line"
    #: Chainage spacing (metres) of candidate points along an offset line in ``ring_line`` mode.
    ring_spacing_m: float = 50.0
    random_fraction: float = 0.25
    #: Cap on the ``zero_land`` negatives drawn inside released land under ``hybrid``, as a share
    #: of the strategy's own negatives.
    #:
    #: **The code default is 0.0 - off**, as in both shipped configs, so a `Config` built from
    #: nothing samples as every run before the stratum did. The mechanism is built and tested; on
    #: the one corpus measured its points came from two polygons that every cross-validation fold
    #: also trained on. A value above 0 is not a measured figure.
    zero_land_fraction: float = 0.0
    exclusion_buffer_m: float = 25.0
    #: Which hazard records may supply positive samples, by their ``label_state`` column.
    #:
    #: The default admits ``positive`` (contamination evidenced) and ``unknown`` (the report
    #: does not say), and excludes ``zero`` - a record whose findings list was parsed and was
    #: empty, i.e. ground that was surveyed and found clear. Sampling a positive inside one
    #: teaches the model the opposite of what the record establishes.
    #:
    #: Admitting ``unknown`` is a weak-supervision choice, not a neutral one: those records
    #: attest that an area was worked, which is why it is plausible as a positive, but not
    #: that anything was found there. With most corpora dominated by ``unknown`` the models
    #: are largely learning "where has been surveyed", and that belongs in any write-up.
    #:
    #: A hazard layer with no ``label_state`` column is unaffected - every polygon supplies
    #: positives, as before.
    positive_label_states: list[str] = field(default_factory=lambda: ["positive", "unknown"])

    def __post_init__(self) -> None:
        allowed = {"random", "hard", "hybrid"}
        if self.strategy not in allowed:
            raise ValueError(f"sampling.strategy must be one of {sorted(allowed)}, got {self.strategy!r}")
        if self.hard_mode not in {"ring_line", "annulus"}:
            raise ValueError(f"sampling.hard_mode must be 'ring_line' or 'annulus', got {self.hard_mode!r}")
        _require_fraction("random_fraction", self.random_fraction)
        _require_fraction("zero_land_fraction", self.zero_land_fraction)
        _require_int("sampling.positives_per_polygon", self.positives_per_polygon, 1)
        # A count of negatives per positive: the samplers take whole numbers, and 0 leaves one class (D15).
        _require_int("sampling.negatives_per_positive", self.negatives_per_positive, 1)
        _require_at_least("sampling.exclusion_buffer_m", self.exclusion_buffer_m, 0)
        if any(not math.isfinite(float(b)) or float(b) <= 0 for b in self.hard_buffers_m):
            raise ValueError(f"sampling.hard_buffers_m must all be finite and > 0, got {self.hard_buffers_m!r}")
        _require_at_least("sampling.ring_spacing_m", self.ring_spacing_m, 5)
        unknown_states = [s for s in self.positive_label_states if s not in LABEL_STATES]
        if unknown_states:
            raise ValueError(
                f"sampling.positive_label_states contains unknown state(s) {unknown_states}; "
                f"expected values from {list(LABEL_STATES)}"
            )
        if not self.positive_label_states:
            raise ValueError("sampling.positive_label_states must name at least one state")


@dataclass(frozen=True)
class LayerCfg:
    """One vector layer contributing distance (and optionally attribute) features."""

    name: str
    path_key: str
    #: ``feature`` uses the layer's geometries; ``boundary`` uses their outline, which is how
    #: "distance to the national border" is derived from the boundary polygon.
    geometry: str = "feature"
    #: Attribute of the nearest feature exposed as a categorical feature (``cat_<name>``).
    type_field: str | None = None
    #: Numeric attributes of the nearest feature exposed as-is, as ``{feature_name: column}``.
    value_fields: dict[str, str] = field(default_factory=dict)
    #: Part of the paper's seven-feature base set.
    base: bool = False
    #: Skip silently when the source file is absent (used for the optional expanded layers).
    optional: bool = False

    def __post_init__(self) -> None:
        if self.geometry not in {"feature", "boundary"}:
            raise ValueError(f"layer {self.name!r}: geometry must be 'feature' or 'boundary'")


@dataclass(frozen=True)
class RasterCfg:
    """One raster layer sampled at each point."""

    name: str
    path_key: str
    base: bool = False
    optional: bool = False


@dataclass(frozen=True)
class FeaturesCfg:
    layers: list[LayerCfg] = field(default_factory=list)
    rasters: list[RasterCfg] = field(default_factory=list)
    compute_slope: bool = True
    #: ``percent`` matches GDAL's ``slope -p`` used in the paper; ``degrees`` is also allowed.
    slope_units: str = "percent"
    #: Which subset of the declared features to hand to the model.
    feature_set: str = "expanded"

    def __post_init__(self) -> None:
        if self.slope_units not in {"percent", "degrees"}:
            raise ValueError("features.slope_units must be 'percent' or 'degrees'")
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"features.feature_set must be one of {list(FEATURE_SETS)}")

    @property
    def distance_layers(self) -> list[str]:
        """Layer names, kept so older code and configs keep working."""
        return [layer.name for layer in self.layers]

    @property
    def raster_layers(self) -> list[str]:
        return [raster.name for raster in self.rasters]

    def with_feature_set(self, feature_set: str) -> FeaturesCfg:
        return replace(self, feature_set=feature_set)


@dataclass(frozen=True)
class GraphCfg:
    """Location graph used by the GNN models (paper section 5)."""

    k: int = 5
    #: ``inverse`` -> 1 / (1 + d / scale); ``none`` -> unweighted; ``raw`` -> the distance itself.
    weight: str = "inverse"
    #: Length scale (metres) of the inverse-distance weighting.
    weight_scale_m: float = 500.0

    def __post_init__(self) -> None:
        _require_int("graph.k", self.k, 1, 50)
        _require_positive("graph.weight_scale_m", self.weight_scale_m)
        if self.weight not in {"inverse", "none", "raw"}:
            raise ValueError("graph.weight must be one of 'inverse', 'none', 'raw'")


@dataclass(frozen=True)
class ModelsCfg:
    enabled: list[str] = field(default_factory=lambda: ["random_forest"])
    params: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The models' ``random_state``; ``None`` falls back to ``project.seed``, as every run before it existed. It
    #: also seeds permutation importance. Sampling never reads it: ``project.seed`` alone decides the samples.
    seed: int | None = None
    #: Models that skip ``models.DEFAULTS``: what the config names is passed, and every other parameter falls to the
    #: library's default (held by the lock). A later change of ``DEFAULTS`` cannot move a pinned model.
    pinned: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_seed("models.seed", self.seed)
        names = self.pinned if isinstance(self.pinned, list) else None
        if names is None or not all(isinstance(name, str) for name in names):
            raise ValueError(f"models.pinned must be a list of model names, got {self.pinned!r}")
        stray = sorted(set(names) - set(self.enabled))
        if stray:
            raise ValueError(f"models.pinned names {stray}, which models.enabled does not: pin enabled models only")

    def get_params(self, name: str) -> dict[str, Any]:
        """Hyper-parameters for a model, dropping keys left empty in the YAML."""
        raw = dict(self.params.get(name, {}))
        return {k: v for k, v in raw.items() if v is not None}


@dataclass(frozen=True)
class StudyAreaCfg:
    """A held-out region: excluded from training, then used as the test set."""

    name: str
    #: ``[minx, miny, maxx, maxy]`` in the metric CRS, or in lon/lat when ``crs`` says so.
    bounds: list[float]
    crs: str | None = None
    description: str = ""


@dataclass(frozen=True)
class PermutationImportanceCfg:
    """Whether, and how hard, to measure what each feature is actually carrying.

    Permutation importance costs ``n_repeats`` re-scorings per feature per fold, which is
    cheap for the tree models and superlinear for the graph models: they rebuild a
    neighbourhood over every scored point.
    """

    enabled: bool = True
    n_repeats: int = 5

    def __post_init__(self) -> None:
        _require_int("evaluation.permutation_importance.n_repeats", self.n_repeats, 1)


@dataclass(frozen=True)
class EvaluationCfg:
    n_splits: int = 5
    block_size_m: float = 1000.0
    #: Dead zone between a fold and the one being scored, in metres. A training row closer than
    #: this to an edge it shares with a test block is dropped **from training only**: it stays in
    #: the test half and in `samples.parquet`, so PoD and FAR keep being measured over the same
    #: points as a run without one. Blocks are otherwise adjacent squares, and two rows a metre
    #: apart across an edge train and test each other.
    #:
    #: **The code default is 0.0 - off**, so a `Config` built from nothing keeps the behaviour every
    #: run before this one had. The method is set in the shipped configs instead: `default.yaml` and
    #: `ml_phase.yaml` both say 50 m, together, because a deployment comparing them has to differ in
    #: the feature set and the model list and in nothing else. A workspace extending either needs to
    #: set nothing; one that pins its own width keeps it. Runs recorded before the width arrived are
    #: not comparable with runs after it.
    #: 50 m is not a measured autocorrelation range; the proper basis is the autocorrelation range
    #: of the features themselves (Roberts et al. 2017), as `check` says of `block_size_m`.
    block_buffer_m: float = 0.0
    #: Run the train-strategy x test-strategy matrix of the paper (Fig. 7 and 8).
    strategy_matrix: bool = True
    study_areas: list[StudyAreaCfg] = field(default_factory=list)
    #: Cut-offs between the five risk classes (paper section 6.5).
    risk_thresholds: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.4, 0.6])
    #: Operating threshold: the probability at or above which a cell counts as *flagged*.
    #: Every decision drawn from a probability uses it - the confusion matrix behind PoD and
    #: FAR, and the areal metrics. It must be one of ``risk_thresholds``, so that "p >=
    #: threshold" and a risk band always name the same set of cells; see ``__post_init__``.
    #: The value itself is a deployment's mine-action experts' decision, not an engineering
    #: one (mission principle 1). 0.4 is GeoLambda's working default, pending CHM.
    threshold: float = 0.4
    #: Permutation importance during training; see :class:`PermutationImportanceCfg`.
    permutation_importance: PermutationImportanceCfg = field(default_factory=PermutationImportanceCfg)
    #: Seed of the assignment of cross-validation groups to folds (:func:`landrelease.folds.split_indices`).
    #: ``None`` is the unshuffled ``GroupKFold`` every run before it existed was scored on.
    fold_seed: int | None = None

    def __post_init__(self) -> None:
        _require_int("evaluation.n_splits", self.n_splits, 2)
        _require_seed("evaluation.fold_seed", self.fold_seed)
        _require_positive("evaluation.block_size_m", self.block_size_m)
        _require_at_least("evaluation.block_buffer_m", self.block_buffer_m, 0)
        if self.block_buffer_m >= self.block_size_m / 2:
            raise ValueError(
                f"evaluation.block_buffer_m {self.block_buffer_m} leaves nothing to train on: no point in a "
                f"{self.block_size_m} m block is further than {self.block_size_m / 2} m from an edge. Widen "
                "evaluation.block_size_m or narrow the buffer."
            )
        thresholds = list(self.risk_thresholds)
        if sorted(thresholds) != thresholds:
            raise ValueError("evaluation.risk_thresholds must be sorted ascending")
        if thresholds and (thresholds[0] < 0 or thresholds[-1] > 1):
            raise ValueError("evaluation.risk_thresholds must lie in [0, 1]")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"evaluation.threshold must lie in [0, 1], got {self.threshold}")
        # The operating threshold has to be a band edge. Otherwise "flagged" and "high risk or
        # above" quietly describe two different sets of cells, and a report that uses both -
        # a map read by band, a FAR computed by threshold - is internally inconsistent without
        # anything failing. Confirming a different threshold is then a deliberate act: move the
        # band cutoff with it. Configs that declare no bands at all have no edge to sit on and
        # are left alone.
        if thresholds and self.threshold not in thresholds:
            raise ValueError(
                f"evaluation.threshold ({self.threshold}) must be one of "
                f"evaluation.risk_thresholds ({thresholds}). The operating threshold is where a "
                f"cell becomes flagged, so it has to be a band edge: moving it means moving a "
                f"band cutoff too."
            )


@dataclass(frozen=True)
class PredictCfg:
    grid_resolution_m: float = 250.0
    #: Points per feature-building chunk, bounding peak memory on country-scale grids.
    chunk_size: int = 50_000
    #: Most cells a prediction grid may have (`heatmap.grid_axes`); refused before the axes are allocated.
    max_grid_cells: int = 100_000_000

    def __post_init__(self) -> None:
        # A step below 10 m grows the grid with 1/step^2; 0 divides by zero in `check`.
        _require_at_least("predict.grid_resolution_m", self.grid_resolution_m, 10)
        _require_int("predict.chunk_size", self.chunk_size, 1)
        _require_int("predict.max_grid_cells", self.max_grid_cells, 1)


@dataclass(frozen=True)
class SyntheticCfg:
    #: Concrete metric CRS the fabricated scene is written in. It must be a real projected
    #: CRS (not ``auto``) and its coordinates must be plausible for that CRS, so that
    #: ``project.crs_metric: auto`` resolves back to the same zone and nothing is reprojected.
    #: The default places the scene over central Afghanistan, the paper's case study.
    crs: str = "EPSG:32642"
    bounds: list[float] = field(default_factory=lambda: [400000.0, 3700000.0, 460000.0, 3760000.0])
    n_hazards: int = 8
    n_roads: int = 6
    n_waterways: int = 3
    n_buildings: int = 120
    n_pois: int = 25
    n_conflicts: int = 60
    n_control_areas: int = 12
    raster_size: int = 200

    def __post_init__(self) -> None:
        _require_int("synthetic.raster_size", self.raster_size, 10, 2_000)
        _require_int("synthetic.n_hazards", self.n_hazards, 1, 10_000)
        for key in ("n_roads", "n_waterways", "n_buildings", "n_pois", "n_conflicts", "n_control_areas"):
            _require_int(f"synthetic.{key}", getattr(self, key), 0, 10_000)
        bounds = list(self.bounds) if isinstance(self.bounds, list | tuple) else []
        if len(bounds) != 4 or not all(_is_finite_number(b) for b in bounds):
            raise ValueError(
                f"synthetic.bounds must be four finite numbers [minx, miny, maxx, maxy], got {self.bounds!r}"
            )
        minx, miny, maxx, maxy = bounds
        if not (minx < maxx and miny < maxy):
            raise ValueError(f"synthetic.bounds must have minx < maxx and miny < maxy, got {self.bounds!r}")


@dataclass(frozen=True)
class Config:
    """Root configuration object."""

    root: Path
    project: ProjectCfg
    paths: PathsCfg
    sampling: SamplingCfg
    features: FeaturesCfg
    models: ModelsCfg
    graph: GraphCfg
    evaluation: EvaluationCfg
    predict: PredictCfg
    synthetic: SyntheticCfg
    #: The ``field:`` block (:mod:`landrelease.field_config`); named ``field_map`` so as not to shadow ``field``.
    field_map: FieldCfg = field(default_factory=FieldCfg)
    #: The merged YAML as loaded. Never serialised: no artefact, pickle or log line carries it (reviewed for L-07;
    #: guarded by tests/test_pipeline.py::test_no_run_artefact_holds_the_workspace_s_absolute_path).
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    #: Stems already resolved to a file, per input key. Successes only - see :meth:`path`.
    #:
    #: ``init=False`` so that :func:`dataclasses.replace` starts a fresh cache rather than
    #: carrying one keyed to the old paths onto a config with new ones; ``compare=False`` so two
    #: configs are equal whether or not either has resolved anything yet. Mutating the dict on a
    #: frozen instance is allowed - the attribute is never rebound.
    _resolved: dict[str, Path] = field(default_factory=dict, init=False, compare=False, repr=False)

    def path(self, name: str) -> Path:
        """Absolute path for a configured key, resolving an extension-less input stem.

        A stem is resolved once and the answer is kept, so a run cannot read
        ``hazards.geojson`` while sampling and ``hazards.gpkg`` while predicting because a file
        landed in the directory in between.

        **Only successes are cached.** A stem matching nothing is re-globbed on every call,
        which is what makes ``generate_synthetic()`` followed by ``run_all()`` on one instance
        work: the first resolution happens before the generator has written anything.
        """
        cached = self._resolved.get(name)
        if cached is not None:
            return cached
        path = self.resolve(self.paths.get(name))
        if name not in INPUT_KEYS or path.suffix:
            return path  # outputs are never globbed; an explicit extension stays literal
        match = resolve_stem(path)
        if match is None:
            return path
        self._resolved[name] = match
        return match

    def resolved_paths(self) -> dict[str, Path]:
        """A copy of the stems resolved so far, per input key.

        A key appears here only if a file was found for it during this run, which is what lets a
        caller record *what was read* rather than what happens to be on disk at the moment the
        record is written.
        """
        return dict(self._resolved)

    def input_keys(self) -> list[str]:
        """Every input a run may read, in the order runs record them.

        The input layers (:data:`INPUT_KEYS`) sorted, then the rasters declared under ``paths.rasters``
        sorted. One list, so the run record and ``scripts/input_manifest.py`` cannot disagree on what
        an input is.
        """
        return [*sorted(INPUT_KEYS), *sorted(self.paths.rasters)]

    def declared_crs(self, name: str) -> str | None:
        """The CRS ``paths.crs`` declares for the input ``name``, or ``None`` when it declares none."""
        return self.paths.crs.get(name)

    def forget_resolved(self, *names: str) -> None:
        """Drop cached resolutions, so the named keys are globbed again on the next lookup.

        Called by the synthetic generator for the layers it has just written: those stems
        resolved to nothing a moment ago, and the files exist now.
        """
        for name in names or tuple(self._resolved):
            self._resolved.pop(name, None)

    def resolve(self, path: str | Path) -> Path:
        """Resolve ``path`` against the project root unless it is already absolute."""
        p = Path(path)
        return p if p.is_absolute() else (self.root / p)

    @classmethod
    def from_dict(cls, data: dict[str, Any], root: str | Path) -> Config:
        data = data or {}
        models_block = dict(data.get("models", {}) or {})
        enabled = models_block.pop("enabled", ["random_forest"])
        seed = models_block.pop("seed", None)
        pinned = models_block.pop("pinned", None)
        # everything left in the models block is treated as per-model hyper-parameters
        model_params = {k: (v or {}) for k, v in models_block.items()}
        evaluation = dict(data.get("evaluation") or {})
        study_areas = [StudyAreaCfg(**sa) for sa in (evaluation.pop("study_areas", None) or [])]
        importance = PermutationImportanceCfg(**(evaluation.pop("permutation_importance", None) or {}))
        return cls(
            root=Path(root),
            project=ProjectCfg(**(data.get("project") or {})),
            paths=_paths_from_dict(data.get("paths") or {}),
            sampling=SamplingCfg(**(data.get("sampling") or {})),
            features=_features_from_dict(data.get("features") or {}),
            models=ModelsCfg(
                enabled=list(enabled), params=model_params, seed=seed, pinned=[] if pinned is None else pinned
            ),
            graph=GraphCfg(**(data.get("graph") or {})),
            evaluation=EvaluationCfg(study_areas=study_areas, permutation_importance=importance, **evaluation),
            predict=PredictCfg(**(data.get("predict") or {})),
            synthetic=SyntheticCfg(**(data.get("synthetic") or {})),
            field_map=FieldCfg(**(data.get("field") or {})),
            raw=data,
        )


def _paths_from_dict(block: dict[str, Any]) -> PathsCfg:
    """Every path key as a :class:`Path`; ``rasters`` as a map of them; ``crs`` as given."""
    block = dict(block)
    rasters = {name: Path(path) for name, path in (block.pop("rasters", None) or {}).items()}
    crs = dict(block.pop("crs", None) or {})
    return PathsCfg(**{k: Path(v) for k, v in block.items()}, rasters=rasters, crs=crs)


def _features_from_dict(block: dict[str, Any]) -> FeaturesCfg:
    """Build a :class:`FeaturesCfg` from either the short or the long YAML spelling."""
    block = dict(block or {})
    short_layers = block.pop("distance_layers", None)
    short_rasters = block.pop("raster_layers", None)
    long_layers = block.pop("layers", None)
    long_rasters = block.pop("rasters", None)

    if long_layers is not None:
        layers = [LayerCfg(name=name, **_layer_kwargs(name, spec)) for name, spec in long_layers.items()]
    elif short_layers is not None:
        # Short form: every named layer is a plain distance feature belonging to the base set.
        layers = [LayerCfg(name=name, path_key=name, base=True) for name in short_layers]
    else:
        layers = []

    if long_rasters is not None:
        rasters = [RasterCfg(name=name, **_raster_kwargs(name, spec)) for name, spec in long_rasters.items()]
    elif short_rasters is not None:
        rasters = [RasterCfg(name=name, path_key=name, base=True) for name in short_rasters]
    else:
        rasters = []

    # The short form has no notion of feature sets, so treat everything as base unless the
    # config explicitly asks otherwise.
    block.setdefault("feature_set", "expanded" if long_layers is not None else "base")
    block.setdefault("slope_units", "percent" if long_layers is not None else "degrees")
    return FeaturesCfg(layers=layers, rasters=rasters, **block)


def _layer_kwargs(name: str, spec: dict[str, Any] | None) -> dict[str, Any]:
    spec = dict(spec or {})
    spec.setdefault("path_key", name)
    return spec


def _raster_kwargs(name: str, spec: dict[str, Any] | None) -> dict[str, Any]:
    spec = dict(spec or {})
    spec.setdefault("path_key", name)
    return spec


def load_config(path: str | Path, root: str | Path | None = None) -> Config:
    """Load and validate a YAML config into a :class:`Config`.

    Parameters
    ----------
    path:
        Path to the YAML configuration file.
    root:
        Directory used to resolve relative paths. Defaults to the parent of ``path``
        (i.e. ``configs/`` sits inside the project, so the project root is its parent).
    """
    path = Path(path).resolve()
    data = _load_layered(path)
    if root is None:
        root = _resolve_root(path, data)
    cfg = Config.from_dict(data, root=root)
    _check_path_keys(cfg)
    return cfg


def _check_path_keys(cfg: Config) -> None:
    """Refuse a feature layer or raster whose ``path_key`` names no path, before a stage looks it up."""
    declared = [("layers", item) for item in cfg.features.layers] + [("rasters", item) for item in cfg.features.rasters]
    for kind, item in declared:
        if not cfg.paths.has(item.path_key):
            raise ValueError(
                f"features.{kind}.{item.name}: path_key {item.path_key!r} is not a path key or a paths.rasters "
                f"name; expected one of {sorted(cfg.paths.keys() | set(cfg.paths.rasters))}"
            )


def _resolve_root(path: Path, data: dict[str, Any]) -> Path:
    """Directory relative paths resolve against, stated explicitly wherever possible.

    Precedence: an explicit ``root:`` in the config, else the config file's grandparent.

    The fallback only holds for the documented ``<workspace>/configs/<name>.yaml`` layout, and
    it fails *silently* outside it: a config one directory higher re-roots into the parent,
    which for ``workspaces/<org>/`` means one organisation's run reading and writing another
    organisation's tree. That is a data-governance failure rather than a typo, so a config
    that is not in a ``configs/`` directory has to say where its root is instead of being
    guessed at.
    """
    declared = data.get(ROOT_KEY)
    if declared is not None:
        declared_path = Path(declared)
        return declared_path if declared_path.is_absolute() else (path.parent / declared_path).resolve()
    if path.parent.name != CONFIG_DIR_NAME:
        raise ValueError(
            f"{path} is not inside a {CONFIG_DIR_NAME!r} directory, so the project root cannot "
            f"be derived from its location - it would resolve to {path.parent.parent}, outside "
            f"the intended workspace.\n"
            f"Either move it to {path.parent / CONFIG_DIR_NAME / path.name}, or state the root "
            f"explicitly in the config:\n\n    {ROOT_KEY}: .    # relative to this file's directory"
        )
    return path.parent.parent

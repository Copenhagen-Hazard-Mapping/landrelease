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

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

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
#: ``zero``      a findings list was parsed and it was empty - the area was surveyed *and
#:               found clear*. Evidence of absence, not absence of evidence.
#: ``unknown``   no findings list was parsed, or the count was missing. The report does not
#:               say what was found.
LABEL_STATES = ("positive", "zero", "unknown")


def read_cfg(path: str | Path) -> Dict[str, Any]:
    """Return the raw YAML content of a single file, without resolving ``extends``."""
    return yaml.safe_load(Path(path).read_text())


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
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


def _load_layered(path: Path, _chain: Optional[List[Path]] = None) -> Dict[str, Any]:
    """Load a config and everything it extends, nearest file winning.

    ``extends`` is resolved against the directory of the file that declares it, so a chain
    stays valid however the tree is relocated.
    """
    path = path.resolve()
    chain = list(_chain or [])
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

    data = read_cfg(path) or {}
    parent_ref = data.pop(EXTENDS_KEY, None)
    if parent_ref is None:
        return data
    if chain and ROOT_KEY in data:
        raise ValueError(
            f"{path.name}: {ROOT_KEY!r} may only be set in the top-level config, not in one "
            f"reached through {EXTENDS_KEY!r}; it would silently re-root the caller."
        )
    parent_path = Path(parent_ref)
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    base = _load_layered(parent_path, [*chain, path])
    base.pop(ROOT_KEY, None)  # a base config never dictates the caller's root
    return deep_merge(base, data)


@dataclass(frozen=True)
class ProjectCfg:
    name: str = "landrelease"
    seed: int = 42
    #: Projected, metre-denominated CRS for every geometric operation. ``auto`` picks the
    #: UTM zone covering the data (see :mod:`landrelease.crs`).
    crs_metric: str = "auto"
    #: Raise instead of warning when the metric CRS is unsuitable.
    strict_crs: bool = False


@dataclass(frozen=True)
class PathsCfg:
    boundary: Path = Path("data/raw/boundary.gpkg")
    hazards: Path = Path("data/raw/hazards.gpkg")
    roads: Path = Path("data/raw/roads.gpkg")
    waterways: Path = Path("data/raw/waterways.gpkg")
    buildings: Path = Path("data/raw/buildings.gpkg")
    financial: Path = Path("data/raw/financial.gpkg")
    education: Path = Path("data/raw/education.gpkg")
    airports: Path = Path("data/raw/airports.gpkg")
    health: Path = Path("data/raw/health.gpkg")
    control_areas: Path = Path("data/raw/control_areas.gpkg")
    conflicts: Path = Path("data/raw/conflicts.gpkg")
    elevation: Path = Path("data/raw/elevation.tif")
    population: Path = Path("data/raw/population.tif")
    samples: Path = Path("data/processed/samples.parquet")
    features: Path = Path("data/processed/features.parquet")
    models: Path = Path("data/outputs/models")
    predictions: Path = Path("data/outputs/predictions.gpkg")
    metrics: Path = Path("data/outputs/metrics.json")
    experiments: Path = Path("data/outputs/experiments.json")
    report: Path = Path("data/outputs/report.json")
    #: Append-only record of every held-out study-area evaluation. A holdout is spent by
    #: being looked at, so the number of looks has to be countable after the fact.
    holdout_log: Path = Path("data/outputs/holdout_evaluations.jsonl")

    @classmethod
    def keys(cls) -> frozenset:
        """The declared path keys - the only names :meth:`get` will resolve."""
        return frozenset(f.name for f in fields(cls))

    def get(self, name: str) -> Path:
        """Look up a layer path by name (used by the feature builder).

        ``path_key`` comes from the config file, so the lookup is restricted to the declared
        fields rather than going through a bare ``getattr``. Without that, a ``path_key`` of
        ``get`` or ``__class__`` resolves to a method or a type and travels on into
        ``Path(...)`` and the readers, failing somewhere far from the config that caused it.
        """
        if name not in self.keys():
            raise KeyError(f"Unknown path key: {name!r}; expected one of {sorted(self.keys())}")
        return getattr(self, name)

    def has(self, name: str) -> bool:
        return name in self.keys()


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
    hard_buffers_m: List[float] = field(default_factory=lambda: [50.0, 500.0, 5000.0])
    hard_mode: str = "ring_line"
    #: Chainage spacing (metres) of candidate points along an offset line in ``ring_line`` mode.
    ring_spacing_m: float = 50.0
    random_fraction: float = 0.25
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
    positive_label_states: List[str] = field(default_factory=lambda: ["positive", "unknown"])

    def __post_init__(self) -> None:
        allowed = {"random", "hard", "hybrid"}
        if self.strategy not in allowed:
            raise ValueError(f"sampling.strategy must be one of {sorted(allowed)}, got {self.strategy!r}")
        if self.hard_mode not in {"ring_line", "annulus"}:
            raise ValueError(f"sampling.hard_mode must be 'ring_line' or 'annulus', got {self.hard_mode!r}")
        if not 0.0 <= self.random_fraction <= 1.0:
            raise ValueError("sampling.random_fraction must be in [0, 1]")
        if self.positives_per_polygon < 1:
            raise ValueError("sampling.positives_per_polygon must be >= 1")
        if self.negatives_per_positive < 0:
            raise ValueError("sampling.negatives_per_positive must be >= 0")
        if any(float(b) <= 0 for b in self.hard_buffers_m):
            raise ValueError("sampling.hard_buffers_m must all be > 0")
        if self.ring_spacing_m <= 0:
            raise ValueError("sampling.ring_spacing_m must be > 0")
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
    type_field: Optional[str] = None
    #: Numeric attributes of the nearest feature exposed as-is, as ``{feature_name: column}``.
    value_fields: Dict[str, str] = field(default_factory=dict)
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
    layers: List[LayerCfg] = field(default_factory=list)
    rasters: List[RasterCfg] = field(default_factory=list)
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
    def distance_layers(self) -> List[str]:
        """Layer names, kept so older code and configs keep working."""
        return [layer.name for layer in self.layers]

    @property
    def raster_layers(self) -> List[str]:
        return [raster.name for raster in self.rasters]

    def with_feature_set(self, feature_set: str) -> "FeaturesCfg":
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
        if self.k < 1:
            raise ValueError("graph.k must be >= 1")
        if self.weight not in {"inverse", "none", "raw"}:
            raise ValueError("graph.weight must be one of 'inverse', 'none', 'raw'")


@dataclass(frozen=True)
class ModelsCfg:
    enabled: List[str] = field(default_factory=lambda: ["random_forest"])
    params: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def get_params(self, name: str) -> Dict[str, Any]:
        """Hyper-parameters for a model, dropping keys left empty in the YAML."""
        raw = dict(self.params.get(name, {}))
        return {k: v for k, v in raw.items() if v is not None}


@dataclass(frozen=True)
class StudyAreaCfg:
    """A held-out region: excluded from training, then used as the test set."""

    name: str
    #: ``[minx, miny, maxx, maxy]`` in the metric CRS, or in lon/lat when ``crs`` says so.
    bounds: List[float]
    crs: Optional[str] = None
    description: str = ""


@dataclass(frozen=True)
class EvaluationCfg:
    n_splits: int = 5
    block_size_m: float = 1000.0
    #: Run the train-strategy x test-strategy matrix of the paper (Fig. 7 and 8).
    strategy_matrix: bool = True
    study_areas: List[StudyAreaCfg] = field(default_factory=list)
    #: Cut-offs between the five risk classes (paper section 6.5).
    risk_thresholds: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.4, 0.6])

    def __post_init__(self) -> None:
        if self.n_splits < 2:
            raise ValueError("evaluation.n_splits must be >= 2")
        thresholds = list(self.risk_thresholds)
        if sorted(thresholds) != thresholds:
            raise ValueError("evaluation.risk_thresholds must be sorted ascending")
        if thresholds and (thresholds[0] < 0 or thresholds[-1] > 1):
            raise ValueError("evaluation.risk_thresholds must lie in [0, 1]")


@dataclass(frozen=True)
class PredictCfg:
    grid_resolution_m: float = 250.0
    #: Points per feature-building chunk, bounding peak memory on country-scale grids.
    chunk_size: int = 50_000


@dataclass(frozen=True)
class SyntheticCfg:
    #: Concrete metric CRS the fabricated scene is written in. It must be a real projected
    #: CRS (not ``auto``) and its coordinates must be plausible for that CRS, so that
    #: ``project.crs_metric: auto`` resolves back to the same zone and nothing is reprojected.
    #: The default places the scene over central Afghanistan, the paper's case study.
    crs: str = "EPSG:32642"
    bounds: List[float] = field(default_factory=lambda: [400000.0, 3700000.0, 460000.0, 3760000.0])
    n_hazards: int = 8
    n_roads: int = 6
    n_waterways: int = 3
    n_buildings: int = 120
    n_pois: int = 25
    n_conflicts: int = 60
    n_control_areas: int = 12
    raster_size: int = 200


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
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    def path(self, name: str) -> Path:
        """Return an absolute path for a configured layer/artifact key."""
        return self.resolve(self.paths.get(name))

    def resolve(self, path: str | Path) -> Path:
        """Resolve ``path`` against the project root unless it is already absolute."""
        p = Path(path)
        return p if p.is_absolute() else (self.root / p)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], root: str | Path) -> "Config":
        data = data or {}
        models_block = dict(data.get("models", {}) or {})
        enabled = models_block.pop("enabled", ["random_forest"])
        # everything left in the models block is treated as per-model hyper-parameters
        model_params = {k: (v or {}) for k, v in models_block.items()}
        evaluation = dict(data.get("evaluation") or {})
        study_areas = [StudyAreaCfg(**sa) for sa in (evaluation.pop("study_areas", None) or [])]
        return cls(
            root=Path(root),
            project=ProjectCfg(**(data.get("project") or {})),
            paths=PathsCfg(**{k: Path(v) for k, v in (data.get("paths") or {}).items()}),
            sampling=SamplingCfg(**(data.get("sampling") or {})),
            features=_features_from_dict(data.get("features") or {}),
            models=ModelsCfg(enabled=list(enabled), params=model_params),
            graph=GraphCfg(**(data.get("graph") or {})),
            evaluation=EvaluationCfg(study_areas=study_areas, **evaluation),
            predict=PredictCfg(**(data.get("predict") or {})),
            synthetic=SyntheticCfg(**(data.get("synthetic") or {})),
            raw=data,
        )


def _features_from_dict(block: Dict[str, Any]) -> FeaturesCfg:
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


def _layer_kwargs(name: str, spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    spec = dict(spec or {})
    spec.setdefault("path_key", name)
    return spec


def _raster_kwargs(name: str, spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    spec = dict(spec or {})
    spec.setdefault("path_key", name)
    return spec


def load_config(path: str | Path, root: Optional[str | Path] = None) -> Config:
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
    return Config.from_dict(data, root=root)


def _resolve_root(path: Path, data: Dict[str, Any]) -> Path:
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

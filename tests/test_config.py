# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import pytest
import yaml
from conftest import skip_unless_readable

from landrelease.config import (
    FEATURE_SETS,
    INPUT_KEYS,
    AmbiguousLayerPathError,
    Config,
    PathsCfg,
    load_config,
    resolve_stem,
)

ROOT = Path(__file__).resolve().parents[1]


def _default() -> Config:
    return load_config(ROOT / "configs" / "default.yaml")


def test_load_default_config():
    cfg = _default()
    assert cfg.project.name == "landrelease"
    # the shipped config must not pin a distorted global mercator
    assert cfg.project.crs_metric == "auto"
    assert cfg.sampling.strategy in {"random", "hard", "hybrid"}
    assert cfg.sampling.hard_buffers_m == [50, 500, 5000]
    assert "max_depth" not in cfg.models.get_params("random_forest")
    assert cfg.models.get_params("random_forest")["n_estimators"] == 500


def test_default_config_declares_the_papers_feature_table():
    cfg = _default()
    names = {layer.name for layer in cfg.features.layers}
    assert {"buildings", "roads", "waterways", "border"} <= names
    assert {"financial", "education", "airports", "health", "control_areas", "conflicts"} <= names
    base = {layer.name for layer in cfg.features.layers if layer.base}
    assert base == {"buildings", "roads", "waterways", "border"}
    assert cfg.features.slope_units == "percent"
    assert {r.name for r in cfg.features.rasters} == {"elevation", "population"}


def test_default_config_enables_every_model_family_of_the_paper():
    enabled = set(_default().models.enabled)
    assert {"random_forest", "logistic_regression", "fnn", "gnn", "gnn_weighted"} <= enabled


def test_border_layer_uses_the_boundary_outline():
    border = next(layer for layer in _default().features.layers if layer.name == "border")
    assert border.path_key == "boundary"
    assert border.geometry == "boundary"


def test_conflicts_layer_carries_the_death_toll():
    conflicts = next(layer for layer in _default().features.layers if layer.name == "conflicts")
    assert conflicts.value_fields == {"conflict_deaths": "best"}


def test_path_resolution_is_absolute(tmp_path):
    """The shipped default config resolves the hazards stem to an absolute file.

    Run on a copy of the config in a temporary project, so the result does not depend on what
    happens to sit in the checkout's git-ignored ``data/raw/``.
    """
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy(ROOT / "configs" / "default.yaml", configs / "default.yaml")
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "hazards.gpkg").touch()
    p = load_config(configs / "default.yaml").path("hazards")
    assert p.is_absolute()
    assert p.parts[-3:] == ("data", "raw", "hazards.gpkg")
    assert p == (raw / "hazards.gpkg").resolve()


def test_short_form_feature_block_still_works(tmp_path):
    """Older configs used flat layer lists; they must keep loading."""
    cfg = Config.from_dict(
        {
            "features": {
                "distance_layers": ["roads", "buildings"],
                "raster_layers": ["elevation"],
                "compute_slope": True,
            }
        },
        root=tmp_path,
    )
    assert [layer.name for layer in cfg.features.layers] == ["roads", "buildings"]
    assert cfg.features.distance_layers == ["roads", "buildings"]
    assert cfg.features.raster_layers == ["elevation"]
    assert all(layer.base for layer in cfg.features.layers)
    assert cfg.features.feature_set == "base"


@pytest.mark.parametrize(
    "block",
    [
        {"sampling": {"strategy": "nonsense"}},
        {"sampling": {"random_fraction": 2.0}},
        {"sampling": {"zero_land_fraction": 2.0}},
        {"sampling": {"zero_land_fraction": -0.1}},
        {"sampling": {"hard_mode": "nonsense"}},
        {"sampling": {"hard_buffers_m": [0]}},
        {"sampling": {"positives_per_polygon": 0}},
        {"sampling": {"ring_spacing_m": 0}},
        {"features": {"slope_units": "radians"}},
        {"features": {"feature_set": "everything"}},
        {"graph": {"k": 0}},
        {"graph": {"weight": "nonsense"}},
        {"evaluation": {"n_splits": 1}},
        {"evaluation": {"risk_thresholds": [0.4, 0.2]}},
        {"evaluation": {"risk_thresholds": [0.5, 1.5]}},
        {"evaluation": {"threshold": 1.5}},
        {"evaluation": {"threshold": 0.45}},
    ],
)
def test_invalid_config_values_are_rejected(tmp_path, block):
    with pytest.raises(ValueError):
        Config.from_dict(block, root=tmp_path)


def test_zero_land_fraction_is_read_from_both_configs_and_named_when_refused(tmp_path):
    """Same value in both files, so `ML_PHASE_DELTAS` does not name it: 0.0, the stratum off."""
    for name in ("default.yaml", "ml_phase.yaml"):
        assert load_config(ROOT / "configs" / name).sampling.zero_land_fraction == 0.0, name
    assert Config.from_dict({}, root=tmp_path).sampling.zero_land_fraction == 0.0, "the code default"
    with pytest.raises(ValueError, match="sampling.zero_land_fraction must be in"):
        Config.from_dict({"sampling": {"zero_land_fraction": 1.5}}, root=tmp_path)


def test_the_operating_threshold_must_be_one_of_the_risk_band_cutoffs(tmp_path):
    """Otherwise "flagged" and "high risk or above" name two different sets of cells.

    A report that draws its map by band and its FAR by threshold would then be internally
    inconsistent with nothing failing. The message names both values, because the fix is to
    decide which of the two to move.
    """
    with pytest.raises(ValueError) as excinfo:
        Config.from_dict({"evaluation": {"threshold": 0.45}}, root=tmp_path)
    message = str(excinfo.value)
    assert "0.45" in message and "0.4" in message


def test_a_threshold_moved_together_with_its_band_cutoff_is_accepted(tmp_path):
    """The value itself is the deployment's decision; only the coupling is enforced here.

    No test pins 0.4. Confirming a different operating threshold is a config edit and nothing
    else, which is the point of validating the rule rather than the number.
    """
    cfg = Config.from_dict(
        {"evaluation": {"risk_thresholds": [0.1, 0.2, 0.35, 0.6], "threshold": 0.35}},
        root=tmp_path,
    )
    assert cfg.evaluation.threshold == 0.35


def test_the_shipped_threshold_and_the_risk_bands_select_the_same_cells():
    """`p >= threshold` and `risk_level >= high` must be one set of cells, not two."""
    import numpy as np

    from landrelease.evaluation import RISK_LEVELS, risk_levels

    cfg = _default()
    prob = np.linspace(0.0, 1.0, 101)
    codes = risk_levels(prob, cfg.evaluation.risk_thresholds)
    high = RISK_LEVELS.index("high")
    assert ((prob >= cfg.evaluation.threshold) == (codes >= high)).all()


def test_feature_sets_constant_matches_the_validator():
    assert FEATURE_SETS == ("base", "expanded")


def test_study_areas_are_parsed_into_dataclasses(tmp_path):
    cfg = Config.from_dict(
        {"evaluation": {"study_areas": [{"name": "SA2", "bounds": [69.1, 34.3, 69.4, 34.5], "crs": "EPSG:4326"}]}},
        root=tmp_path,
    )
    area = cfg.evaluation.study_areas[0]
    assert area.name == "SA2" and area.crs == "EPSG:4326"
    assert len(area.bounds) == 4


def test_unknown_path_key_raises(tmp_path):
    cfg = Config.from_dict({}, root=tmp_path)
    with pytest.raises(KeyError):
        cfg.path("not_a_layer")


# --------------------------------------------------------------- phase configs

#: The only keys `configs/ml_phase.yaml` may change relative to `configs/default.yaml`.
#: Anything else diverging means the two have drifted and a result difference between them
#: would no longer be attributable to the phase choice.
ML_PHASE_DELTAS = {
    "models.enabled": (
        ["random_forest", "logistic_regression", "fnn", "gnn", "gnn_weighted"],
        ["random_forest", "logistic_regression"],
    ),
    "sampling.positive_label_states": (["positive", "unknown"], ["positive"]),
}


def _flatten(block, prefix=""):
    flat = {}
    for key, value in (block or {}).items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat


def test_ml_phase_config_differs_from_the_default_only_where_intended():
    import yaml

    default = _flatten(yaml.safe_load((ROOT / "configs" / "default.yaml").read_text()))
    ml_phase = _flatten(yaml.safe_load((ROOT / "configs" / "ml_phase.yaml").read_text()))

    missing = object()
    differing = {
        key: (default.get(key, missing), ml_phase.get(key, missing))
        for key in set(default) | set(ml_phase)
        if default.get(key, missing) != ml_phase.get(key, missing)
    }
    assert differing == ML_PHASE_DELTAS, (
        "configs/ml_phase.yaml has drifted from configs/default.yaml. Either revert the "
        f"unintended change or update ML_PHASE_DELTAS deliberately. Differences: {differing}"
    )


def test_citation_version_matches_pyproject():
    """The two files carry the version separately, so they can drift apart silently.

    A release tagged from a stale `CITATION.cff` tells everyone who cites this software the
    wrong version, and nothing else in the suite would notice.
    """
    import tomllib

    import yaml

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())["version"]
    assert citation == pyproject, (
        f"CITATION.cff version {citation!r} has drifted from pyproject.toml {pyproject!r}. "
        "Update both together when the version changes."
    )


def test_ml_phase_config_loads_with_the_expanded_features_and_the_strict_policy():
    from landrelease.features import feature_spec

    cfg = load_config(ROOT / "configs" / "ml_phase.yaml")
    assert cfg.models.enabled == ["random_forest", "logistic_regression"]
    assert cfg.features.feature_set == "expanded"
    assert cfg.sampling.positive_label_states == ["positive"]
    # all 18 features of the paper's Table 1, and no neural model in the way
    assert len(feature_spec(cfg, cfg.features.feature_set)) == 18
    assert not {"fnn", "gnn", "gnn_weighted"} & set(cfg.models.enabled)
    # the DL hyper-parameters survive, so re-enabling is one line
    assert cfg.models.get_params("gnn_weighted"), "gnn_weighted block was dropped"


def test_the_default_config_still_admits_unknown():
    """The divergence runs one way: the method is strict, the shipped default is not.

    A deployment whose layer carries no evidenced positives must keep working on the default.
    """
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.sampling.positive_label_states == ["positive", "unknown"]


# --------------------------------------------------------------- workspaces


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip())
    return path


def test_deep_merge_merges_mappings_and_replaces_lists():
    from landrelease.config import deep_merge

    base = {"models": {"enabled": ["a", "b"], "rf": {"n": 1, "d": 2}}, "predict": {"grid": 250}}
    over = {"models": {"rf": {"n": 9}}}
    merged = deep_merge(base, over)
    assert merged["models"]["rf"] == {"n": 9, "d": 2}, "nested keys must survive"
    assert merged["models"]["enabled"] == ["a", "b"], "untouched keys must survive"
    assert merged["predict"] == {"grid": 250}
    assert base["models"]["rf"]["n"] == 1, "deep_merge must not mutate its input"

    # a list is a complete statement of intent, never appended to
    assert deep_merge(base, {"models": {"enabled": ["z"]}})["models"]["enabled"] == ["z"]


def test_extends_layers_a_workspace_config_onto_a_method_config(tmp_path):
    _write(
        tmp_path / "configs/method.yaml",
        """
        project: {seed: 7}
        sampling: {strategy: hybrid, exclusion_buffer_m: 25}
        models:
          enabled: [random_forest, logistic_regression]
          random_forest: {n_estimators: 500, min_samples_leaf: 2}
        predict: {grid_resolution_m: 250}
    """,
    )
    run = _write(
        tmp_path / "workspaces/org/configs/run.yaml",
        """
        extends: ../../../configs/method.yaml
        paths: {hazards: data/raw/hazards.gpkg}
        predict: {grid_resolution_m: 1000}
        models:
          random_forest: {n_estimators: 800}
    """,
    )
    cfg = load_config(run)
    assert cfg.root == (tmp_path / "workspaces/org").resolve()
    assert cfg.path("hazards") == (tmp_path / "workspaces/org/data/raw/hazards.gpkg").resolve()
    # inherited
    assert cfg.project.seed == 7 and cfg.sampling.exclusion_buffer_m == 25
    assert cfg.models.enabled == ["random_forest", "logistic_regression"]
    assert cfg.models.get_params("random_forest")["min_samples_leaf"] == 2
    # overridden
    assert cfg.predict.grid_resolution_m == 1000
    assert cfg.models.get_params("random_forest")["n_estimators"] == 800


def test_circular_extends_is_refused(tmp_path):
    _write(tmp_path / "configs/a.yaml", "extends: b.yaml\nproject: {seed: 1}\n")
    _write(tmp_path / "configs/b.yaml", "extends: a.yaml\nproject: {seed: 2}\n")
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "configs/a.yaml")


def test_an_extended_config_may_not_re_root_its_caller(tmp_path):
    _write(tmp_path / "configs/base.yaml", "project: {seed: 1}\n")
    run = _write(
        tmp_path / "workspaces/org/configs/run.yaml",
        """
        extends: ../../../configs/base.yaml
        root: /somewhere/else
    """,
    )
    # `root` in the top-level config is fine; it is a base config declaring it that is ignored
    assert load_config(run).root == Path("/somewhere/else")
    _write(tmp_path / "configs/base.yaml", "root: /hijacked\nproject: {seed: 1}\n")
    _write(tmp_path / "workspaces/org/configs/run2.yaml", "extends: ../../../configs/base.yaml\n")
    assert load_config(tmp_path / "workspaces/org/configs/run2.yaml").root == (tmp_path / "workspaces/org").resolve(), (
        "a base config must not dictate the root"
    )


def test_a_config_outside_a_configs_directory_is_refused_not_silently_re_rooted(tmp_path):
    """The multi-tenant footgun: one level up resolves into a sibling workspace."""
    stray = _write(tmp_path / "workspaces/org/run.yaml", "project: {seed: 1}\n")
    with pytest.raises(ValueError, match="configs"):
        load_config(stray)
    # stating the root explicitly is the documented way out
    explicit = _write(tmp_path / "workspaces/org/run2.yaml", "root: .\nproject: {seed: 1}\n")
    assert load_config(explicit).root == (tmp_path / "workspaces/org").resolve()


def test_the_shipped_workspace_template_loads_and_roots_at_itself():
    template = ROOT / "workspaces" / "_template" / "configs" / "run.yaml"
    cfg = load_config(template)
    assert cfg.root == (ROOT / "workspaces" / "_template").resolve()
    assert cfg.path("hazards").is_relative_to(cfg.root), "a workspace must not read outside itself"
    assert cfg.path("models").is_relative_to(cfg.root), "a workspace must not write outside itself"
    # the method comes from configs/ml_phase.yaml, not from the template
    assert cfg.models.enabled == ["random_forest", "logistic_regression"]
    assert cfg.features.feature_set == "expanded"
    assert cfg.sampling.positive_label_states == ["positive"]
    assert cfg.sampling.strategy == "hybrid"


def test_two_workspaces_resolve_to_disjoint_trees(tmp_path):
    for org in ("fsd_PLACE", "npa_south"):
        _write(tmp_path / f"workspaces/{org}/configs/run.yaml", "project: {seed: 1}\n")
    a = load_config(tmp_path / "workspaces/fsd_PLACE/configs/run.yaml")
    b = load_config(tmp_path / "workspaces/npa_south/configs/run.yaml")
    assert a.root != b.root
    for key in ("hazards", "samples", "features", "models", "predictions", "metrics"):
        assert a.path(key) != b.path(key)
        assert a.path(key).is_relative_to(a.root) and b.path(key).is_relative_to(b.root)


def test_a_missing_extends_target_explains_the_relative_path(tmp_path):
    """A workspace copied out of the checkout loses its `extends` target; say why."""
    run = _write(
        tmp_path / "elsewhere/configs/run.yaml",
        """
        extends: ../../../configs/ml_phase.yaml
        project: {seed: 1}
    """,
    )
    with pytest.raises(FileNotFoundError) as excinfo:
        load_config(run)
    message = str(excinfo.value)
    assert "referenced by 'extends'" in message
    assert "relative to the file that declares it" in message
    assert str(run) in message, "the message must name the file that declared it"


def test_provenance_lists_every_documented_deviation():
    """PROVENANCE.md points at `docs/assumptions.md`; the pointer must stay true.

    The list drifted once already: five deviations were named while the file documented
    eleven, so a reader of PROVENANCE.md would have believed the departures were fewer than
    they are. `assumptions.md` is the authority; this only checks the pointer is complete.
    """
    import re

    provenance = re.sub(r"\s+", " ", (ROOT / "PROVENANCE.md").read_text().lower())
    headings = re.findall(r"^### (.+)$", (ROOT / "docs" / "assumptions.md").read_text(), re.M)
    assert headings, "assumptions.md has no ### sections; the check would pass vacuously"
    missing = [h for h in headings if h.strip().lower().split("(")[0].strip() not in provenance]
    assert not missing, f"PROVENANCE.md does not mention these deviations documented in docs/assumptions.md: {missing}"


def test_provenance_attributes_every_shipped_directory():
    """Every *shipped* top-level directory must be claimed by one side of the provenance split.

    Shipped means tracked by git. A directory git will never publish - `specs/` (the
    constitution and the feature specs, local working material), `inherited/`, the data
    trees - is not part of what a reader receives, and attributing it in PROVENANCE.md would
    describe the ownership of files nobody outside this checkout can see. The list therefore
    comes from `git ls-files` rather than from the filesystem: the same source git itself
    uses to decide what leaves the machine.
    """
    import subprocess

    try:
        tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - needs a git checkout
        pytest.skip("not a git checkout; the shipped file list cannot be determined")

    provenance = (ROOT / "PROVENANCE.md").read_text()
    skip = {"data"}
    shipped = {path.split("/", 1)[0] for path in tracked.split("\0") if "/" in path}
    unattributed = sorted(
        name for name in shipped - skip if f"`{name}/" not in provenance and f"`{name}`" not in provenance
    )
    assert not unattributed, f"these directories are attributed to nobody in PROVENANCE.md: {unattributed}"


# --------------------------------------------------------------- stem resolution


def _stem_cfg(tmp_path, **paths) -> Config:
    """A config whose input layers are declared by stem, rooted in a temp workspace."""
    (tmp_path / "data" / "raw").mkdir(parents=True, exist_ok=True)
    declared = {"hazards": "data/raw/hazards", "elevation": "data/raw/elevation"}
    declared.update(paths)
    return Config.from_dict({"paths": declared}, root=tmp_path)


def _touch(tmp_path, name: str) -> Path:
    path = tmp_path / "data" / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_a_stem_resolves_to_its_one_file(tmp_path):
    cfg = _stem_cfg(tmp_path)
    written = _touch(tmp_path, "hazards.geojson")
    assert cfg.path("hazards") == written


def test_a_stem_matching_nothing_is_reported_as_the_stem(tmp_path):
    """The missing-layer report must name something a person can go and look for."""
    cfg = _stem_cfg(tmp_path)
    assert cfg.path("hazards") == tmp_path / "data" / "raw" / "hazards"


def test_two_matches_raise_naming_both(tmp_path):
    cfg = _stem_cfg(tmp_path)
    _touch(tmp_path, "hazards.gpkg")
    _touch(tmp_path, "hazards.geojson")
    with pytest.raises(AmbiguousLayerPathError) as excinfo:
        cfg.path("hazards")
    message = str(excinfo.value)
    assert "hazards.gpkg" in message and "hazards.geojson" in message


def test_every_candidate_is_named_and_other_formats_are_no_candidates(tmp_path):
    """Every accepted candidate is named; a `.fgb` or `.shp` beside them is not a layer (D14) and is not named."""
    cfg = _stem_cfg(tmp_path)
    for name in ["hazards.gpkg", "hazards.geojson", "hazards.fgb", "hazards.shp"]:
        _touch(tmp_path, name)
    with pytest.raises(AmbiguousLayerPathError) as excinfo:
        cfg.path("hazards")
    message = str(excinfo.value)
    assert "hazards.gpkg" in message and "hazards.geojson" in message
    assert "hazards.fgb" not in message and "hazards.shp" not in message


def test_no_preference_order_exists(tmp_path, monkeypatch):
    """Two matches is an error whatever order the directory is listed in - never a winner.

    Directory order is filesystem-dependent, so it is forced here rather than hoped for: the
    same two files are presented forwards and backwards, and both orders must produce the same
    error. A sort that quietly favoured one extension would pass a test that only ever saw one
    ordering.
    """
    _stem_cfg(tmp_path)
    _touch(tmp_path, "hazards.gpkg")
    _touch(tmp_path, "hazards.geojson")
    stem = tmp_path / "data" / "raw" / "hazards"

    real_glob = Path.glob
    reverse = {"on": False}

    def ordered_glob(self, pattern, *args, **kwargs):
        found = sorted(real_glob(self, pattern, *args, **kwargs), reverse=reverse["on"])
        return iter(found)

    monkeypatch.setattr(Path, "glob", ordered_glob)

    messages = []
    for flag in (False, True):
        reverse["on"] = flag
        with pytest.raises(AmbiguousLayerPathError) as excinfo:
            resolve_stem(stem)
        messages.append(str(excinfo.value))
    assert messages[0] == messages[1]


def test_an_explicit_extension_stays_literal(tmp_path):
    """A config that names a file gets that file, even with a sibling under the same stem."""
    cfg = _stem_cfg(tmp_path, hazards="data/raw/hazards.gpkg")
    _touch(tmp_path, "hazards.gpkg")
    _touch(tmp_path, "hazards.geojson")
    assert cfg.path("hazards") == tmp_path / "data" / "raw" / "hazards.gpkg"


def test_a_shapefile_with_sidecars_is_no_match(tmp_path):
    """Shapefile is not an accepted input (D14): the stem stays unresolved, and `check` names the file beside it."""
    cfg = _stem_cfg(tmp_path)
    _touch(tmp_path, "hazards.shp")
    for sidecar in ("hazards.dbf", "hazards.shx", "hazards.prj", "hazards.cpg"):
        _touch(tmp_path, sidecar)
    assert cfg.path("hazards") == tmp_path / "data" / "raw" / "hazards"


def test_a_mixed_case_extension_resolves(tmp_path):
    """macOS is case-insensitive and Linux is not; a `.GeoJSON` must resolve on both."""
    cfg = _stem_cfg(tmp_path)
    written = _touch(tmp_path, "hazards.GeoJSON")
    assert cfg.path("hazards") == written


def test_a_mixed_case_raster_extension_resolves(tmp_path):
    cfg = _stem_cfg(tmp_path)
    written = _touch(tmp_path, "elevation.TIF")
    assert cfg.path("elevation") == written


def test_output_keys_are_never_globbed(tmp_path):
    """Globbing a path about to be written would pick up an earlier run's file."""
    cfg = Config.from_dict({"paths": {"metrics": "data/outputs/metrics"}}, root=tmp_path)
    stale = tmp_path / "data" / "outputs" / "metrics.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("{}")
    assert cfg.path("metrics") == tmp_path / "data" / "outputs" / "metrics"


def test_input_keys_are_all_declared_paths():
    assert INPUT_KEYS <= PathsCfg.keys()
    outputs = PathsCfg.keys() - INPUT_KEYS
    assert {"metrics", "areal_metrics", "predictions", "models", "holdout_log"} <= outputs


# --------------------------------------------------------------- the resolution cache


def test_only_successes_are_cached(tmp_path):
    """A miss must be re-globbed: `synth` writes the file after the first lookup misses."""
    cfg = _stem_cfg(tmp_path)
    assert cfg.path("hazards") == tmp_path / "data" / "raw" / "hazards"
    assert "hazards" not in cfg._resolved

    written = _touch(tmp_path, "hazards.gpkg")
    assert cfg.path("hazards") == written
    assert cfg._resolved["hazards"] == written


def test_a_hit_is_stable_within_one_config(tmp_path):
    """A file arriving mid-run must not change which layer this run is reading."""
    cfg = _stem_cfg(tmp_path)
    first = _touch(tmp_path, "hazards.geojson")
    assert cfg.path("hazards") == first

    _touch(tmp_path, "hazards.gpkg")  # would make the stem ambiguous on a fresh glob
    assert cfg.path("hazards") == first

    fresh = _stem_cfg(tmp_path)
    with pytest.raises(AmbiguousLayerPathError):
        fresh.path("hazards")


def test_forget_resolved_reglobs_the_named_key(tmp_path):
    cfg = _stem_cfg(tmp_path)
    first = _touch(tmp_path, "hazards.geojson")
    assert cfg.path("hazards") == first

    first.unlink()
    second = _touch(tmp_path, "hazards.gpkg")
    assert cfg.path("hazards") == first, "still cached"
    cfg.forget_resolved("hazards")
    assert cfg.path("hazards") == second


def test_replacing_a_config_starts_a_fresh_cache(tmp_path):
    """A replaced config may point somewhere else; a carried-over cache would answer for the old."""
    import dataclasses

    cfg = _stem_cfg(tmp_path)
    _touch(tmp_path, "hazards.gpkg")
    assert cfg._resolved == {}
    cfg.path("hazards")
    assert cfg._resolved != {}

    replaced = dataclasses.replace(cfg, root=tmp_path)
    assert replaced._resolved == {}


def test_the_cache_does_not_affect_equality_or_the_fingerprint(tmp_path):
    """`run_id` must not move because a stem happened to be resolved before it was computed."""
    from landrelease.pipeline import _development_fingerprint

    a = _stem_cfg(tmp_path)
    b = _stem_cfg(tmp_path)
    _touch(tmp_path, "hazards.gpkg")
    a.path("hazards")

    assert a == b
    assert _development_fingerprint(a) == _development_fingerprint(b)


def test_a_workspace_holding_only_geojson_needs_no_config_edit(tmp_path):
    """The failure this phase exists to remove, in the shape it was found in.

    `workspaces/PLACE_real/` held `waterways.geojson` while its config said
    `data/raw/waterways.gpkg`, so `landrelease check` reported the one layer that deployment
    actually had as missing. Declared by stem, the same directory resolves.
    """
    template = Path(__file__).resolve().parents[1] / "workspaces" / "_template" / "configs" / "run.yaml"
    raw = yaml.safe_load(template.read_text())
    cfg = Config.from_dict({"paths": raw["paths"]}, root=tmp_path)

    layer = tmp_path / "data" / "raw" / "waterways.geojson"
    layer.parent.mkdir(parents=True, exist_ok=True)
    layer.write_bytes(b"")

    assert cfg.path("waterways") == layer


def test_the_shipped_template_declares_inputs_as_stems():
    """The template is what a deployment copies; a suffix there is a config edit for them."""
    from landrelease.config import INPUT_KEYS

    template = Path(__file__).resolve().parents[1] / "workspaces" / "_template" / "configs" / "run.yaml"
    declared = yaml.safe_load(template.read_text())["paths"]
    for key, value in declared.items():
        if key in INPUT_KEYS:
            assert not Path(value).suffix, f"{key} is declared with an extension: {value}"


def test_a_double_suffixed_sidecar_is_not_a_candidate(tmp_path):
    """`hazards.import.json` sits beside every imported hazard layer, and its suffix is `.json`.

    The allowlist alone does not exclude it - only the rule that a candidate carries exactly one
    suffix does. Without that, the project's own `data/raw/` makes the stem `hazards` ambiguous
    and the shipped configs refuse to load.
    """
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    layer = raw / "hazards.gpkg"
    layer.write_bytes(b"")
    (raw / "hazards.import.json").write_text("{}")

    cfg = Config.from_dict({"paths": {"hazards": "data/raw/hazards"}}, root=tmp_path)
    assert cfg.path("hazards") == layer


def test_the_checkouts_own_raw_directory_resolves_every_stem():
    """The shipped configs are declared as stems, so they must load against real data.

    Runs against whatever `data/raw/` actually holds in this checkout - the directory that
    caught the sidecar bug - and skips when it is empty, as it is on a fresh clone.
    """
    from landrelease.config import INPUT_KEYS

    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw"
    skip_unless_readable(raw, "the checkout's data/raw")
    present = [p for p in raw.glob("*") if p.is_file()]
    if not present:
        pytest.skip("this checkout has no data/raw layers")

    cfg = load_config(root / "configs" / "default.yaml")
    for key in sorted(INPUT_KEYS):
        cfg.path(key)  # must not raise AmbiguousLayerPathError


def test_the_block_buffer_defaults_to_off_and_is_read_from_the_config(tmp_path):
    """A width changes every cross-validated number, so it arrives from a config, never a default."""
    assert Config.from_dict({}, root=tmp_path).evaluation.block_buffer_m == 0.0

    cfg = Config.from_dict({"evaluation": {"block_buffer_m": 50}}, root=tmp_path)
    assert cfg.evaluation.block_buffer_m == 50.0


def test_a_block_buffer_wider_than_half_a_block_is_refused(tmp_path):
    """No point in a 1,000 m block is more than 500 m from an edge, so 500 m trains on nothing."""
    with pytest.raises(ValueError, match="leaves nothing to train on"):
        Config.from_dict({"evaluation": {"block_size_m": 1000, "block_buffer_m": 500}}, root=tmp_path)
    with pytest.raises(ValueError, match="must be >= 0"):
        Config.from_dict({"evaluation": {"block_buffer_m": -1}}, root=tmp_path)


def test_the_shipped_configs_carry_the_buffer_so_a_workspace_need_not():
    """Both method configs say 50 m, together: they must differ only where ML_PHASE_DELTAS says."""
    import yaml

    for name in ("default.yaml", "ml_phase.yaml"):
        method = yaml.safe_load((ROOT / "configs" / name).read_text())
        assert method["evaluation"]["block_buffer_m"] == 50, name

    workspace = load_config(ROOT / "workspaces" / "_template" / "configs" / "run.yaml")
    assert workspace.evaluation.block_buffer_m == 50, "a workspace inherits it and sets nothing"


# --------------------------------------------------------------- declared CRS (L-15, D3)


def test_paths_crs_declares_a_crs_per_input_and_stays_outside_the_fingerprint(tmp_path):
    from landrelease.config import PathsCfg
    from landrelease.pipeline import _development_fingerprint

    paths = {"rasters": {"ndvi": "data/raw/ndvi.tif"}}
    plain = Config.from_dict({"paths": paths}, root=tmp_path)
    declared = Config.from_dict(
        {"paths": {**paths, "crs": {"roads": "EPSG:32642", "ndvi": "EPSG:4326"}}}, root=tmp_path
    )
    assert declared.declared_crs("roads") == "EPSG:32642"
    assert declared.declared_crs("ndvi") == "EPSG:4326"
    assert declared.declared_crs("hazards") is None
    assert plain.declared_crs("roads") is None
    path_keys = PathsCfg.keys()  # a classmethod returning a frozenset, not dict.keys()
    assert "crs" not in path_keys and not declared.paths.has("crs")
    assert _development_fingerprint(declared) == _development_fingerprint(plain)


@pytest.mark.parametrize(
    ("crs", "message"),
    [
        ({"nonsense": "EPSG:32642"}, r"paths\.crs.*'nonsense'.*not a path key"),
        ({"roads": "not a crs"}, r"paths\.crs\.roads.*'not a crs'"),
    ],
)
def test_paths_crs_with_an_unknown_key_or_an_unparseable_crs_is_refused_by_load_config(tmp_path, crs, message):
    run = _write(tmp_path / "configs/run.yaml", yaml.safe_dump({"paths": {"crs": crs}}))
    with pytest.raises(ValueError, match=message):
        load_config(run)


# --------------------------------------------------------------- one `extends` resolution (L-05)


def test_config_files_lists_the_chain_nearest_first(tmp_path):
    from landrelease.config import config_files

    base = _write(tmp_path / "configs/base.yaml", "project: {seed: 1}\n")
    run = _write(tmp_path / "workspaces/org/configs/run.yaml", "extends: ../../../configs/base.yaml\n")
    assert config_files(run) == [run.resolve(), base.resolve()]
    assert config_files(base) == [base.resolve()]


def test_a_self_referential_config_raises_the_cycle_error_from_the_shared_function(tmp_path):
    from landrelease.config import config_files

    looped = _write(tmp_path / "configs/self.yaml", "extends: self.yaml\nproject: {seed: 1}\n")
    message = r"circular 'extends' in config: self\.yaml -> self\.yaml"
    with pytest.raises(ValueError, match=message):
        config_files(looped)
    with pytest.raises(ValueError, match=message):
        load_config(looped)
    _write(tmp_path / "configs/orphan.yaml", "extends: gone.yaml\n")
    with pytest.raises(FileNotFoundError, match=r"referenced by 'extends' in .*orphan\.yaml"):
        config_files(tmp_path / "configs/orphan.yaml")

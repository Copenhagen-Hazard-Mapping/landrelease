# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from landrelease.config import FEATURE_SETS, Config, load_config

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


def test_path_resolution_is_absolute():
    p = _default().path("hazards")
    assert p.is_absolute()
    assert p.parts[-3:] == ("data", "raw", "hazards.gpkg")


def test_short_form_feature_block_still_works(tmp_path):
    """Older configs used flat layer lists; they must keep loading."""
    cfg = Config.from_dict(
        {"features": {"distance_layers": ["roads", "buildings"], "raster_layers": ["elevation"], "compute_slope": True}},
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
    ],
)
def test_invalid_config_values_are_rejected(tmp_path, block):
    with pytest.raises(ValueError):
        Config.from_dict(block, root=tmp_path)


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
    "features.feature_set": ("expanded", "base"),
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


def test_ml_phase_config_loads_and_selects_the_paper_base_features():
    from landrelease.features import feature_spec

    cfg = load_config(ROOT / "configs" / "ml_phase.yaml")
    assert cfg.models.enabled == ["random_forest", "logistic_regression"]
    assert cfg.features.feature_set == "base"
    # the seven starred features of the paper's Table 1, and no neural model in the way
    assert len(feature_spec(cfg, cfg.features.feature_set)) == 7
    assert not {"fnn", "gnn", "gnn_weighted"} & set(cfg.models.enabled)
    # the DL hyper-parameters survive, so re-enabling is one line
    assert cfg.models.get_params("gnn_weighted"), "gnn_weighted block was dropped"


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
    _write(tmp_path / "configs/method.yaml", """
        project: {seed: 7}
        sampling: {strategy: hybrid, exclusion_buffer_m: 25}
        models:
          enabled: [random_forest, logistic_regression]
          random_forest: {n_estimators: 500, min_samples_leaf: 2}
        predict: {grid_resolution_m: 250}
    """)
    run = _write(tmp_path / "workspaces/org/configs/run.yaml", """
        extends: ../../../configs/method.yaml
        paths: {hazards: data/raw/hazards.gpkg}
        predict: {grid_resolution_m: 1000}
        models:
          random_forest: {n_estimators: 800}
    """)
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
    run = _write(tmp_path / "workspaces/org/configs/run.yaml", """
        extends: ../../../configs/base.yaml
        root: /somewhere/else
    """)
    # `root` in the top-level config is fine; it is a base config declaring it that is ignored
    assert load_config(run).root == Path("/somewhere/else")
    _write(tmp_path / "configs/base.yaml", "root: /hijacked\nproject: {seed: 1}\n")
    _write(tmp_path / "workspaces/org/configs/run2.yaml", "extends: ../../../configs/base.yaml\n")
    assert load_config(tmp_path / "workspaces/org/configs/run2.yaml").root == (
        tmp_path / "workspaces/org").resolve(), "a base config must not dictate the root"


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
    assert cfg.features.feature_set == "base"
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
    run = _write(tmp_path / "elsewhere/configs/run.yaml", """
        extends: ../../../configs/ml_phase.yaml
        project: {seed: 1}
    """)
    with pytest.raises(FileNotFoundError) as excinfo:
        load_config(run)
    message = str(excinfo.value)
    assert "referenced by 'extends'" in message
    assert "relative to the file that declares it" in message
    assert str(run) in message, "the message must name the file that declared it"


def test_provenance_lists_every_documented_deviation():
    """PROVENANCE.md points at `reports/assumptions.md`; the pointer must stay true.

    The list drifted once already: five deviations were named while the file documented
    eleven, so a reader of PROVENANCE.md would have believed the departures were fewer than
    they are. `assumptions.md` is the authority; this only checks the pointer is complete.
    """
    import re

    provenance = re.sub(r"\s+", " ", (ROOT / "PROVENANCE.md").read_text().lower())
    headings = re.findall(r"^### (.+)$", (ROOT / "reports" / "assumptions.md").read_text(), re.M)
    assert headings, "assumptions.md has no ### sections; the check would pass vacuously"
    missing = [h for h in headings if h.strip().lower().split("(")[0].strip() not in provenance]
    assert not missing, (
        "PROVENANCE.md does not mention these deviations documented in reports/assumptions.md: "
        f"{missing}"
    )


def test_provenance_attributes_every_shipped_directory():
    """Every top-level directory must be claimed by one side of the provenance split."""
    provenance = (ROOT / "PROVENANCE.md").read_text()
    skip = {"data", "__pycache__"}
    unattributed = [
        d.name for d in ROOT.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name not in skip
        and f"`{d.name}/" not in provenance and f"`{d.name}`" not in provenance
    ]
    assert not unattributed, (
        f"these directories are attributed to nobody in PROVENANCE.md: {unattributed}"
    )

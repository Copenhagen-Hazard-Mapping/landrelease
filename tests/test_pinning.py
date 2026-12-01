# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``models.pinned``, what a run records of its model parameters, and the two scripts around them.

A pinned model skips ``models.DEFAULTS``: what the config names is passed, and everything else falls to the
library's own default, which the lock holds. The goal is narrow - a later change of ``DEFAULTS`` cannot move a
pinned reference run - so nulls stay dropped (``tests/test_config.py``, ``tests/test_models.py``) as before.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml
from conftest import _small_config_dict
from sklearn.ensemble import RandomForestClassifier

from landrelease import models, synthetic
from landrelease.config import Config, load_config
from landrelease.models import _resolve_params, build_model, parameter_report
from landrelease.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
#: Path keys a pinned copy keeps: what `train` reads, and the seed-independent cell cache.
KEPT_PATHS = {"samples", "splits", "features", "cell_features"}


def _script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    if not path.exists():
        raise ModuleNotFoundError(f"No module named {name!r}: {path} does not exist yet")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pin():
    return _script("pin_model_params")


@pytest.fixture(scope="module")
def compare():
    return _script("compare_metrics")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- resolution


def test_pinned_is_read_and_empty_by_default(tmp_path):
    d = _small_config_dict()
    assert Config.from_dict(d, root=tmp_path).models.pinned == []
    d["models"]["pinned"] = ["random_forest"]
    cfg = Config.from_dict(d, root=tmp_path)
    assert cfg.models.pinned == ["random_forest"]
    assert "pinned" not in cfg.models.params


@pytest.mark.parametrize("value", ["random_forest", [1], ["xgboost"]])
def test_pinned_must_list_enabled_models(tmp_path, value):
    d = _small_config_dict()
    d["models"]["pinned"] = value
    with pytest.raises(ValueError, match="models.pinned"):
        Config.from_dict(d, root=tmp_path)


def test_a_change_of_defaults_moves_an_unpinned_model_but_not_a_pinned_one(tmp_path, monkeypatch):
    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest", "logistic_regression"]
    d["models"]["pinned"] = ["random_forest"]
    cfg = Config.from_dict(d, root=tmp_path)
    before = {name: _resolve_params(cfg, name) for name in cfg.models.enabled}
    changed = {
        "random_forest": {**models.DEFAULTS["random_forest"], "max_features": 0.5, "criterion": "entropy"},
        "logistic_regression": {**models.DEFAULTS["logistic_regression"], "C": 0.1},
    }
    monkeypatch.setattr(models, "DEFAULTS", changed)
    after = {name: _resolve_params(cfg, name) for name in cfg.models.enabled}
    assert after["random_forest"] == before["random_forest"]
    assert after["logistic_regression"] != before["logistic_regression"]
    assert after["logistic_regression"]["C"] == 0.1


def test_a_pinned_model_naming_nothing_gets_library_defaults(tmp_path):
    d = _small_config_dict()
    d["models"]["random_forest"] = {}
    d["models"]["pinned"] = ["random_forest"]
    estimator = build_model(Config.from_dict(d, root=tmp_path), "random_forest").estimator
    library = RandomForestClassifier().get_params()
    got = estimator.get_params()
    assert {k: v for k, v in got.items() if k != "random_state"} == {
        k: v for k, v in library.items() if k != "random_state"
    }


def test_a_null_in_a_pinned_block_is_still_dropped(tmp_path):
    d = _small_config_dict()
    d["models"]["pinned"] = ["random_forest"]
    cfg = Config.from_dict(d, root=tmp_path)
    assert "max_depth" not in cfg.models.get_params("random_forest")
    assert build_model(cfg, "random_forest").estimator.max_depth is None


def test_the_parameter_report_names_what_defaults_would_supply(tmp_path):
    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest", "logistic_regression"]
    d["models"]["random_forest"] = {"n_estimators": 60}
    d["models"]["pinned"] = ["logistic_regression"]
    report = parameter_report(Config.from_dict(d, root=tmp_path))
    assert report["random_forest"] == {
        "pinned": False,
        "named": ["n_estimators"],
        "from_defaults": ["class_weight", "min_samples_leaf", "n_jobs"],
    }
    assert report["logistic_regression"]["pinned"] is True
    assert report["logistic_regression"]["from_defaults"] == []


# --------------------------------------------------------------------------- what a run records


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest", "logistic_regression"]
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    cfg = Config.from_dict(d, root=tmp_path_factory.mktemp("trained"))
    synthetic.generate(cfg)
    pipe = Pipeline(cfg)
    pipe.run_training(pipe.run_features(pipe.run_sampling()))
    return cfg, json.loads(cfg.path("metrics").read_text())


def test_metrics_record_every_resolved_parameter_of_each_model(trained):
    cfg, metrics = trained
    for name in cfg.models.enabled:
        params = metrics["models"][name]["params"]
        assert params == json.loads(json.dumps(models.estimator_params(build_model(cfg, name).estimator)))
        assert set(params) == set(build_model(cfg, name).estimator.get_params())
    assert metrics["models"]["random_forest"]["params"]["n_estimators"] == 60
    assert metrics["models"]["random_forest"]["params"]["max_depth"] is None


def test_metrics_record_the_library_versions(trained):
    _, metrics = trained
    versions = metrics["library_versions"]
    import sklearn

    assert versions["scikit-learn"] == sklearn.__version__
    assert {"numpy", "pandas", "scipy"} <= set(versions)
    assert all(isinstance(v, str) for v in versions.values())


# --------------------------------------------------------------------------- scripts/pin_model_params.py


def _workspace(tmp_path: Path) -> Path:
    """A method config and a workspace config extending it, as the Gate 1 reference is laid out."""
    d = _small_config_dict()
    d.pop("synthetic")
    # The method config names only the tree count, so DEFAULTS supplies min_samples_leaf, n_jobs and class_weight:
    # what a pinned copy has to write out.
    d["models"]["random_forest"] = {"n_estimators": 60}
    method = tmp_path / "method.yaml"
    method.write_text(yaml.safe_dump(d))
    run = tmp_path / "ws" / "configs" / "run_a.yaml"
    run.parent.mkdir(parents=True)
    run.write_text(
        f"# a comment the copy need not keep\nextends: {method}\n"
        "paths:\n  metrics: data/outputs/metrics_a.json\n  heatmap: data/outputs/heatmap_a\n"
        "  samples: data/processed/samples.parquet\n"
        "models:\n  enabled: [random_forest, logistic_regression]\n  random_forest:\n    n_estimators: 60\n"
    )
    return run


def test_the_report_lists_unnamed_defaults_and_prints_no_path(pin, tmp_path, capsys):
    run = _workspace(tmp_path)
    assert pin.main(["--config", str(run)]) == 0
    out = capsys.readouterr().out
    assert "random_forest" in out and "min_samples_leaf" in out
    assert str(tmp_path) not in out


def test_the_pinned_copy_resolves_the_same_parameters_and_pins_every_model(pin, tmp_path):
    run = _workspace(tmp_path)
    before = _sha(run)
    target = run.with_name("run_a_pinned.yaml")
    assert pin.main(["--config", str(run), "--write", str(target), "--suffix", "_pin"]) == 0
    assert _sha(run) == before
    original, copy = load_config(run), load_config(target)
    assert copy.models.pinned == list(original.models.enabled)
    for name in original.models.enabled:
        assert _resolve_params(copy, name) == _resolve_params(original, name)
    assert copy.root == original.root


def test_the_pinned_copy_ignores_a_later_change_of_defaults(pin, tmp_path, monkeypatch):
    run = _workspace(tmp_path)
    target = run.with_name("run_a_pinned.yaml")
    pin.main(["--config", str(run), "--write", str(target), "--suffix", "_pin"])
    copy = load_config(target)
    before = {name: _resolve_params(copy, name) for name in copy.models.enabled}
    monkeypatch.setattr(models, "DEFAULTS", {"random_forest": {"min_samples_leaf": 9, "max_features": 0.3}})
    assert {name: _resolve_params(copy, name) for name in copy.models.enabled} == before


def test_the_pinned_copy_writes_every_output_elsewhere_and_reads_the_same_samples(pin, tmp_path):
    run = _workspace(tmp_path)
    target = run.with_name("run_a_pinned.yaml")
    pin.main(["--config", str(run), "--write", str(target), "--suffix", "_pin"])
    original, copy = load_config(run), load_config(target)
    from landrelease.config import INPUT_KEYS, PathsCfg

    for key in sorted(PathsCfg.keys() - INPUT_KEYS):
        same = copy.path(key) == original.path(key)
        assert same is (key in KEPT_PATHS), key
    assert copy.path("metrics").name == "metrics_a_pin.json"
    assert copy.path("heatmap").name == "heatmap_a_pin"
    for key in sorted(INPUT_KEYS):
        assert copy.path(key) == original.path(key)


@pytest.mark.parametrize("case", ["exists", "same_file"])
def test_the_pin_script_refuses_to_overwrite(pin, tmp_path, case):
    run = _workspace(tmp_path)
    target = run if case == "same_file" else run.with_name("taken.yaml")
    if case == "exists":
        target.write_text("taken\n")
    before = _sha(target)
    assert pin.main(["--config", str(run), "--write", str(target), "--suffix", "_pin"]) != 0
    assert _sha(target) == before


def test_the_pin_script_needs_a_suffix_to_write(pin, tmp_path):
    run = _workspace(tmp_path)
    with pytest.raises(SystemExit):
        pin.main(["--config", str(run), "--write", str(run.with_name("x.yaml"))])


def _unpinned_copy(pin, tmp_path: Path) -> tuple[Path, Path]:
    run = _workspace(tmp_path)
    target = run.with_name("run_a_now.yaml")
    assert pin.main(["--config", str(run), "--write", str(target), "--suffix", "_now", "--mode", "unpinned"]) == 0
    return run, target


def test_an_unpinned_copy_keeps_the_models_and_renames_only_the_outputs(pin, tmp_path):
    # The pinning test for the Gate 1 reference (owner, 2026-11-24): the original config, run with today's code,
    # must give the pinned run's result. The copy only moves the outputs, so that the run overwrites nothing.
    run = _workspace(tmp_path)
    before = _sha(run)
    target = run.with_name("run_a_now.yaml")
    assert pin.main(["--config", str(run), "--write", str(target), "--suffix", "_now", "--mode", "unpinned"]) == 0
    assert _sha(run) == before
    original, copy = load_config(run), load_config(target)
    assert copy.models.pinned == original.models.pinned == []
    assert copy.models.params == original.models.params
    for name in original.models.enabled:
        assert _resolve_params(copy, name) == _resolve_params(original, name)
    assert copy.path("metrics").name == "metrics_a_now.json"
    for key in sorted(KEPT_PATHS):
        assert copy.path(key) == original.path(key)


def test_an_unpinned_copy_follows_a_later_change_of_defaults_as_the_original_does(pin, tmp_path, monkeypatch):
    run, target = _unpinned_copy(pin, tmp_path)
    monkeypatch.setattr(models, "DEFAULTS", {"random_forest": {"min_samples_leaf": 9}})
    original, copy = load_config(run), load_config(target)
    assert _resolve_params(copy, "random_forest") == _resolve_params(original, "random_forest")
    assert _resolve_params(copy, "random_forest")["min_samples_leaf"] == 9


def test_the_pin_script_refuses_an_unknown_mode(pin, tmp_path):
    run = _workspace(tmp_path)
    with pytest.raises(SystemExit):
        pin.main(["--config", str(run), "--write", str(run.with_name("x.yaml")), "--suffix", "_x", "--mode", "half"])


# --------------------------------------------------------------------------- scripts/compare_metrics.py


def _pair(tmp_path: Path, a: dict, b: dict) -> list[str]:
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a))
    pb.write_text(json.dumps(b))
    return ["--a", str(pa), "--b", str(pb)]


BASE = {
    "run_id": "x-1",
    "created_utc": "t1",
    "n_samples": 10,
    "models": {"rf": {"cv": {"mean": {"pod": 0.5, "far": 0.25}, "folds": [{"tp": 3}, {"tp": 4}]}}},
}


def _copy(**changes: float) -> dict:
    b = json.loads(json.dumps(BASE))
    for key, value in changes.items():
        b["models"]["rf"]["cv"]["mean"][key] = value
    return b


def test_equal_artefacts_pass_and_identity_keys_are_ignored(compare, tmp_path, capsys):
    b = _copy(pod=0.5 + 4e-13) | {"run_id": "y-2", "created_utc": "t2"}
    assert compare.main(_pair(tmp_path, BASE, b)) == 0
    out = capsys.readouterr().out
    assert "counts equal: yes" in out and "rounding differences: 0" in out and "equal: yes" in out


def test_the_output_says_the_artefacts_hold_six_decimals(compare, tmp_path, capsys):
    from landrelease.artefacts import ARTEFACT_DECIMALS

    assert ARTEFACT_DECIMALS == 6
    compare.main(_pair(tmp_path, BASE, BASE))
    assert "artefacts hold 6 decimals" in capsys.readouterr().out


@pytest.mark.parametrize(("a", "b"), [(0.123456, 0.123457), (0.25, 0.25 + 3e-9), (0.999999, 1.0), (0.5, 0.499999)])
def test_one_unit_in_the_sixth_decimal_is_a_rounding_difference_and_counted(compare, tmp_path, capsys, a, b):
    # Owner, 2026-11-24: the artefacts hold 6 decimals, so a float that differs by at most one unit in the sixth
    # decimal is reported as a rounding difference, with their count; it does not fail.
    first = _copy(far=a)
    second = _copy(far=b, pod=0.5 + 1e-6)
    assert compare.main(_pair(tmp_path, first, second)) == 0
    out = capsys.readouterr().out
    assert "rounding differences: 2" in out and "equal: yes" in out
    assert "rounding difference: models.rf.cv.mean.far" in out


@pytest.mark.parametrize("by", [2e-6, 1.5e-6, 1.1e-6, 0.01])
def test_more_than_one_unit_fails_and_says_where_and_how_much(compare, tmp_path, capsys, by):
    assert compare.main(_pair(tmp_path, _copy(far=0.25), _copy(far=0.25 + by))) == 1
    out = capsys.readouterr().out
    assert "float differs: models.rf.cv.mean.far" in out and f"{by:.3g}" in out
    assert "equal: no" in out


def test_a_count_that_differs_fails(compare, tmp_path, capsys):
    b = json.loads(json.dumps(BASE))
    b["models"]["rf"]["cv"]["folds"][1]["tp"] = 5
    assert compare.main(_pair(tmp_path, BASE, b)) == 1
    assert "models.rf.cv.folds[1].tp" in capsys.readouterr().out


def test_an_integer_off_by_one_is_not_a_rounding_difference(compare, tmp_path):
    b = json.loads(json.dumps(BASE)) | {"n_samples": 11}
    assert compare.main(_pair(tmp_path, BASE, b)) == 1


def test_params_and_library_versions_only_in_b_are_expected_and_printed(compare, tmp_path, capsys):
    # Owner, 2026-11-24: artefacts from before this phase lack the two records; they are named in an allow-list,
    # printed as expected, and pass.
    b = json.loads(json.dumps(BASE)) | {"library_versions": {"numpy": "2"}}
    b["models"]["rf"]["params"] = {"n_estimators": 5}
    assert set(compare.EXPECTED_ONLY_IN_B) == {"library_versions", "models.*.params"}
    assert compare.main(_pair(tmp_path, BASE, b)) == 0
    out = capsys.readouterr().out
    assert "expected, only in b: library_versions" in out and "expected, only in b: models.rf.params" in out
    assert "equal: yes" in out


@pytest.mark.parametrize(
    "where",
    [
        lambda d: d.update({"extra": 1}),  # another key only in b
        lambda d: d["models"]["rf"]["cv"].update({"params": {"n_estimators": 5}}),  # params, but not models.*.params
        lambda d: d["models"]["rf"]["cv"].update({"library_versions": {}}),  # not at the top
    ],
)
def test_every_other_key_only_in_b_fails(compare, tmp_path, capsys, where):
    b = json.loads(json.dumps(BASE))
    where(b)
    assert compare.main(_pair(tmp_path, BASE, b)) == 1
    assert "only in b:" in capsys.readouterr().out


def test_an_allowed_key_only_in_a_fails(compare, tmp_path, capsys):
    a = json.loads(json.dumps(BASE)) | {"library_versions": {"numpy": "2"}}
    assert compare.main(_pair(tmp_path, a, BASE)) == 1
    assert "only in a: library_versions" in capsys.readouterr().out


def test_a_key_on_one_side_only_fails(compare, tmp_path, capsys):
    b = json.loads(json.dumps(BASE))
    del b["n_samples"]
    assert compare.main(_pair(tmp_path, BASE, b)) == 1
    assert "only in a: n_samples" in capsys.readouterr().out


def test_params_on_both_sides_are_compared(compare, tmp_path, capsys):
    # The pinning test compares two runs of today's code: both carry params, and they must agree.
    a = json.loads(json.dumps(BASE)) | {"library_versions": {"numpy": "2"}}
    a["models"]["rf"]["params"] = {"n_estimators": 5, "max_depth": None}
    b = json.loads(json.dumps(a))
    assert compare.main(_pair(tmp_path, a, b)) == 0
    b["models"]["rf"]["params"]["n_estimators"] = 6
    b["library_versions"]["numpy"] = "3"
    assert compare.main(_pair(tmp_path, a, b)) == 1
    out = capsys.readouterr().out
    assert "models.rf.params.n_estimators" in out and "library_versions.numpy" in out


def test_several_pairs_are_compared_in_order(compare, tmp_path):
    first = _pair(tmp_path, BASE, BASE)
    (tmp_path / "c.json").write_text(json.dumps(BASE))
    other = json.loads(json.dumps(BASE)) | {"n_samples": 11}
    (tmp_path / "d.json").write_text(json.dumps(other))
    args = [*first, "--a", str(tmp_path / "c.json"), "--b", str(tmp_path / "d.json")]
    assert compare.main(args) == 1


# --------------------------------------------------------------------------- scripts/locked_versions.py


@pytest.fixture(scope="module")
def locked():
    return _script("locked_versions")


def _lock(path: Path, versions: dict[str, list[str]]) -> Path:
    blocks = [f'[[package]]\nname = "{n}"\nversion = "{v}"\n' for n, vs in versions.items() for v in vs]
    path.write_text("version = 1\n\n" + "\n".join(blocks))
    return path


GATE1 = {"scikit-learn": ["1.8.0"], "lightgbm": ["4.6.0"], "xgboost": ["3.1.0"], "numpy": ["2.3.0"], "pandas": ["3"]}


def test_unchanged_locks_say_so_per_package(locked, tmp_path, capsys):
    a = _lock(tmp_path / "a.lock", GATE1)
    b = _lock(tmp_path / "b.lock", GATE1 | {"pandas": ["4"]})
    assert locked.main(["--lock", str(a), "--lock", str(b)]) == 0
    out = capsys.readouterr().out
    for name in ("scikit-learn", "lightgbm", "xgboost", "numpy"):
        assert f"{name}: " in out
    assert "pandas" not in out
    assert "changed: no" in out and "changed: yes" not in out


def test_a_changed_version_is_named_and_exits_one(locked, tmp_path, capsys):
    a = _lock(tmp_path / "a.lock", GATE1)
    b = _lock(tmp_path / "b.lock", GATE1 | {"scikit-learn": ["1.9.0"]})
    assert locked.main(["--lock", str(a), "--lock", str(b)]) == 1
    out = capsys.readouterr().out
    line = next(row for row in out.splitlines() if row.startswith("scikit-learn"))
    assert "1.8.0" in line and "1.9.0" in line and "changed: yes" in line


def test_a_package_locked_twice_or_missing_is_shown_as_it_is(locked, tmp_path, capsys):
    a = _lock(tmp_path / "a.lock", {k: v for k, v in GATE1.items() if k != "xgboost"} | {"numpy": ["2.3.0", "1.26"]})
    b = _lock(tmp_path / "b.lock", GATE1)
    assert locked.main(["--lock", str(a), "--lock", str(b)]) == 1
    out = capsys.readouterr().out
    assert "xgboost: old lock absent" in out and "numpy: old lock 1.26, 2.3.0" in out


def test_the_installed_versions_are_shown_beside_the_lock(locked, tmp_path, capsys):
    import sklearn

    a = _lock(tmp_path / "a.lock", GATE1)
    locked.main(["--lock", str(a), "--lock", str(a)])
    assert f"installed {sklearn.__version__}" in capsys.readouterr().out


def test_the_version_script_needs_two_locks(locked, tmp_path):
    a = _lock(tmp_path / "a.lock", GATE1)
    with pytest.raises(SystemExit):
        locked.main(["--lock", str(a)])


# --------------------------------------------------------------------------- landrelease_version (owner, 2026-11-24)


def test_a_different_landrelease_version_is_shown_on_the_first_line_and_does_not_fail(compare, tmp_path, capsys):
    a = json.loads(json.dumps(BASE)) | {"landrelease_version": "0.4.0"}
    b = json.loads(json.dumps(BASE)) | {"landrelease_version": "0.5.0"}
    assert compare.main(_pair(tmp_path, a, b)) == 0
    head = capsys.readouterr().out.splitlines()[0]
    assert "landrelease_version differs: 0.4.0 against 0.5.0" in head and "equal: yes" in head


def test_an_equal_landrelease_version_is_not_mentioned(compare, tmp_path, capsys):
    a = json.loads(json.dumps(BASE)) | {"landrelease_version": "0.4.0"}
    assert compare.main(_pair(tmp_path, a, a)) == 0
    assert "landrelease_version" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update({"landrelease_version": None}),  # only the version text is exempt, not its absence
        lambda d: d.pop("landrelease_version"),
        lambda d: d["models"]["rf"].update({"landrelease_version": "0.5.0"}),  # only at the top
        lambda d: d.update({"hazard_filter": "other"}),  # no other header key gets this treatment
    ],
)
def test_nothing_else_gets_the_version_treatment(compare, tmp_path, change):
    a = json.loads(json.dumps(BASE)) | {"landrelease_version": "0.4.0", "hazard_filter": "targets"}
    a["models"]["rf"]["landrelease_version"] = "0.4.0"
    b = json.loads(json.dumps(a))
    change(b)
    assert compare.main(_pair(tmp_path, a, b)) == 1


# ------------------------------------------------------------------- random-forest thread order (owner, 2026-11-24)
#
# With all cores, a random forest sums its trees' probabilities in thread order: two runs differ by about 2e-16, which
# moves exact ties and so ROC AUC by up to about 1e-3 on a small synthetic set. For the random forest only, a float
# difference up to 1e-4 is listed as a thread-order difference, counted with its maximum, and does not fail.


def _rf_pair(**values: float) -> tuple[dict, dict]:
    a = {"threshold": 0.5, "models": {"random_forest": {"cv": {"roc_auc": 0.8}}, "lightgbm": {"cv": {"roc_auc": 0.7}}}}
    b = json.loads(json.dumps(a))
    for path, value in values.items():
        *keys, last = path.split("__")
        node = b
        for key in keys:
            node = node[key]
        node[last] = value
    return a, b


@pytest.mark.parametrize("by", [5e-5, 1e-4, 2e-6])
def test_a_random_forest_float_within_1e_4_is_a_thread_order_difference(compare, tmp_path, capsys, by):
    a, b = _rf_pair(models__random_forest__cv__roc_auc=0.8 + by)
    assert compare.main(_pair(tmp_path, a, b)) == 0
    out = capsys.readouterr().out
    head = out.splitlines()[0]
    assert "random-forest thread-order differences (at most 0.0001): 1" in head and f"largest {by:.3g}" in head
    assert "thread-order difference: models.random_forest.cv.roc_auc" in out and "equal: yes" in head


def test_one_unit_in_the_sixth_decimal_stays_a_rounding_difference_for_the_random_forest(compare, tmp_path, capsys):
    a, b = _rf_pair(models__random_forest__cv__roc_auc=0.800001)
    assert compare.main(_pair(tmp_path, a, b)) == 0
    head = capsys.readouterr().out.splitlines()[0]
    assert "rounding differences: 1" in head and "thread-order differences (at most 0.0001): 0" in head


@pytest.mark.parametrize(
    "change",
    [
        {"models__random_forest__cv__roc_auc": 0.8 + 1.1e-4},  # beyond the bound
        {"models__lightgbm__cv__roc_auc": 0.7 + 5e-5},  # another model: the strict rule
        {"threshold": 0.5 + 5e-5},  # the header: the strict rule
    ],
)
def test_beyond_the_bound_or_outside_the_random_forest_fails(compare, tmp_path, capsys, change):
    a, b = _rf_pair(**change)
    assert compare.main(_pair(tmp_path, a, b)) == 1
    assert "float differs:" in capsys.readouterr().out


def test_a_random_forest_count_still_compares_exactly(compare, tmp_path):
    a = {"models": {"random_forest": {"cv": {"tp": 3}}}}
    b = {"models": {"random_forest": {"cv": {"tp": 4}}}}
    assert compare.main(_pair(tmp_path, a, b)) == 1


# --------------------------------------------------------------------------- the exact pinning test (owner, 2026-11-24)


def test_a_pinned_copy_reproduces_its_original_exactly_with_the_random_forest_on_one_core(
    pin, compare, tmp_path, capsys
):
    """Original and pinned copy, each trained and predicted: every compared artefact equal, nothing to round.

    On one core the random forest is bit-identical between runs (on all cores it is not; see the thread-order rule),
    so here nothing may differ - not even by rounding or thread order.
    """
    from landrelease import cli, synthetic

    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest", "logistic_regression"]
    d["models"]["random_forest"] = {"n_estimators": 60, "n_jobs": 1}  # DEFAULTS still supplies two parameters
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    run = tmp_path / "configs" / "run.yaml"
    run.parent.mkdir()
    run.write_text(yaml.safe_dump(d))
    synthetic.generate(load_config(run))
    pinned = run.with_name("run_pin.yaml")
    assert pin.main(["--config", str(run), "--write", str(pinned), "--suffix", "_pin"]) == 0
    assert "from DEFAULTS: class_weight, min_samples_leaf" in capsys.readouterr().out
    for command in (["sample"], ["features"]):
        assert cli.main([*command, "--config", str(run)]) == 0
    for config in (run, pinned):
        assert cli.main(["train", "--config", str(config)]) == 0
        assert cli.main(["predict", "--config", str(config), "--model", "random_forest"]) == 0
    original, copy = load_config(run), load_config(pinned)
    pairs = [(original.path(key), copy.path(key)) for key in ("metrics", "oof_metrics", "areal_metrics")] + [
        (original.path("models") / "folds" / "assignment.json", copy.path("models") / "folds" / "assignment.json")
    ]
    args = [arg for a, b in pairs for arg in ("--a", str(a), "--b", str(b))]
    capsys.readouterr()
    assert compare.main(args) == 0
    heads = [line for line in capsys.readouterr().out.splitlines() if line.startswith("pair ")]
    assert len(heads) == 4
    for head in heads:
        assert "equal: yes" in head and "rounding differences: 0" in head
        assert "thread-order differences (at most 0.0001): 0" in head and "largest float difference: 0;" in head
    # The same two runs through the score check: every file and model, nothing differing at all.
    assert compare.main(["--config-a", str(run), "--config-b", str(pinned)]) == 0
    lines = capsys.readouterr().out.splitlines()
    scores = [line for line in lines if line.startswith("score check ")]
    assert len(scores) == 6  # three score files, two models
    assert all("differing rows 0" in line and "largest difference 0;" in line and "held" in line for line in scores)
    assert sum("score check held, forest differences beyond the bounds: 0" in line for line in lines) == 3


# --------------------------------------------------------------------------- the copies write beside the original


def _snapshot(root: Path) -> dict[str, tuple[int, str]]:
    """Every file under ``root``: its modification time in nanoseconds and its sha256."""
    return {
        str(path.relative_to(root)): (path.stat().st_mtime_ns, _sha(path))
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_a_run_with_either_copy_writes_to_no_path_the_original_run_wrote(pin, tmp_path):
    """Original sampled, built, trained and predicted; then the pinned and the unpinned copy trained and predicted.

    Every file that existed after the original run - its artefacts and what it read - must be there afterwards with
    the same modification time and content: a copy may add files, never rewrite or remove one.
    """
    from landrelease import cli

    d = _small_config_dict()
    d["models"]["enabled"] = ["random_forest", "logistic_regression"]
    d["models"]["random_forest"] = {"n_estimators": 20, "n_jobs": 1}
    d["evaluation"]["permutation_importance"] = {"enabled": False}
    run = tmp_path / "configs" / "run.yaml"
    run.parent.mkdir()
    run.write_text(yaml.safe_dump(d))
    synthetic.generate(load_config(run))
    for command in (["sample"], ["features"], ["train"], ["predict", "--model", "random_forest"]):
        assert cli.main([*command, "--config", str(run)]) == 0
    before = _snapshot(tmp_path)
    copies = {"pinned": run.with_name("run_pin.yaml"), "unpinned": run.with_name("run_now.yaml")}
    for mode, copy in copies.items():
        suffix = "_pin" if mode == "pinned" else "_now"
        assert pin.main(["--config", str(run), "--write", str(copy), "--suffix", suffix, "--mode", mode]) == 0
        for command in (["train"], ["predict", "--model", "random_forest"]):
            assert cli.main([*command, "--config", str(copy)]) == 0
    after = _snapshot(tmp_path)
    changed = sorted(name for name, state in before.items() if after.get(name) != state)
    assert changed == []
    for copy in copies.values():
        written = load_config(copy)
        for key in ("metrics", "oof_metrics", "areal_metrics", "predictions", "final_surface"):
            assert written.path(key).is_file(), key
        assert (written.path("models") / "folds" / "assignment.json").is_file()


# --------------------------------------------------------------------------- scripts/artefact_hashes.py


@pytest.fixture(scope="module")
def hashes():
    return _script("artefact_hashes")


def _hashed_run(tmp_path: Path) -> Path:
    run = tmp_path / "configs" / "run.yaml"
    run.parent.mkdir()
    run.write_text(yaml.safe_dump(_small_config_dict()))
    cfg = load_config(run)
    for key in ("metrics", "oof_metrics", "areal_metrics"):
        cfg.path(key).parent.mkdir(parents=True, exist_ok=True)
        cfg.path(key).write_text(json.dumps({"key": key}))
    assignment = cfg.path("models") / "folds" / "assignment.json"
    assignment.parent.mkdir(parents=True)
    assignment.write_text("[0, 1]")
    return run


def test_artefact_hashes_prints_a_label_and_a_hash_per_artefact_and_no_path(hashes, tmp_path, capsys):
    run = _hashed_run(tmp_path)
    cfg = load_config(run)
    assert hashes.main(["--config", str(run)]) == 0
    out = capsys.readouterr().out
    expected = [f"{key} {_sha(cfg.path(key))}" for key in ("metrics", "oof_metrics", "areal_metrics")]
    expected.append(f"fold_assignment {_sha(cfg.path('models') / 'folds' / 'assignment.json')}")
    assert out.splitlines() == expected
    assert str(tmp_path) not in out and ".json" not in out


def test_artefact_hashes_says_absent_and_fails_for_a_missing_artefact(hashes, tmp_path, capsys):
    run = _hashed_run(tmp_path)
    load_config(run).path("areal_metrics").unlink()
    assert hashes.main(["--config", str(run)]) == 1
    assert "areal_metrics absent" in capsys.readouterr().out.splitlines()


def test_artefact_hashes_changes_when_one_byte_changes(hashes, tmp_path, capsys):
    run = _hashed_run(tmp_path)
    hashes.main(["--config", str(run)])
    first = capsys.readouterr().out
    load_config(run).path("oof_metrics").write_text(json.dumps({"key": "oof_metricz"}))
    hashes.main(["--config", str(run)])
    second = capsys.readouterr().out
    differing = [a.split()[0] for a, b in zip(first.splitlines(), second.splitlines(), strict=True) if a != b]
    assert differing == ["oof_metrics"]


# --------------------------------------------------------------------------- forest-derived values, wherever stored
#
# Owner, 2026-11-24: every value that comes from the random forest's scores, in metrics, oof_metrics or an areal
# file of the random forest, gets the thread-order rule - floats up to 1e-4, counts up to max(1, 1e-4 of the count)
# - listed and counted, not failing. Values the scores do not decide (folds, groups, polygons, cells, the inputs)
# and every other model keep the strict rule.

AREAL_SCHEMA = "landrelease/areal_metrics/2"


def _cv(tp: int = 900, n_groups: int = 40) -> dict:
    cv = {"confusion_matrix_total": {"tp": tp, "fp": 100, "tn": 800, "fn": 200}, "n_groups": n_groups}
    cv["folds"] = [{"confusion_matrix": {"tp": tp // 2}}, {"confusion_matrix": {"tp": tp - tp // 2}}]
    return cv


def _forest_metrics(tp: int = 900, n_groups: int = 40) -> dict:
    """The forest's counts as given; LightGBM's fixed, so that only the forest differs."""
    return {"models": {"random_forest": {"cv": _cv(tp, n_groups)}, "lightgbm": {"cv": _cv()}}}


def _forest_oof(n_flagged: int = 500, n_detected: int = 300, n_polygons: int = 400) -> dict:
    pod = {"n_detected": n_detected, "n_polygons": n_polygons, "n_polygons_outside_assessed": 2}
    excluded = {"polygon_pod": dict(pod), "n_cells_excluded": 7}
    row = {"n_flagged": n_flagged, "polygon_pod": pod, "mixed_excluded": excluded}
    return {"models": {"random_forest": {"curve": {"n_flagged": [n_flagged, n_flagged + 10]}, "table": [row]}}}


def _areal(model: str = "random_forest", **values: float) -> dict:
    body = {"schema": AREAL_SCHEMA, "model": model, "threshold": 0.4, "n_cells": 50_000, "n_assessed": 49_000}
    body |= {"n_flagged": 12_000, "n_flagged_hit": 3_000, "n_flagged_partial_overlap": 40, "n_hazard_polygons": 700}
    body |= {"far_per_km2": 1.25, "polygon_overlap_iou": 0.3, "hazard_area_km2": 20.0}
    body |= {"polygon_pod": {"value": 0.8, "n_detected": 560, "n_polygons": 700}}
    for key, value in values.items():
        node = body
        *keys, last = key.split("__")
        for part in keys:
            node = node[part]
        node[last] = value
    return body


def _head(capsys) -> tuple[str, str]:
    out = capsys.readouterr().out
    return out.splitlines()[0], out


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (_forest_metrics(tp=900), _forest_metrics(tp=901)),  # total and one fold, each by 1
        (_forest_oof(n_flagged=500), _forest_oof(n_flagged=499)),  # curve and table
        (_forest_oof(n_detected=300), _forest_oof(n_detected=301)),  # table and mixed-excluded
        (_forest_oof(n_flagged=30_000), _forest_oof(n_flagged=30_003)),  # 1e-4 of 30,003 is 3.0003
    ],
)
def test_a_forest_count_within_the_bound_is_listed_and_does_not_fail(compare, tmp_path, capsys, a, b):
    assert compare.main(_pair(tmp_path, a, b)) == 0
    head, out = _head(capsys)
    assert "counts equal: no" in head and "equal: yes" in head
    assert "random-forest count differences (at most 1 or 0.01 % of the count): " in head
    assert "random-forest count differences (at most 1 or 0.01 % of the count): 0" not in head
    assert "thread-order count difference: models.random_forest." in out


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (_forest_metrics(tp=900), _forest_metrics(tp=902)),  # 2 above max(1, 0.09)
        (_forest_oof(n_flagged=30_000), _forest_oof(n_flagged=30_004)),  # 4 above 3.0004
        (_forest_metrics(n_groups=40), _forest_metrics(n_groups=41)),  # the split, not the scores
        (_forest_oof(n_polygons=400), _forest_oof(n_polygons=401)),  # the hazard layer, not the scores
    ],
)
def test_a_forest_count_beyond_the_bound_or_not_from_the_scores_fails(compare, tmp_path, capsys, a, b):
    assert compare.main(_pair(tmp_path, a, b)) == 1
    head, out = _head(capsys)
    assert "equal: no" in head and "  differs: models.random_forest." in out


def test_another_model_s_count_stays_exact(compare, tmp_path, capsys):
    a, b = _forest_metrics(), _forest_metrics()
    b["models"]["lightgbm"]["cv"]["confusion_matrix_total"]["tp"] += 1
    assert compare.main(_pair(tmp_path, a, b)) == 1
    assert "  differs: models.lightgbm.cv.confusion_matrix_total.tp: 900 against 901" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        {"n_flagged": 12_001},
        {"n_flagged_hit": 3_001},
        {"n_flagged_partial_overlap": 41},
        {"polygon_pod__n_detected": 561},
        {"far_per_km2": 1.25 + 9e-5},
        {"polygon_overlap_iou": 0.3 - 9e-5},
        {"polygon_pod__value": 0.8 + 5e-5},
    ],
)
def test_a_random_forest_areal_file_s_score_values_get_the_rule(compare, tmp_path, capsys, change):
    assert compare.main(_pair(tmp_path, _areal(), _areal(**change))) == 0
    head, _ = _head(capsys)
    assert "equal: yes" in head


@pytest.mark.parametrize(
    "change",
    [
        {"n_hazard_polygons": 701},  # the hazard layer
        {"n_assessed": 49_001},  # the features, not the scores
        {"polygon_pod__n_polygons": 701},
        {"hazard_area_km2": 20.0 + 5e-5},
        {"threshold": 0.4 + 5e-5},
        {"n_flagged": 12_003},  # beyond max(1, 1.2)
        {"far_per_km2": 1.25 + 2e-4},  # beyond 1e-4
    ],
)
def test_a_random_forest_areal_file_s_other_values_stay_strict(compare, tmp_path, change):
    assert compare.main(_pair(tmp_path, _areal(), _areal(**change))) == 1


def test_another_model_s_areal_file_stays_strict(compare, tmp_path):
    a, b = _areal(model="lightgbm"), _areal(model="lightgbm", n_flagged=12_001)
    assert compare.main(_pair(tmp_path, a, b)) == 1


# The head line separates counts from text and structure (owner, 2026-11-25): a differing file name is not a count.


def _texts(n: int) -> tuple[dict, dict]:
    a = json.loads(json.dumps(BASE)) | {"resolved_inputs": {f"k{i:02d}": f"x/{i}.gpkg" for i in range(n)}}
    b = json.loads(json.dumps(a))
    b["resolved_inputs"] = {key: f"/abs/{value}" for key, value in a["resolved_inputs"].items()}
    return a, b


def test_a_differing_text_is_not_a_count_difference(compare, tmp_path, capsys):
    a, b = _texts(1)
    assert compare.main(_pair(tmp_path, a, b)) == 1
    head, out = _head(capsys)
    assert "counts equal: yes" in head and "text and structure equal: no" in head and "equal: no" in head
    assert "  differs: resolved_inputs.k00: differs" in out


def test_a_differing_count_leaves_text_and_structure_equal(compare, tmp_path, capsys):
    b = json.loads(json.dumps(BASE)) | {"n_samples": 11}
    assert compare.main(_pair(tmp_path, BASE, b)) == 1
    head, _ = _head(capsys)
    assert "counts equal: no" in head and "text and structure equal: yes" in head


@pytest.mark.parametrize("change", [{"flag": True}, {"models": {"rf": {"cv": {"mean": {"pod": 0.5}}}}}])
def test_a_key_on_one_side_a_list_length_or_a_boolean_is_structure(compare, tmp_path, capsys, change):
    a = json.loads(json.dumps(BASE)) | {"flag": False}
    b = json.loads(json.dumps(a)) | change
    b.setdefault("models", {})["rf"]["cv"].setdefault("folds", [{"tp": 3}, {"tp": 4}, {"tp": 5}])
    assert compare.main(_pair(tmp_path, a, b)) == 1
    head, _ = _head(capsys)
    assert "counts equal: yes" in head and "text and structure equal: no" in head


def test_equal_artefacts_say_text_and_structure_equal(compare, tmp_path, capsys):
    assert compare.main(_pair(tmp_path, BASE, BASE)) == 0
    assert "text and structure equal: yes" in _head(capsys)[0]


# Every difference can be seen (owner, 2026-11-25): a count per top-level key when the list is cut, `--all` for all.


def test_a_cut_list_counts_its_differences_per_top_level_key(compare, tmp_path, capsys):
    a, b = _texts(25)
    b["n_samples"] = 11
    assert compare.main(_pair(tmp_path, a, b)) == 1
    out = capsys.readouterr().out
    assert out.count("  differs: ") == 20 and "  ... and 6 more difference(s)" in out
    assert "  differences by top-level key: n_samples 1, resolved_inputs 25" in out


def test_all_lists_every_difference_and_cuts_nothing(compare, tmp_path, capsys):
    a, b = _texts(25)
    assert compare.main([*_pair(tmp_path, a, b), "--all"]) == 1
    out = capsys.readouterr().out
    assert out.count("  differs: resolved_inputs.") == 25
    assert "more difference(s)" not in out and "by top-level key" not in out


def test_a_short_list_has_no_count_per_key(compare, tmp_path, capsys):
    a, b = _texts(3)
    compare.main(_pair(tmp_path, a, b))
    assert "by top-level key" not in capsys.readouterr().out


def test_a_cut_list_of_notes_counts_them_per_top_level_key(compare, tmp_path, capsys):
    a = json.loads(json.dumps(BASE)) | {"extra": [0.5] * 25}
    b = json.loads(json.dumps(a)) | {"extra": [0.5 + 1e-6] * 25}
    assert compare.main(_pair(tmp_path, a, b)) == 0
    out = capsys.readouterr().out
    assert "  notes by top-level key: extra 25" in out
    assert compare.main([*_pair(tmp_path, a, b), "--all"]) == 0
    assert capsys.readouterr().out.count("  rounding difference: extra[") == 25


# A forest ranking is compared by feature name (owner, 2026-11-25): a swap of positions between features whose values
# agree within the bounds is listed and does not fail. Other models, other feature sets and other values stay strict.


def _ranking(values: dict[str, float], model: str = "random_forest", key: str = "importance") -> dict:
    ranking = [{"feature": f, "value": v} for f, v in values.items()]
    return {"models": {model: {"cv": {key: {"ranking": ranking, "scorer": "roc_auc"}}}}}


ZEROS = {"f_a": 0.25, "f_b": 0.0, "f_c": -0.0, "f_d": -0.0, "f_e": -0.0002}


def _swap(values: dict[str, float], i: int, j: int) -> dict[str, float]:
    items = list(values.items())
    items[i], items[j] = items[j], items[i]
    return dict(items)


@pytest.mark.parametrize(
    ("b_values", "note"),
    [
        (_swap(ZEROS | {"f_c": 0.0}, 2, 4), "rank order differs: models.random_forest.cv.importance.ranking[2]"),
        (_swap(ZEROS, 1, 3), "rank order differs: models.random_forest.cv.importance.ranking[1]"),
        (_swap(ZEROS | {"f_b": 5e-5}, 1, 2), "thread-order difference: models.random_forest.cv.importance.ranking"),
    ],
)
def test_a_forest_rank_swap_within_the_bounds_is_listed_and_does_not_fail(compare, tmp_path, capsys, b_values, note):
    assert compare.main(_pair(tmp_path, _ranking(ZEROS), _ranking(b_values))) == 0
    head, out = _head(capsys)
    assert "equal: yes" in head and "random-forest rank-order differences: 0" not in head
    assert note in out and "at rank" in out
    assert "f_c" not in out and "f_b" not in out  # no feature name is printed


def test_the_rank_note_says_where_a_s_feature_sits_in_b(compare, tmp_path, capsys):
    compare.main(_pair(tmp_path, _ranking(ZEROS), _ranking(_swap(ZEROS, 2, 4))))
    out = capsys.readouterr().out
    assert "  rank order differs: models.random_forest.cv.importance.ranking[2]: a's feature at rank 4 in b" in out
    assert "  rank order differs: models.random_forest.cv.importance.ranking[4]: a's feature at rank 2 in b" in out
    assert "random-forest rank-order differences: 2" in out


def test_an_impurity_ranking_of_the_forest_gets_the_same_rule(compare, tmp_path):
    a, b = _ranking(ZEROS, key="impurity"), _ranking(_swap(ZEROS, 2, 3), key="impurity")
    assert compare.main(_pair(tmp_path, a, b)) == 0


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (_ranking(ZEROS), _ranking(_swap(ZEROS | {"f_c": 0.001}, 2, 0))),  # by name 0.001 apart: beyond 1e-4
        (_ranking(ZEROS), _ranking({"f_e_": 0.0} | {k: v for k, v in ZEROS.items() if k != "f_e"})),  # other set
        (_ranking(ZEROS, model="lightgbm"), _ranking(_swap(ZEROS, 2, 3), model="lightgbm")),  # not the forest
        (_ranking(ZEROS), _ranking(dict(list(ZEROS.items())[:4]))),  # a feature fewer
    ],
)
def test_a_rank_swap_beyond_the_bounds_or_outside_the_rule_fails(compare, tmp_path, a, b):
    assert compare.main(_pair(tmp_path, a, b)) == 1


def test_a_ranking_with_a_duplicated_feature_compares_by_position(compare, tmp_path, capsys):
    a = _ranking(ZEROS)
    a["models"]["random_forest"]["cv"]["importance"]["ranking"].append({"feature": "f_a", "value": -1.0})
    b = json.loads(json.dumps(a))
    rows = b["models"]["random_forest"]["cv"]["importance"]["ranking"]
    rows[2], rows[3] = rows[3], rows[2]
    assert compare.main(_pair(tmp_path, a, b)) == 1
    assert "rank order differs" not in capsys.readouterr().out


def test_without_the_score_check_a_differing_input_path_fails(compare, tmp_path, capsys):
    a = json.loads(json.dumps(BASE)) | {"resolved_inputs": {"roads": "/srv/x/ws/raw/roads.gpkg"}}
    b = json.loads(json.dumps(BASE)) | {"resolved_inputs": {"roads": "raw/roads.gpkg"}}
    assert compare.main(_pair(tmp_path, a, b)) == 1
    assert "  differs: resolved_inputs.roads: differs" in capsys.readouterr().out

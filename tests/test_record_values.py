# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""``scripts/record_values.py``: two local reads of the hazard layer (owner, 2026-12-04, items 2c and 4).

Written before the script. Pinned: ``states`` prints per raw status (an index; the label only with
``--show-labels``) its records and their label states and evidence, names from the code only; ``family-template``
writes the template of the family map, refuses to overwrite one, and prints counts only; no path in the output.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
from tuning_fixtures import build_run

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("record_values", REPO / "scripts" / "record_values.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["record_values"] = module
    spec.loader.exec_module(module)
    return module


V = _load()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("record_values")
    path, _ = build_run(root)
    return path, root


def test_the_states_per_status_by_hand():
    frame = pd.DataFrame(
        {
            "source_status": ["Open", "Closed", "Open", None, "Rejected"],
            "label_state": ["positive", "zero", "positive", "unknown", "positive"],
            "label_evidence": ["cha_class", "cancellation", "finds", "none", "invented"],
        }
    )
    lines = V.state_lines(frame, "source_status", show_labels=False)
    assert lines[0] == "records 5; raw statuses 3, records without a status 1"
    # sorted labels: Closed [0], Open [1], Rejected [2], then missing
    assert "status [0]: records 1; label_state zero 1; label_evidence cancellation 1" in lines
    assert "status [1]: records 2; label_state positive 2; label_evidence finds 1, cha_class 1" in lines
    assert "status [2]: records 1; label_state positive 1; label_evidence other 1" in lines
    assert "status [missing]: records 1; label_state unknown 1; label_evidence none 1" in lines
    shown = V.state_lines(frame, "source_status", show_labels=True)
    assert "status Rejected [2]: records 1; label_state positive 1; label_evidence other 1" in shown


def test_the_states_of_a_layer_without_the_state_columns():
    lines = V.state_lines(pd.DataFrame({"s": ["a", "b"]}), "s", show_labels=False)
    assert "status [0]: records 1; label_state (no column); label_evidence (no column)" in lines


def test_the_states_command_on_a_run(run, capsys):
    path, root = run
    assert V.main(["states", "--config", str(path), "--status-column", "type"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("records ") and "status [0]: records " in out
    assert "AP" not in out and str(root) not in out
    assert V.main(["states", "--config", str(path), "--status-column", "absent"]) == 1
    assert "no column" in capsys.readouterr().err


def test_the_family_template_is_written_once_with_counts_only(run, capsys, tmp_path):
    path, root = run
    out_file = tmp_path / "families.csv"
    argv = ["family-template", "--config", str(path), "--type-column", "type", "--out", str(out_file)]
    assert V.main(argv) == 0
    out = capsys.readouterr().out
    assert "distinct type values 3" in out and "template written with 3 rows" in out
    assert "AP" not in out and str(tmp_path) not in out and str(root) not in out
    table = pd.read_csv(out_file, dtype=str, keep_default_na=False)
    assert sorted(table["raw_value"]) == ["AP", "AT", "UXO"]
    assert V.main(argv) == 1
    assert "exists" in capsys.readouterr().err

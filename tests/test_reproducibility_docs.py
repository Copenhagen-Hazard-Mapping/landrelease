# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""What a reader of a fresh clone is told: the README's chain from inputs to a reported run, its
layout, its test install, the third-party notices, and no pointer into the git-ignored ``specs/``.

These read the shipped text only. They pin what the documentation promises, not its wording.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from landrelease.cli import build_parser

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text(encoding="utf-8")
THIRD_PARTY = (REPO / "THIRD_PARTY_DATA.md").read_text(encoding="utf-8")
CHAIN_HEADING = "## From inputs to a reported run"
CHAIN_ORDER = [
    "scripts/fetch_rasters.py",
    "scripts/merge_hazards.py",
    "scripts/filter_layer.py",
    "landrelease check",
    "landrelease sample",
    "landrelease features",
    "landrelease train",
    "landrelease predict",
    "landrelease audit",
    "scripts/explain_cells.py",
    "scripts/describe_run.py",
    "scripts/input_manifest.py",
]

#: Directories and files a clone receives that hold text. ``data/``, ``inherited/``, ``specs/`` and the
#: workspaces other than the template are never shipped.
SHIPPED = ["src", "scripts", "tests", "docs", "configs", "parser", "notebooks", "workspaces/_template"]
SHIPPED_FILES = ["README.md", "THIRD_PARTY_DATA.md", "PROVENANCE.md", "CITATION.cff", "pyproject.toml"]
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".cff", ".txt", ".json", ".ipynb"}

#: Where ``specs/`` may still be named. The two configs are byte-pinned by tests and go to the public-
#: release history scan; the two test modules name ``specs/`` to explain why they skip it; this module
#: names it to forbid it.
SPECS_ALLOWED = {
    "configs/default.yaml",
    "configs/ml_phase.yaml",
    "tests/test_artifact_integrity.py",
    "tests/test_config.py",
    "tests/test_dataset_names_guard.py",
    "tests/test_reproducibility_docs.py",
}


def _chain() -> str:
    start = README.index(CHAIN_HEADING)
    end = README.index("\n## ", start + len(CHAIN_HEADING))
    return README[start:end]


def _subcommands() -> set[str]:
    actions = [a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction)]
    return set(actions[0].choices)


def test_the_chain_names_only_commands_and_scripts_that_exist():
    chain = _chain()
    commands = set(re.findall(r"\blandrelease ([a-z][a-z-]*)\s+--config", chain))
    scripts = set(re.findall(r"\bscripts/([A-Za-z_]+\.py)\b", chain))
    assert commands, "the chain names no landrelease command"
    assert commands <= _subcommands(), sorted(commands - _subcommands())
    assert scripts, "the chain names no script"
    assert [s for s in sorted(scripts) if not (REPO / "scripts" / s).is_file()] == []


def test_the_chain_runs_from_acquisition_to_the_manifest_in_order():
    chain = _chain()
    positions = [chain.find(step) for step in CHAIN_ORDER]
    assert -1 not in positions, [s for s, p in zip(CHAIN_ORDER, positions, strict=True) if p == -1]
    assert positions == sorted(positions)


def test_the_stage_list_includes_audit():
    stages = README[README.index("Individual stages are also exposed") :]
    assert "landrelease audit    --config $W" in stages[: stages.index("```\n\n")]


def test_the_layout_lists_every_module():
    layout = README[README.index("## Layout") :]
    modules = sorted(p.name for p in (REPO / "src" / "landrelease").glob("*.py") if p.name != "__init__.py")
    assert [m for m in modules if f"── {m}" not in layout] == []
    assert "── styles/" in layout


def test_the_readme_names_the_install_the_tests_need():
    assert "uv sync --locked --all-extras" in README


def test_SOURCE_is_described_by_its_initiating_actor_not_an_event_type():
    row = next(line for line in README.splitlines() if "ml_phase_rs_llm_SOURCE.yaml" in line and line.startswith("|"))
    assert "SOURCE" in row
    assert "each with the event's type" not in row


def _shipped_text_files() -> list[Path]:
    files = [REPO / name for name in SHIPPED_FILES]
    for folder in SHIPPED:
        files += [p for p in (REPO / folder).rglob("*") if p.is_file() and p.suffix in TEXT_SUFFIXES]
    return [p for p in files if "__pycache__" not in p.parts]


def test_no_shipped_text_points_into_specs():
    offenders = [
        p.relative_to(REPO).as_posix()
        for p in _shipped_text_files()
        if p.relative_to(REPO).as_posix() not in SPECS_ALLOWED and "specs/" in p.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_third_party_carries_the_copernicus_notice_and_liability_sentence_verbatim():
    flat = " ".join(THIRD_PARTY.split())
    assert (
        '"produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH '
        '2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved"'
    ) in flat
    assert (
        '"The organisations in charge of the Copernicus programme by law or by delegation do not incur any '
        'liability for any use of the Copernicus WorldDEM-30"'
    ) in flat


def test_third_party_names_every_open_dataset_a_run_fetches():
    for name in ("Copernicus DEM GLO-30", "WorldPop", "Impact Observatory", "ESA WorldCover"):
        assert name in THIRD_PARTY, name


def test_third_party_states_the_terms_of_the_client_supplied_data():
    flat = " ".join(THIRD_PARTY.split())
    assert "## Context layers supplied by CHM" in THIRD_PARTY
    assert "are to be confirmed by CHM" in flat
    assert "© OpenStreetMap contributors" in flat
    assert "**non-commercial** NGO access" in flat
    assert "**Commercial use is not permitted.**" in flat
    assert "needs their own access" in flat


# Personal data (release addition, 2026-11-13): the README says what the parser copies from a completion form and
# what the pipeline keeps; both claims are pinned against the code. Synthetic text only.

PERSONAL_DATA_HEADING = "## Personal data"


def _personal_data() -> str:
    start = README.index(PERSONAL_DATA_HEADING)
    end = README.find("\n## ", start + len(PERSONAL_DATA_HEADING))
    return " ".join(README[start : end if end != -1 else None].split())


def _parser_module():
    import importlib.util
    import sys

    path = REPO / "parser" / "parse_completion_reports.py"
    spec = importlib.util.spec_from_file_location("parse_completion_reports", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["parse_completion_reports"] = module
    spec.loader.exec_module(module)
    return module


def test_the_personal_data_section_names_the_parsers_free_text_its_outputs_and_the_filter_option() -> None:
    section = _personal_data()
    for phrase in ("`notes`", "`findings`", "`--out`", "`--quarantine`", "`--report`", "`--keep`", "masks nothing"):
        assert phrase in section, phrase
    parser = (REPO / "parser" / "parse_completion_reports.py").read_text(encoding="utf-8")
    for option in ("--out", "--quarantine", "--report"):
        assert f'ap.add_argument("{option}"' in parser
    assert 'parser.add_argument("--keep"' in (REPO / "scripts" / "filter_layer.py").read_text(encoding="utf-8")


def test_the_parser_copies_a_forms_paragraphs_into_notes_and_the_hazard_import_drops_them(tmp_path: Path) -> None:
    import docx

    from landrelease.hazards import OUTPUT_COLUMNS

    document = docx.Document()
    document.add_paragraph("Team leader: Zorvel Quandt (invented)")
    document.add_paragraph("Remarks: made-up text.")
    path = tmp_path / "form.docx"
    document.save(str(path))
    parser = _parser_module()
    record = parser.Record(stem="form")
    parser.read_docx(path, record)
    assert record.notes == "Team leader: Zorvel Quandt (invented) Remarks: made-up text."
    assert not {"notes", "findings"} & set(OUTPUT_COLUMNS)


#: CHM item 9 (2026-11-16): reports go privately to both maintainers through the Security tab; no person, no address.
REPORTING = (
    "Report a suspected vulnerability privately to the maintainers at Copenhagen Hazard Mapping and GeoLambda GmbH, "
    "through GitHub's private vulnerability reporting: on the repository page, open the **Security** tab and choose "
    "**Report a vulnerability**. Do not use public issues, pull requests or discussions for vulnerabilities."
)
MAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def test_the_security_policy_sends_reports_to_both_maintainers_through_the_security_tab() -> None:
    text = (REPO / "SECURITY.md").read_text(encoding="utf-8")
    assert REPORTING in " ".join(text.split())
    assert not MAIL_ADDRESS.search(text)


def test_the_readme_sends_reports_to_the_maintainers_through_the_security_tab() -> None:
    readme = " ".join(README.split())
    assert "privately, to the maintainers, through the repository's **Security** tab" in readme
    assert "[`SECURITY.md`](SECURITY.md)" in readme


def test_the_citation_names_the_repository_by_its_address() -> None:
    """The repository keeps its address when it goes public (owner, 2026-11-18)."""
    text = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    assert 'repository-code: "https://github.com/Copenhagen-Hazard-Mapping/landrelease"\n' in text

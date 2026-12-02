# Provenance of the code in this repository

This repository records where its code comes from. The distinction matters for
licensing, for review, and for knowing which code has tests behind it.

> **Note.** This file did not exist before 2026-08-27. It was referenced as the mechanism for
> this distinction, so it is written down here rather than left implicit.

## Written by Gerrit Tombrink (GeoLambda GmbH)

| path | what |
|---|---|
| `src/landrelease/` | the ML pipeline and the provenance guards — the tested core |
| `tests/` | the test suite |
| `configs/`, `notebooks/` | configuration, analysis |
| `docs/` | shipped references for reading the artefacts: `metrics.md` (both metrics files), `check-report.md` (the `check --json` report) and `rasters-provenance.md` (the raster acquisition sidecar) |
| `parser/` | the FSD/DMA report parser (`parse_completion_reports.py`, `chm_geo.py`) and the IMSMA v22 form schema (`imsma_v22.json`) |
| `scripts/` | one-off audits and repository tooling (`audit_buffer0_damage.py`, `check_spdx_headers.py`, `fetch_rasters.py`) |
| `workspaces/` | the per-deployment workspace scaffolding and its template |
| `README.md`, `PROVENANCE.md`, `CITATION.cff`, `pyproject.toml`, `uv.lock`, `.gitignore`, `.pre-commit-config.yaml` | project metadata |

The parser in this repository renames its region-specific identifiers to neutral names: `REGION_BBOX`, `in_region`
and the validation flag `outside_region_bbox`. Output compared with a copy that predates the rename needs that flag
mapped.

One exception: `src/landrelease/corpus_stats.py` reproduces an FSD `iedType`
vocabulary together with two small normalisation functions (`_normalize`,
`harmonize_fsd`) from CHM's internal pilot repository (its merge script), written by CHM staff, kept byte-identical deliberately
so the two stay in step. CHM is a joint copyright holder of this repository; the
origin is recorded in the source comments at each site.

Covered by the Apache-2.0 licence in `LICENSE` and the attribution in `NOTICE`.

## Inherited from Copenhagen Hazard Mapping

None is published here, with the single exception recorded above.

Material received from CHM during the engagement — a data ingestion and
preprocessing pipeline built against the NEC platform — is held outside this
repository and excluded by `.gitignore`. It was written by a single CHM contributor
and is withheld pending CHM's written decision on whether, and under what terms, it
may be released. Should it be published later, it will be placed under `inherited/`,
listed here with that decision, and carry per-file modification notices as
required by section 4(b) of the licence.

This material is separate from the question of clean-room status below: it is
ingestion infrastructure, not an implementation of the reference paper's method.

Filenames of the withheld material appear in `tests/test_inherited_entrypoints.py`
and in source comments in `corpus_stats.py`, because they document origin. That is
deliberate. No content from those files is reproduced beyond the exception
recorded above.

## Data

**No hazard evidence is distributed with this repository.** As of 2026-08-31 the FSD/DMA
completion-report corpus and everything derived from it — the parsed GeoJSON, the validation
report, the built hazard layer — is excluded by `.gitignore`, along with every other
data-shaped file, by extension, anywhere in the tree. A clone contains code, configuration
and analysis notes; it contains no coordinates, no record identifiers and no place names from
the corpus. `tests/test_artifact_integrity.py` enforces that, and the test suite runs entirely
on data it generates itself.

The corpus itself remains restricted material and lives outside the repository. It carries
device-level coordinates for live contaminated ground and, in the completion reports, the
names of the people who cleared it; share it only with recognised mine-action actors — see
`docs/ethics_and_risks.md`.

Fabricated data is guarded in both directions by `landrelease.provenance`: synthetic records
may not be read as evidence, and the scene generator may not overwrite a layer declaring
`dataProvenance: real`.

## Relationship to the reference paper

The method implemented in `src/landrelease/` is taken from the published description in
Cirillo, Solmaz, Peng, Bizer & Jebens (2024), *Desk-AId: Humanitarian Aid Desk Assessment with
Geospatial AI for Predicting Landmine Areas*, arXiv:2405.09444,
https://doi.org/10.48550/arXiv.2405.09444.

**This repository is not that system, and contains no code from it.** It is an independent
implementation written from the paper alone. The authors' own implementation has deliberately
never been consulted, and the clean-room status of this code depends on that remaining true.

Two consequences for how the work is described:

* The paper is **cited**, by author, title and arXiv identifier. That citation reproduces the
  paper's title verbatim, which is why the authors' system name appears in it — renaming
  someone else's paper would be a mis-citation.
* The paper's **system name is not used as a label for this software**, anywhere. In code and
  in reports the source is called *the reference paper*. Calling this pipeline by that name
  would assert a lineage it does not have.

Where this implementation departs from the paper — the coordinate reference system, distance
to lines, hard-negative placement, graph edge weights, graph convolution at inference time,
the neural network implementation, held-out study areas, what a positive label means, negatives
on released land, missing values, geometry repair, cross-validation, detection metrics: PoD, FAR, polygon overlap
and the hyperparameter search —
each deviation and its reasoning is recorded in `docs/assumptions.md`. That file is the authority; this list is a pointer to it.

## Third-party

The reference paper is not our work and is **not** redistributed here. It is cited by
author, title and identifier (arXiv:2405.09444); fetch it from arXiv if you need it.
Nothing third-party is vendored into this repository.

---

Maintained by GeoLambda GmbH. Last reviewed: 2026-09-08.

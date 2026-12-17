# LandRelease

Geospatial machine-learning pipeline for humanitarian mine-action desk assessment.

It turns known hazardous areas and supporting geospatial layers into an area-level risk map
for expert prioritisation.

**Status:** version 0.2.0. Before 1.0, commands, config keys and file formats may change between releases.

**A score, not a probability.** Every grid cell gets a score between 0 and 1. The score ranks cells against each
other; it is not a calibrated probability that a cell is contaminated. Names in the code and the files keep the
word risk (`risk`, `risk_level`, `risk_thresholds`); they mean this score.

The method is taken from the published description in Cirillo, Solmaz, Peng, Bizer & Jebens
(2024), *Desk-AId: Humanitarian Aid Desk Assessment with Geospatial AI for Predicting Landmine
Areas*, [arXiv:2405.09444](https://arxiv.org/abs/2405.09444),
https://doi.org/10.48550/arXiv.2405.09444 — referred to throughout as
**the reference paper**.

> **This is not that system.** LandRelease is an independent implementation written from the
> paper alone. No code from the authors' implementation was consulted, and none is included.
> Where this pipeline departs from the paper — the coordinate reference system, the
> hard-negative geometry, the graph edge weighting, the neural networks — the deviation is
> listed in [`PROVENANCE.md`](PROVENANCE.md).

```
raw layers ──▶ sampling ──▶ feature generation ──▶ model training ──▶ spatial evaluation ──▶ risk export
```

1. Load hazard polygons and the supporting layers (boundary, roads, waterways, buildings,
   POIs, controlled areas, conflict events, elevation, population).
2. Sample **positive** points inside known hazardous areas — two per polygon, regardless of
   polygon size. Which records count as positive evidence is explicit:
   `sampling.positive_label_states` defaults to `[positive, unknown]` and **excludes `zero`**,
   a record whose findings list was parsed and was empty, i.e. ground that was surveyed and
   found clear. Admitting `unknown` is a weak-supervision choice with consequences.
3. Sample **negative** points with `random`, `hard` or `hybrid` strategies. Hard negatives sit
   at a fixed distance (50 / 500 / 5000 m) from a hazard, on the reasoning that ground close to
   a confirmed hazardous area was far more likely surveyed — and found clear — than remote ground.
   That reasoning is an assumption: the pipeline holds no record that such ground was surveyed.
   Under `hybrid`, released land (`label_state: zero`) adds negatives inside it, stratum `zero_land`,
   capped at `zero_land_fraction` of the other negatives — 0.0, off, in all six shipped configs (four inherit it
   from `ml_phase.yaml`).
4. Generate the paper's feature table: distance-to-layer, nearest-hub type, carried attributes,
   raster samples and terrain slope.
5. Train Random Forest, Logistic Regression, a feedforward network and a graph convolutional
   network over the five-nearest-neighbour location graph (optionally XGBoost / LightGBM / CatBoost).
6. Evaluate with **spatially blocked** cross-validation and the negative-sampling matrix.
   Declared study areas are removed from the development data *and* are not scored unless
   `--holdout` is passed, so tuning cannot quietly spend the held-out region; each scored run
   is appended to an audit log with a fingerprint of the settings used. Reported in mine-action
   terms as well as machine-learning ones: PoD with a Wilson interval, a false-alarm rate and
   false alarms per km² searched, and the overlap between flagged cells and hazard polygons —
   every field defined in [`docs/metrics.md`](docs/metrics.md).
7. Export each cell's score and its risk band — five bands, cut at the score thresholds
   `evaluation.risk_thresholds` — as a GeoPackage for GIS review.

> This project predicts **area-level risk** for expert prioritisation: it flags and ranks areas that
> resemble recorded hazards, but does **not** detect explosive ordnance, and is decision-support only.

## What it is for, and what it is not

- **It is decision support for prioritising survey:** it ranks ground so that experts know where to look first.
- **It never cancels or releases land.** Those are decisions people take, on evidence a desk ranking does not give.
- **Lower priority does not mean safe.** A cell in the lowest class or band can be contaminated.
- **It learns only from recorded hazards.** Ground that was never surveyed has no record, so it can rank low for that
  reason alone.
- **Far from any record, the ranking is not tested.** Every test measures it against recorded hazards; where there
  are none, there is nothing to measure it against.

Read [`docs/ethics_and_risks.md`](docs/ethics_and_risks.md) and [`docs/assumptions.md`](docs/assumptions.md) before
any operational use.

## Install

```bash
git clone https://github.com/Copenhagen-Hazard-Mapping/landrelease.git
cd landrelease
uv sync --locked              # reproducible, hash-verified install from uv.lock (preferred)
```

The base install covers random forest and logistic regression. A full run of the reference configuration
(`ml_phase_rs_llm`) trains all four models, and LightGBM and XGBoost are in the `boosting` extra; this install has been
verified in a fresh clone:

```bash
uv sync --locked --extra boosting
```

Or with pip, selecting only the parts you need:

```bash
pip install -e .              # core pipeline (RF, LR, FNN, GNN — no deep-learning framework needed)
pip install -e ".[boosting]"  # optional LightGBM / CatBoost / XGBoost
pip install -e ".[dev]"       # tests + linter
pip install -e ".[parser]"    # parser/: .docx / .xlsx / .pdf completion reports
pip install -e ".[analysis]"  # notebooks/: plotting deps for the corpus overview (bring your own Jupyter)
pip install -e ".[crosscheck]"  # optional `mgrs` cross-check in the parser
pip install -e ".[tuning]"    # Optuna, for `landrelease tune`
```

Extras are additive: `pip install -e ".[dev,parser]"` installs the core plus both.

The `dev` extra covers the tests and linter, but the pre-commit secret scan also needs
`gitleaks` installed locally (`brew install gitleaks`, or your distribution's package).

`uv.lock` is the real pin; the floors in `pyproject.toml` only stop a plain `pip install`
resolving to an ancient release. Prefer `uv sync --locked` anywhere reproducibility matters.

Python >= 3.11 is required, and the lock resolves in three bands — 3.11, 3.12–3.13, and
3.14+ (numpy 2.4.6 on 3.11, 2.5.2 from 3.12). Note that **Ubuntu 22.04 ships Python 3.10**,
below the floor — there, `uv sync` is the easy route because it fetches a suitable
interpreter itself; a bare `pip install -e .` will fail on the Python version, not on the
libraries. Ubuntu 24.04 ships 3.12 and needs nothing special. The wheels for the whole
geospatial stack (GDAL, GEOS, PROJ via pyogrio/rasterio/shapely/pyproj) are manylinux, so no
`apt-get install libgdal-dev` is needed.

`.python-version` names 3.14, the version the test suite is run on, so `uv sync` picks it; the
lock still resolves for 3.11 and later. **To run the tests from a fresh clone, install every extra**:

```bash
uv sync --locked --all-extras
uv run python -m pytest
```

Use `python -m pytest`, so the project's environment runs the tests and not another pytest on the
`PATH`. Some tests skip by design: the place-name guard unless `LANDRELEASE_GUARD_TERMS` points to a
local terms file, and tests that need the non-public corpus, the inherited CHM code (`inherited/`) or
run artefacts.

The test run shows many warnings, mostly a `DeprecationWarning` from joblib under NumPy 2.5; they come from
libraries and do not affect the results.

Some tests draw a figure (matplotlib, the `analysis` extra) or fit a boosting model (the
`boosting` extra).

## Using it on your own data

Clone this repository, then create one **workspace** per deployment. Everything a run reads
and writes stays inside that workspace, so several organisations can share one checkout
without touching each other's data or results.

```bash
cp -r workspaces/_template workspaces/my_workspace
# put your layers in workspaces/my_workspace/data/raw/
landrelease check   --config workspaces/my_workspace/configs/run.yaml
landrelease run-all --config workspaces/my_workspace/configs/run.yaml
```

`check` validates every configured layer before anything runs - present, readable, has a
CRS, carries the attribute columns it promised, geometries usable, hazards actually inside
the boundary - and reports the scale the run implies (samples, spatial blocks, grid cells).
It exits non-zero when something would stop or invalidate a run, so it can gate a script.
Run it first, every time you change the data. `--json report.json` writes the same findings in
machine-readable form; [`docs/check-report.md`](docs/check-report.md) defines every field.

```
workspaces/my_workspace/
  configs/run.yaml      the config - it must sit in a `configs/` directory
  data/raw/             YOUR INPUT LAYERS
  data/outputs/         YOUR RESULTS: predictions.gpkg, metrics.json,
                        areal_metrics.json, models/
```

**Input layers are named by stem, so the extension is yours to choose.** Vector inputs are
GeoPackage (`.gpkg`) or GeoJSON (`.geojson`), rasters are GeoTIFF (`.tif`, `.tiff`); other
vector formats (Shapefile, KML, GML, FlatGeobuf, ...) must be converted to GeoPackage first.
The template declares `data/raw/hazards`, and the run reads whichever file carries that name -
`hazards.gpkg` or `hazards.geojson`, treated identically, with no preferred one. Each file's
content is checked against its extension before it is read. Name a file outright to pin it. Two files under one stem
is an error naming both candidates rather than a guess, because the two would train different
models. GeoJSON is WGS84 by specification (RFC 7946) and is reprojected on read like any other
layer; GeoPackage carries a spatial index where GeoJSON does not, which is worth knowing only
for a very large layer such as country-scale building footprints.

Nothing under `workspaces/` is version-controlled except the template, so `git pull` never
touches your data and `git add` can never publish it. See `workspaces/README.md` for the
input-layer requirements.

**Two layers are not yours to supply.** The elevation model and the population surface are
large, open and identical for everyone working in the same place, so a deployment obtains them
rather than receiving them:

```bash
python scripts/fetch_rasters.py --config workspaces/my_workspace/configs/run.yaml \
    --country <ISO3> --variant <constrained|unconstrained> --year 2020 --dry-run
```

The dry run enumerates the tiles, validates them against the published tile list and prints
what it would fetch, without downloading, with the tile count against the cap: a run needing more
than 150 elevation tiles is refused before the first download unless `--max-tiles <n>` raises the cap.
Drop `--dry-run` to fetch for real. `--variant` and
`--year` are required and have no default: which population variant to use is a domain decision
rather than an acquisition one, and the release publishes projections beside observations.

The script writes `rasters.provenance.json` beside the rasters, recording the products, the
exact URLs, the tiles, the digests and what reprojection did to the population total.
[`docs/rasters-provenance.md`](docs/rasters-provenance.md) defines every field.

**Land cover and NDVI** are fetched the same way, for the remote-sensing method configs
`configs/ml_phase_rs_lulc.yaml` and `configs/ml_phase_rs.yaml`:

```bash
python scripts/fetch_rasters.py --config workspaces/my_workspace/configs/run.yaml \
    --rasters lulc,ndvi --lulc-year 2018 --ndvi-year 2020 --dry-run
```

`--rasters` picks what to fetch (default `elevation,population`); each source needs its year,
with no default. The dry run lists the tiles - the NDVI ones from the WorldCover grid index - and
confirms each one in its bucket, without opening a tile. Without it, the tiles are read in place over HTTP, window by window, and aggregated onto
the prediction grid: one raster per land-cover class with its share of the observed area, plus
the observed fraction, and the NDVI 10th, 50th and 90th percentiles as area-weighted means. Nothing
is downloaded whole. The rasters and their record, `rs.provenance.json`, go to `data/raw/rs/`;
`rasters.provenance.json` is not touched. If fewer than 99 % of the boundary's source pixels
carry NDVI in all three percentiles, the run stops and writes no NDVI raster. Both datasets are
CC BY 4.0: anything built on them carries the attribution in
[`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md).

**Event layers** are point files of events you hold yourself, added to a config as a vector layer like any
other. A layer that is a subset of a larger file is written by `scripts/filter_layer.py`: one field, one or more
values, and a provenance sidecar beside the output with the source's digest, the filter and the counts in and
out:

```bash
python scripts/filter_layer.py --source <your event extract> --field <field> \
    --value <value> --value <another value> \
    --out workspaces/my_workspace/data/interim/<layer>.geojson
```

The output holds the geometry and the filter field only (add `--keep <field>` for more), and two
runs on the same source write the same bytes. The sources of the shipped configs' layers, and their
attribution, are in [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md); an event source you add brings its own terms.

A config's location fixes the root: `<workspace>/configs/run.yaml` roots the run at
`<workspace>/`. A config anywhere else is **refused** rather than silently resolving one
level up - which here would be a different deployment's workspace. Set `root:` explicitly if
you need another layout. Every run logs the workspace it resolved to.

## From inputs to a reported run

One real run, in order. `W` is the run's config, `workspaces/<name>/configs/run.yaml`; every
path below is relative to that workspace. Each step leaves a record beside what it writes, so the
chain can be checked afterwards.

```bash
W=workspaces/<name>/configs/run.yaml
python scripts/fetch_rasters.py --config $W --country <ISO3> --variant <constrained|unconstrained> --year <year>
python scripts/fetch_rasters.py --config $W --rasters lulc,ndvi --lulc-year <year> --ndvi-year <year>
python scripts/merge_hazards.py --sources <source table> --layers <folder of the hazard layers> --out workspaces/<name>/data/interim/hazards_merged.gpkg
python scripts/filter_layer.py --source <file> --field <field> --value <value> --out workspaces/<name>/data/interim/<layer>.geojson
landrelease check    --config $W
landrelease sample   --config $W
landrelease features --config $W
landrelease train    --config $W
landrelease predict  --config $W
landrelease audit    --config $W
python scripts/explain_cells.py  --config $W [--budget 0.10] [--sample <n>]
python scripts/describe_run.py   --config $W --revision <commit>
python scripts/input_manifest.py --config $W --run-revision <commit of the run> --script-revision <commit checked out now>
```

1. **Inputs you hold** go into `data/raw/`: the organisations' hazard polygons, the context layers
   and any event layer. Their sources and terms are in [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md);
   this repository holds none of them.
2. **Inputs you fetch** — elevation and population, then land cover and NDVI — come from
   `scripts/fetch_rasters.py` (see above). Records: `data/raw/rasters.provenance.json` and
   `data/raw/rs/rs.provenance.json`.
3. **One hazard layer.** `scripts/merge_hazards.py` merges the organisations' polygon layers into one,
   with a `label_state` per record derived from each layer's own fields. It does not de-duplicate
   overlapping polygons. Record: a `.provenance.json` sidecar beside the GeoPackage. `--dry-run`
   prints the report and writes nothing.
4. **A subset of a layer**, where a method config needs one: `scripts/filter_layer.py` (see above).
   Record: its sidecar.
5. **`check`** validates every configured layer before anything runs.
6. **`sample`, `features`, `train`** draw the labelled points, build the feature matrix and fit the
   models with spatial cross-validation. Record: `metrics.json` (`run_id`, the label policy, the
   resolved inputs and the digests of the hazard layer and the boundary).
7. **`predict`** scores the grid with the final models and, out of fold, with the fold models. It
   writes the risk grid, the area-budget tables and the heat maps. Record: `oof_metrics.json` and
   `areal_metrics.json`, both carrying the `run_id`.
8. **`audit`** recomputes every number in `oof_metrics.json` from the persisted artefacts, with code
   of its own, and exits non-zero on any difference ([`docs/metrics.md`](docs/metrics.md)).
9. **`scripts/explain_cells.py`** explains the mapped score of the cells inside an area budget (10 %
   by default) with **path contributions** of the random forest: per cell its rank, its heat-map class,
   compared with the country average (a random sample of assessed cells) the features or groups that
   raise its score most and the one that lowers it most, and a sentence. It recomputes those cells'
   features, and refuses unless every explained score equals the mapped `risk` to 1e-12. No per-cell feature value is written. `--sample <n>` explains only the n best-ranked cells, to time
   a run. Writes `data/outputs/explanations_<config>.gpkg` and `.json`; method and limits in
   [`docs/metrics.md`](docs/metrics.md), "Per-cell path contributions".
10. **`scripts/describe_run.py`** writes the descriptive statistics and correlation matrices of the
   run's training data, for a report.
11. **`scripts/input_manifest.py`** writes `data/outputs/input_manifest_<config>.json`: every input's
    path relative to the workspace, its size and sha256, the provenance records beside the inputs,
    the config chain, `uv.lock`'s digest and the installed package versions. Run it with the
    environment that ran the pipeline; the manifest records that environment, not an earlier one.
    The run's artefacts record no code revision, so the manifest records two: `--run-revision`, the
    commit steps 6–8 ran on, and `--script-revision`, the commit checked out when the manifest is
    written. Note the run's commit when you run it.

## Replicating a run from CHM's data

Run all commands from the repository root.

This section is for someone who holds CHM's data folder and wants to recompute a run made with it and compare the
results file by file. The example is **the reference run**, made with the configuration `ml_phase_rs_llm`. Three of
its files are needed for the comparison. They are supplied with the reference run's results and are not in this
repository:

- its **input manifest** (`input_manifest_<config>.json`): every input's size and sha256;
- its **merge sidecar** (`hazards_merged.provenance.json`): the sha256 of each hazard layer the merge read;
- its **`oof_metrics.json`**: the out-of-fold results.

### 1. Prerequisites

- **Python 3.14** and **uv**, installed as in *Install* above, with the `boosting` extra: the reference
  configuration trains LightGBM and XGBoost as well.

  ```bash
  uv sync --locked --extra boosting
  ```
- **Disk:** about 3.5 GB of inputs and 3.3 GB of outputs; keep at least 12 GB free.
- **Memory:** `predict` peaked at about 17 GB on the reference machine (64 GB). Plan for 24 GB or more.
- **Network:** the rasters are read from public cloud buckets (step 4).
- **Time** on the reference machine: land cover and NDVI about 2 h to fetch; `sample` and `features` about 1 min;
  `train` about 3 min; `predict` about 40 min; `audit` under 1 min. The elevation and population fetch was not timed.

### 2. The workspace and its config

```bash
W=workspaces/replica/configs/run.yaml
cp -r workspaces/_template workspaces/replica
```

Replace `$W` with the reference run's settings. Only `paths` name files; everything else must stay as below, or the
run is no longer the reference run:

```yaml
extends: ../../../configs/ml_phase_rs_llm.yaml

project:
  crs_metric: auto

paths:
  hazards:    data/interim/hazards_merged.gpkg
  boundary:   data/raw/boundary.geojson
  roads:      data/raw/roads.geojson
  waterways:  data/raw/waterways.geojson
  buildings:  data/raw/buildings.geojson
  elevation:  data/raw/elevation.tif
  population: data/raw/population.tif
  education:  data/raw/education.geojson
  airports:   data/raw/airports.geojson
  health:     data/raw/health.geojson
  conflicts:  data/raw/conflicts.geojson
  financial:  data/raw/financial.geojson

evaluation:
  study_areas: []
  risk_thresholds: [0.1, 0.2, 0.4, 0.6]

predict:
  grid_resolution_m: 250
  # max_grid_cells: 100000000   # the most cells a prediction grid may have; a larger grid is refused

models:
  enabled: [random_forest, logistic_regression, lightgbm, xgboost]
```

The land-cover and NDVI rasters and the town-level layer need no line here: `configs/ml_phase_rs_llm.yaml` names
them (`data/raw/rs/` and `data/raw/llm/aoav_mine.geojson`). `control_areas` is left out, as in the reference run.

### 3. CHM's files, by config key

Copy each of CHM's files to the workspace path in the config, under the name given here. All paths on the right are
relative to `workspaces/replica/`.

| config key | workspace path |
|---|---|
| `boundary` | `data/raw/boundary.geojson` |
| `roads` | `data/raw/roads.geojson` |
| `waterways` | `data/raw/waterways.geojson` |
| `buildings` | `data/raw/buildings.geojson` |
| `education` | `data/raw/education.geojson` |
| `financial` | `data/raw/financial.geojson` |
| `health` | `data/raw/health.geojson` |
| `conflicts` | `data/raw/conflicts.geojson` |
| `airports` | `data/raw/airports.geojson` |
| hazard layers | `data/raw/hazards/` (the input of step 5, not a config key) |

CHM names the file in its delivery that belongs to each key. The airport points and some of the hazard layers may
not be in the data folder as distributed: they come from CHM's full delivery of the context and hazard layers; ask
CHM for them.

### 4. The rasters

Elevation and population, then land cover and NDVI, as the reference run fetched them:

```bash
python scripts/fetch_rasters.py --config $W --country <ISO3> --variant unconstrained --year 2020
python scripts/fetch_rasters.py --config $W --rasters lulc,ndvi --lulc-year 2018 --ndvi-year 2020
```

They write `data/raw/elevation.tif`, `data/raw/population.tif` and `data/raw/rs/`, with their provenance records. The
sources are public and can change; step 7 shows whether they still give the same rasters.

### 5. The hazard layer

`scripts/merge_hazards.py` reads the polygon layers a source table names, by file name from one directory. The source
table is a YAML file you keep outside the repository: per layer its organisation and the fields the script reads
(`scripts/merge_hazards.sources.example.yaml` shows its form; ask CHM for the table that matches its delivery). A
layer missing from the directory stops the merge. Put those files in `data/raw/hazards/`, then:

```bash
python scripts/merge_hazards.py --sources <source table> --layers workspaces/replica/data/raw/hazards \
    --out workspaces/replica/data/interim/hazards_merged.gpkg
```

`--dry-run` prints the report and writes nothing. The sidecar `hazards_merged.provenance.json`, written beside the
GeoPackage, records the sha256 of each layer it read.

### 6. The town-level incident layer (AOAV)

The reference configuration reads `data/raw/llm/aoav_mine.geojson`, the mine-related towns from landrelease-llm's
handover. There are two ways to proceed:

- **Build it:** run the record extraction and the handover of
  [landrelease-llm](https://github.com/Copenhagen-Hazard-Mapping/landrelease-llm) (its README, *Record extraction*,
  and `docs/extraction.md`). This needs AOAV's incident records and a local model.
- **Run without it**, on `configs/ml_phase_rs.yaml` (land cover and NDVI, no town layer): change `extends` to
  `../../../configs/ml_phase_rs.yaml`. That is a different configuration and gives different figures: compare it only
  with a reference run of that configuration, if one is supplied.

### 7. The checksum check

Before the first `landrelease` command, write this workspace's input manifest:

```bash
python scripts/input_manifest.py --config $W --run-revision <commit you ran> --script-revision <commit you ran>
```

It writes `data/outputs/input_manifest_run.json`. Compare it with the reference run's manifest key by key:

- **Every input except `hazards`:** the `sha256` must be equal. For a single file, `shasum -a 256 <file>` gives the
  same digest.
- **`hazards`:** compare the merge sidecars instead. The `sha256` of each source layer in your
  `hazards_merged.provenance.json` must equal the reference run's. The GeoPackage itself is not byte-identical between
  two merges of the same layers, although its content is, so its own digest is expected to differ.

An input that differs is not the input the reference run read, and the run will not reproduce its results.

### 8. The run

```bash
landrelease check    --config $W
landrelease sample   --config $W
landrelease features --config $W
landrelease train    --config $W
landrelease predict  --config $W
landrelease audit    --config $W
```

`check` must end with 0 errors. `audit` must report 0 differences.

### 9. What to compare

Compare your `data/outputs/oof_metrics.json` with the reference run's, field by field, to four decimals:

- **per model, `threshold_free`:** `roc_auc` and `pr_auc`;
- **per model and budget row of `table`:** `positive_area_covered_share`, `polygon_pod`, `lift` and the other numeric
  fields;
- **the selected model**, by the rule in [`docs/metrics.md`](docs/metrics.md), *Which model a run reports*, applied to
  both files.

`run_id` and `created_utc` differ by design. Expect agreement to four decimals, not bit-identity: the random forest's
out-of-fold scores can differ in the last bit of a double between identical runs.

### 10. What is not needed

- **CHM's ontology workbooks and its mapping workbook.** No code in this repository reads them. Only
  landrelease-llm uses them, as the scoring reference of its record extraction.

## Configurations

Configs layer with `extends:`, resolved against the declaring file's directory. Mappings
merge key by key; lists replace wholesale.

| file | owner | purpose |
|---|---|---|
| `configs/default.yaml` | ML developer | the paper-faithful reference: all five models, the 18-feature expanded set. Do not narrow it to suit a project phase. |
| `configs/ml_phase.yaml` | ML developer | the current method: random forest and logistic regression on the paper's 18-feature expanded set, with positives only from records that evidence contamination (`positive_label_states: [positive]`). Differs from the default in exactly two keys; `tests/test_config.py` asserts they do not drift apart. |
| `configs/ml_phase_rs_lulc.yaml`, `configs/ml_phase_rs.yaml` | ML developer | the current method plus the eight land-cover shares of 2018, and plus also the three NDVI percentiles of 2020 — in the expanded set only, files under `paths.rasters`. Differ from `ml_phase.yaml` only by those rasters; `tests/test_rs_config.py` asserts it. |
| `configs/ml_phase_rs_llm.yaml` | ML developer | `configs/ml_phase_rs.yaml` plus one vector layer from landrelease-llm's handover export: the distance to the nearest town with a reported mine-action-relevant incident, and that town's class — in the expanded set only, file under `paths.rasters`. The points are town centroids, never incident locations. Differs from `ml_phase_rs.yaml` only by that layer; `tests/test_llm_config.py` asserts it. |
| `workspaces/<name>/configs/run.yaml` | mine-action analyst | one deployment: `extends` the method config, then declares `paths`, `evaluation.study_areas`, `evaluation.risk_thresholds`, `evaluation.threshold` and `predict.grid_resolution_m`. `predict.max_grid_cells` (default 100 000 000) caps the grid's cell count: `predict` refuses a larger grid before allocating it and `check` reports it as an ERROR; raise it, or coarsen `predict.grid_resolution_m`. |

`evaluation.threshold` is the score at or above which a cell counts as *flagged*, and it
drives PoD, both false-alarm figures and the areal metrics. It must equal one of
`evaluation.risk_thresholds`, so that "flagged" and a named risk band always describe the same
cells; the config refuses to load otherwise. Like the bands themselves it is a **domain
decision** for the deployment's mine-action experts, not a model hyper-parameter — and a model
records the threshold it was measured at, so `predict` refuses to score it at a different one.

**Incident layers in the test by time.** `landrelease time-split` leaves the columns of incident layers out of
its `forest_static` score, since those layers were recorded after the cut year. Three layer names are built in:
`conflicts`, `aoav_mine` and `aoav_any`. A config names any further ones in `time_split.incident_layers`, a list of
its layer names (unset by default, and outside the settings fingerprint). **A layer of recorded incidents that is
neither built in nor named there is treated as static.**

**Where to change hyper-parameters.** `models`, `sampling`, `features`, `graph`,
`evaluation.n_splits` and `evaluation.block_size_m` are *method* settings and belong in
`configs/ml_phase.yaml`, shared by every deployment. Overriding one in a workspace is
allowed but forks the method: that deployment's results are no longer comparable with any
other, so do it only for a recorded reason.

`synth` refuses to overwrite a layer it did not write - in particular one declaring
`dataProvenance: real`. That override is call-site only (`synthetic.generate(cfg,
overwrite_real=True)`); there is no config key and no CLI flag, for the same reason
`allow_synthetic` has neither. To replace a real layer, move or delete it first. Layers
`synth` writes carry `dataProvenance: synthetic`, so the guard recognises them as its own on
a re-run.

## Quickstart (with synthetic data)

No real data is required to try the pipeline. A deterministic synthetic scene covering every
layer of the paper's Table 1 is generated into a throwaway workspace and pushed through every
stage. **Generate into a workspace, never into the repository's own `data/raw/`** — that is
where a real corpus lives, and `synth` will refuse to overwrite one.

```bash
cp -r workspaces/_template workspaces/demo
W=workspaces/demo/configs/run.yaml

landrelease synth      --config $W   # 1. fabricate the raw layers
landrelease check      --config $W   # 2. validate them (exits non-zero if a run would fail)
landrelease run-all    --config $W   # 3. sample -> features -> train -> predict
landrelease experiment --config $W   # 4. the paper's experiments; study areas NOT scored

# 5. score any reserved study areas - opt-in; with study areas configured, each run is
#    appended to the holdout log. The shipped template reserves none, so this is a no-op.
landrelease experiment --config $W --holdout
```

Delete `workspaces/demo` when you are done; nothing under `workspaces/` is version-controlled.

Individual stages are also exposed:

```bash
landrelease check    --config $W
landrelease sample   --config $W
landrelease features --config $W
landrelease train    --config $W [--feature-set base|expanded]
landrelease predict  --config $W [--model random_forest]
landrelease audit    --config $W
```

After `train`, `scripts/describe_run.py --config $W` describes the run's training data for a report:
statistics of each numeric feature by class, Spearman correlation matrices (Pearson as an
appendix), class shares and Cramér's V of the nominal `cat_*` features (written only when the feature
set has nominal features), and counts and areas of the hazard layer. Aggregates only, no p-values: the samples are a spatially clustered design, not a
population. It refuses a hazard layer whose sha256 differs from the one the run recorded.

Outputs, all relative to the workspace:

| Path | Contents |
| --- | --- |
| `data/raw/.synthetic_scene.json` | manifest of the layers `synth` wrote, each with its path relative to the manifest and its sha256, so a later run knows its own output and nothing that replaced it |
| `data/processed/samples.parquet` | labelled sample points, tagged with the strategy and the hazard `label_state` behind each |
| `data/processed/features.parquet` | the feature matrix |
| `data/outputs/models/*.joblib` | trained model + preprocessing + provenance (which `label_state` values counted as positive) |
| `data/outputs/models/*.joblib.sha256` | integrity digest, verified on load — a bundle without one is refused |
| `data/outputs/metrics.json` | spatial cross-validation metrics — every field defined in [`docs/metrics.md`](docs/metrics.md) |
| `report.json` (from `check --json`) | the pre-flight findings as JSON — every field defined in [`docs/check-report.md`](docs/check-report.md) |
| `data/outputs/areal_metrics.json` | false alarms per km², polygon overlap and unflagged share, measured on the risk grid — see [`docs/metrics.md`](docs/metrics.md) |
| `data/outputs/experiments.json` | sampling matrix, feature-set comparison, diagnostics, and the development/holdout split |
| `data/outputs/holdout_evaluations.jsonl` | append-only record of every `--holdout` run, with a fingerprint of the settings used |
| `data/outputs/predictions.gpkg` | risk grid with `risk`, `risk_level` and `risk_label` |
| `data/outputs/oof_predictions.parquet` | the out-of-fold score of every held-out sample, per model |
| `data/outputs/oof_surface.parquet`, `data/outputs/final_surface.parquet` | every cell's score per model: out of fold, and from the models fitted on all samples |
| `data/outputs/hazard_cells.parquet` | which hazard records lie under which cell, and how much ground |
| `data/outputs/oof_metrics.json` | the area-budget table, the coverage curve and the threshold-free figures, out of fold — every field defined in [`docs/metrics.md`](docs/metrics.md); `landrelease audit` recomputes it |
| `data/outputs/heatmap/` | score and area-budget class GeoTIFFs per surface and model, each with a QGIS style — see [`docs/metrics.md`](docs/metrics.md) |
| `data/outputs/explanations_<config>.gpkg`, `.json` | `scripts/explain_cells.py`: per-cell path contributions for the cells inside an area budget, and their ranking by feature and group — see [`docs/metrics.md`](docs/metrics.md) |
| `data/outputs/input_manifest_<config>.json` | `scripts/input_manifest.py`: every input with its digest, the config chain and the package versions |
| `data/outputs/describe/describe_<run_id>*` | `scripts/describe_run.py`: CSV and Markdown tables, a JSON record of inputs and limits, the Spearman heat map |
| `data/raw/rasters.provenance.json` | what `scripts/fetch_rasters.py` fetched and did to it — every field defined in [`docs/rasters-provenance.md`](docs/rasters-provenance.md) |
| `data/raw/rs/rs.provenance.json` | the same for land cover and NDVI (`--rasters lulc,ndvi`) — defined in the same document |
| `data/outputs/field/` | `landrelease field-map`: the Ranking Heatmap — see *The Ranking Heatmap* below |
| `data/interim/cell_features/` | `landrelease cell-features`: the prediction grid's features, built once for every repeat and tuning trial |
| `data/outputs/repeats/<set>/` | `landrelease repeat`: `repeat_set.json` and one folder per repeat with its `oof_metrics.json`; `repeat-summary` adds `bootstrap.json` (`--bootstrap`) and `noise_band.json` (`--noise-band`) — see [`docs/metrics.md`](docs/metrics.md), "Repeats" |
| `data/outputs/repeats/<set>/` of a baseline | `landrelease repeat --baseline <name>`: a repeat set of one baseline, `repeat_set.json` recording which — "Baselines" |
| the table named by `--out` | `landrelease record-years`: each hazard record's year and devices, a side table — "Record years" |
| `data/outputs/time_split/<set>/` | `landrelease time-split`: `time_split.json`, the samples and each record's part — "The test by time" |
| `data/outputs/tuning/<set>/` | `landrelease tune`: `tuning_set.json`, `shared/` and `results/` — "Tuning" |

## The Ranking Heatmap

`landrelease field-map` turns one model's scores into a map for survey team leaders: four priority classes in plain
language, and a legend that says what each class held in testing. The product is called the Ranking Heatmap; the
command keeps its name, `field-map`.

**What it reads:** a finished run's `oof_metrics.json` (every number on the map), `final_surface.parquet` (the scores
it classes), `predictions.gpkg` (where each cell is) and a noise-band file from `repeat-summary --noise-band`; for the
page also the boundary, the base layers of `field.base_layers` and the place-name layers of `field.place_labels`.

**What it writes**, into `paths.field_map` (default `data/outputs/field/`), or into a new folder named by `--out-dir`:

- `priority_<model>.tif`, the classes 1 to 4 and 0 for no map data, and `priority_<model>.gpkg`, the class polygons,
  the cells without a score and a lookup table, each with its QGIS styles;
- `priority_<model>_classes.geojson`, the class polygons in EPSG:4326, and `priority_<model>_lookup.csv`;
- `map_<model>.pdf`, the whole area on one A3 sheet, and `legend_<model>.pdf`, the legend on an A4 page;
- `priority_<model>_notes.txt`, the small print kept off the sheet: label policy, hazard filter, the records' cut-off
  date and the sources.

**Options:**

- required: `--model`, `--records-up-to YYYY-MM-DD` (the last date the hazard records cover, which no run records),
  and either `--noise <noise band file>` or `--no-noise-band`;
- `--summary-only` prints the class numbers and writes nothing;
- `--area-name`, `--hazard-source` and `--boundary-source` add one line each to the sheet or the notes file;
- off by default, and never changing a class or a number: `--later-test <time-split set>` adds a legend line from
  the test by time, `--hazard-on-record` marks the cells over recorded hazards with a colour of their own, and
  `--distant-km <km>` marks the cells farther than that from every recorded hazard as not tested.

**Priority classes and risk bands are cut differently:**

| | `field-map` priority classes | `predict` risk bands |
|---|---|---|
| cut by | shares of the assessed area: by default the top 2 %, 2–5 % and 5–10 %, then the rest (`field.rule: area_share`); or by the shares of known hazard ground held in testing (`field.rule: hazard_share`) | the score thresholds `evaluation.risk_thresholds`: four thresholds, five bands |
| cells per class | set by the area shares, whatever the scores | set by how the scores are spread |
| written to | `priority_<model>.*` | `risk_level` and `risk_label` in `predictions.gpkg` |

Neither a class nor a band is a probability or a survey outcome, and a low class is not cleared ground. Every rule
and number is defined in [`docs/metrics.md`](docs/metrics.md), "Ranking Heatmap".

## Checking a result

These commands test a finished run and change nothing of it; each writes its own folder and prints counts and figures
only. What each figure means, and what it does not show, is in [`docs/metrics.md`](docs/metrics.md).

- **Repeats.** After `landrelease cell-features`, `landrelease repeat --seeds 42,1,2` refits the run's samples under
  other fold and model seeds and scores them out of fold. `landrelease repeat-summary --set <set>` gives each
  figure's mean, sd, minimum and maximum: seed noise on fixed samples, not uncertainty about new ground.
- **Baselines.** `landrelease repeat --baseline <name>` scores simple rules on the same samples and splits:
  `population_rank`, the random forest on feature subsets, and `nearest_positive`, the distance to the nearest
  positive record of the training folds. `repeat-summary --baseline <set>` prints each one minus the forest. A high
  `nearest_positive` figure reflects where clearance went as much as where contamination is.
- **Record years and the test by time.** `landrelease record-years` gives each hazard record the year its clearance
  started, from dated sites. `landrelease time-split --cut-year <year>` trains on the records dated up to that year,
  and measures how much of the later records' ground the ranking puts first, against `nearest_positive`, population
  and chance. `landrelease time-split-pair` pairs two such sets seed by seed.
- **Nested tuning.** `landrelease tune` searches a few parameters of the random forest and LightGBM with whole regions
  held out (the `tuning` extra, Optuna); `landrelease tune-summary --set <set>` prints the decision figures. It
  changes no default.

## Feature sets

The config declares each source layer once; `features.feature_set` then picks between the
paper's two sets.

| Set | Size | Columns |
| --- | --- | --- |
| `base` | 7 | distance to buildings / roads / waterways / border, elevation, population density, hill slope |
| `expanded` | 18 | the above plus distance to financial, education, airport, health and controlled-area features, their nearest-hub types, and the distance to and death toll of the nearest recorded conflict |

The size is what a set declares, not what carries information. A column whose source layer a
deployment does not have stays in the set: a distance with no observed value, a nearest-hub type
that is the placeholder `unknown` on every row. Without a controlled-area layer — `control_areas`
is optional — **16 of the 18 `expanded` columns carry information**.

## Models

| Config name | Model |
| --- | --- |
| `random_forest` | Random Forest |
| `logistic_regression` | Logistic Regression |
| `xgboost`, `lightgbm`, `catboost` | gradient boosting (optional extra) |
| `fnn` | feedforward network, AdamW, early stopping on validation accuracy |
| `gnn` | 2-layer graph convolution over the 5-NN location graph, unweighted |
| `gnn_weighted` | the same graph, edges weighted by distance |

The `fnn` and `gnn` models are implemented directly on NumPy (`src/landrelease/nn.py`), so the
package needs no deep-learning framework. Their backward passes are verified against finite
differences in `tests/test_nn.py`.

## Coordinate reference systems

Every geometric quantity — buffers, distances, block sizes, grid step — is in metres, so the
working CRS must be projected and metre-denominated. `project.crs_metric: auto` resolves the
UTM zone covering the data; an explicit national grid overrides it.

**An input without a CRS is refused, never assumed.** If a file declares none, state its CRS in the
workspace config under `paths.crs`, by path key or `paths.rasters` name:

```yaml
paths:
  crs:
    roads: EPSG:32638
```

The entry applies only to a file that declares no CRS of its own. One that declares a different CRS
is refused, and so is a raster whose CRS differs from the working CRS. `check` reports each of these as
an error naming the file. `paths.crs` is not part of the run's settings fingerprint.

**Do not use `EPSG:3857` (Web Mercator) for real data.** Its scale factor is `1 / cos(latitude)`,
so a "500 m" buffer is 412 real metres at Kabul (34.5°N) and 490 at Phnom Penh (11.6°N) — and the
error varies across a single country. The pipeline warns when it sees one.

## Python API

```python
from landrelease.config import load_config
from landrelease.pipeline import Pipeline

# A workspace config, not configs/default.yaml: the latter roots the run at the repository,
# where generate_synthetic() would be refused if a real hazard layer is present.
cfg = load_config("workspaces/demo/configs/run.yaml")
pipe = Pipeline(cfg)

pipe.generate_synthetic()          # demo/testing only; refuses to overwrite data it did not write
result = pipe.run_all()
print(result.metrics)

# Sampling matrix, feature sets, diagnostics. Study areas are excluded from the development
# data and are not scored unless you ask; each ask is logged.
report = pipe.run_experiments()
report = pipe.run_experiments(holdout=True)
```

Validate a configuration without running a stage:

```python
from landrelease.check import check_config

report = check_config(cfg)
print(report.render())
assert report.ok
```

## Layout

```
landrelease/
├── configs/
│   ├── default.yaml            # paper-faithful reference method (all five models, 18 features)
│   ├── ml_phase.yaml           # current method: classical models, strict label policy
│   ├── ml_phase_rs_lulc.yaml   # + land cover 2018
│   ├── ml_phase_rs.yaml        # + land cover and NDVI 2020
│   ├── ml_phase_rs_llm.yaml    # + the LLM town layer (mine-related towns)
│   └── ml_phase_rs_aoav_any.yaml  # control arm: + all AOAV towns instead
├── workspaces/                 # one directory per deployment; only _template is tracked
│   └── _template/              # copy this to start; configs/run.yaml + data/{raw,…}
├── data/{raw,interim,processed,outputs}   # this checkout's own scratch scene (git-ignored)
├── src/landrelease/
│   ├── config.py               # typed configuration loader, `extends:` layering, root resolution
│   ├── check.py                # pre-flight validation of a deployment's input layers
│   ├── block_size.py           # hazard spacing and the evaluation block size it implies
│   ├── crs.py                  # metric CRS resolution and validation
│   ├── io.py                   # vector + raster read/write, geometry repair
│   ├── paths.py                # how a path is recorded: relative to a base, never absolute
│   ├── safe_text.py            # text made safe for CSV, Markdown tables and terminals
│   ├── provenance.py           # real/synthetic guards, both directions
│   ├── synthetic.py            # deterministic scene generator + overwrite guard
│   ├── hazards.py              # FSD/DMA completion reports -> the hazard layer
│   ├── corpus_stats.py         # corpus characterisation helpers
│   ├── describe.py             # descriptive statistics of a run's training data
│   ├── sampling.py             # positive / random / hard / hybrid sampling, label semantics
│   ├── features.py             # distance, nearest-hub, raster and slope features
│   ├── graph.py                # 5-NN location graph + normalised adjacency
│   ├── nn.py                   # NumPy feedforward and graph convolutional networks
│   ├── models.py               # model registry + preprocessing
│   ├── model_store.py          # model bundles on disk: written with a digest, loaded only if it matches
│   ├── digest.py               # the one sha256 of a file, used by the package and its scripts
│   ├── evaluation.py           # sample-level metrics, spatial CV, experiment matrix, diagnostics
│   ├── areal.py                # metrics that need the grid: FAR per km², polygon overlap
│   ├── grid_aggregate.py       # fine rasters aggregated onto the prediction lattice
│   ├── records.py              # the hazard record each sample belongs to: the cross-validation groups
│   ├── folds.py                # which group goes to which fold: unseeded GroupKFold, or seeded and balanced
│   ├── oof.py                  # out-of-fold evaluation: scores on ground training never saw
│   ├── oof_io.py               # reading and writing the out-of-fold artefacts
│   ├── oof_metrics.py          # coverage curve, area-budget table, threshold-free figures
│   ├── cell_features.py        # the prediction grid's features, built once and read by every repeat
│   ├── repeats.py              # repeats: the base run refitted under other seeds, scored out of fold
│   ├── repeat_runner.py        # `landrelease repeat`: one subprocess per task, peak memory, the set record
│   ├── repeat_summary.py       # `landrelease repeat-summary`: bands, paired differences, the noise band
│   ├── site_bootstrap.py       # the bootstrap over sites of one repeat: no refit, 2.5-97.5 % intervals
│   ├── baselines.py            # baselines: population alone, the forest on feature subsets, nearest_positive
│   ├── nearest_positive.py     # the baseline's stand-in model: distance to the training folds' positive records
│   ├── record_years.py         # `landrelease record-years`: each record's year from dated sites, a side table
│   ├── time_split.py           # `landrelease time-split`: parts by year, the sampler at the cut, the guard
│   ├── time_metrics.py         # the test by time's measures: ranked ground, capture, pairs, bootstrap, breakdowns
│   ├── time_zones.py           # the test by time's zones: each distance band ranked alone, forest minus chance
│   ├── time_pair.py            # `landrelease time-split-pair`: two time-split sets paired seed by seed
│   ├── time_cli.py             # the parsers and runners of record-years, time-split and time-split-pair
│   ├── outer_regions.py        # the nested search's outer split: whole regions of a grid held out, groups never cut
│   ├── cell_sample.py          # the cells a search scores: every hazard cell and a weighted, seeded background
│   ├── tuning_spaces.py        # the search spaces per model; trial 0 is the current defaults
│   ├── tuning_prepare.py       # a tuning set's shared inputs: the outer split, cell ground, the cell samples
│   ├── tuning.py               # one study: inner folds, the capture objective, Optuna, the held-out fold's score
│   ├── tuning_runner.py        # `landrelease tune`: one subprocess per study, the set record
│   ├── tuning_summary.py       # the pilot's reading: spreads, best - trial 0, sample against full area, memory
│   ├── tuning_decision.py      # a set's decision figures: paired difference per outer fold, the rule, the median
│   ├── heldout_refit.py        # diagnostics: an outer cell sample scored by block CV and by the held-out defaults
│   ├── hazard_family.py        # diagnostics: a record's hazard family from its raw type and an owner's map
│   ├── audit.py                # recomputes oof_metrics.json from the artefacts alone
│   ├── score_check.py          # two runs' per-row scores compared, one model at a time, rows matched by key
│   ├── input_paths.py          # two differing recorded input paths: another notation, or another directory
│   ├── heatmap.py              # heat-map rasters of the final and out-of-fold surfaces, for QGIS
│   ├── explain.py              # per-cell path contributions of the random forest, and their sentences
│   ├── layer_labels.py         # plain-language labels for layers a config adds (`feature_labels`)
│   ├── styles/                 # QGIS styles for the heat maps (score.qml, class.qml)
│   ├── field_text.py           # the Ranking Heatmap's label table and its plain-language check
│   ├── field_config.py         # the `field:` config block: the class rule and its limits
│   ├── field_map.py            # the Ranking Heatmap's classes and numbers, read from oof_metrics.json, in words
│   ├── field_render.py         # the Ranking Heatmap's QGIS styles, legend page and sidecar small print
│   ├── field_wrap.py           # how the Ranking Heatmap's legend wraps its fixed lines and class sentences into rows
│   ├── field_face.py           # the Ranking Heatmap's page: scale bar, north arrow, base layers, place names
│   ├── field_grid.py           # the Ranking Heatmap's latitude and longitude ticks along the frame
│   ├── field_output.py         # `landrelease field-map`: reads a finished run, writes the Ranking Heatmap (the command keeps its name, field-map)
│   ├── field_overlays.py       # the Ranking Heatmap's options, off by default: a later-test line, two overlays
│   ├── field_vectors.py        # the Ranking Heatmap's vector layers valid as written; the class polygons as GeoJSON
│   ├── field/                  # labels.csv (the Ranking Heatmap's words and colours) and banned_terms.csv
│   ├── artefacts.py            # the header every metrics artefact carries, and the strict JSON writer
│   ├── predict.py              # the predict stage: the prediction grid, scoring, the map and the final surface
│   ├── experiments.py          # the experiment suite: CV per feature set, strategy matrix, study areas, diagnostics
│   ├── pipeline.py             # end-to-end orchestration
│   └── cli.py                  # command-line entrypoint
├── parser/                     # FSD/DMA completion-report parser (.docx/.xlsx/.pdf)
├── scripts/                    # one-off audits and repository tooling
├── docs/                       # field-by-field references: metrics.md, check-report.md,
│                               #   rasters-provenance.md; assumptions (incl. deviations
│                               #   from the paper) + ethics
├── notebooks/                  # corpus overview
└── tests/                      # pytest suite (runs on generated data only)
```

See [`docs/assumptions.md`](docs/assumptions.md) — which lists where this implementation
deliberately departs from the paper — and [`docs/ethics_and_risks.md`](docs/ethics_and_risks.md)
before any operational use.

## Personal data

The completion reports the parser reads, and the source layers you filter, can contain personal data, for example a
name in a report's free text. This is what the code does with them:

- The parser (`parser/parse_completion_reports.py`) copies every paragraph of a `.docx` completion form into the
  record's `notes` property, and the item types of its findings table into `findings`. Both go into its output and
  quarantine GeoJSON files (`--out`, `--quarantine`); its validation CSV (`--report`) names the source files. The
  parser masks nothing.
- The hazard import keeps neither `notes` nor `findings`: of the parser's output, a run keeps the hazard ID, the
  date, the district, the area, the item count, the status, the geometry source and the source file stems, and the
  label state and classes derived from the item count and the findings.
- `scripts/filter_layer.py` writes the geometry, the filter field and the fields named with `--keep`. A free-text
  field is copied only if you name it.
- Everything runs on your machine. No command uploads input data; `scripts/fetch_rasters.py` only downloads public
  rasters.

How long these files are kept, and deleting them, is up to you: the parser's three output files (by default under
`parsed/` in the directory it is run from), the source layers, and the files you derive from them.

## Security model

LandRelease runs on your own machine, and treats configs, model artefacts and input data as trusted
input, like code. A config's paths are used as given. A `.joblib` model bundle is a pickle and runs code
when it is loaded, so load only bundles you created yourself or received from someone you trust. Inputs
must be local GeoPackage, GeoJSON or GeoTIFF files; the readers refuse some malformed files but are no
defence against a crafted one. The completion-report parser (`parser/`) is for files from a trusted
source only. This trust model covers local use.

Which run outputs may leave the organisation that holds the data, and which stay internal, is set out in
[*Sharing run outputs*](SECURITY.md#sharing-run-outputs) in `SECURITY.md`.

Report a vulnerability privately, to the maintainers, through the repository's **Security** tab (see
[`SECURITY.md`](SECURITY.md)).

## Authors and license

Created by **Copenhagen Hazard Mapping** and **GeoLambda GmbH**.

Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH.

Licensed under the Apache License, Version 2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

To cite this software, see [`CITATION.cff`](CITATION.cff).

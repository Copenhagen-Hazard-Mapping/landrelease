# Workspaces

One directory per deployment - an organisation, an area of operations, or a single study.
Everything a run reads and writes lives inside its own workspace, so two organisations
sharing this checkout never touch each other's data or outputs.

```
workspaces/
  _template/              copy this to start a new deployment
  fsd_PLACE_north/
    configs/run.yaml      <- the config. It must sit in a `configs/` directory.
    data/raw/             <- YOUR INPUT LAYERS GO HERE
    data/processed/       generated: samples.parquet, features.parquet
    data/outputs/         YOUR RESULTS: predictions.gpkg, metrics.json,
                          areal_metrics.json, models/
```

## Starting a deployment

```bash
cp -r workspaces/_template workspaces/fsd_PLACE_north
# put your layers in workspaces/fsd_PLACE_north/data/raw/
landrelease run-all --config workspaces/fsd_PLACE_north/configs/run.yaml
```

The config's location determines where every relative path resolves: a config at
`<workspace>/configs/run.yaml` roots the whole run at `<workspace>/`. A config anywhere else
is refused rather than silently resolving into the directory above - which, here, would be
another deployment's workspace. State `root:` explicitly if you need a different layout.

## Input layers

Put these in `data/raw/`. Any format GDAL reads - GeoPackage, GeoJSON, Shapefile, FlatGeobuf
and the rest - in any declared CRS; layers are reprojected automatically. **No format is
preferred and none is a special case**: `hazards.gpkg` and `hazards.geojson` are read the same
way, checked the same way, and documented the same way.

The names below are **stems**. The config declares `data/raw/hazards`, and the run uses
whichever file carries that name - so dropping GeoJSON into a fresh workspace needs no edit to
`run.yaml`. Name a file outright (`hazards.gpkg`) if you want one pinned exactly. Two files
under one stem is an error naming both, never a guess: `hazards.gpkg` beside `hazards.geojson`
has to be resolved by you, because the two would train different models.

| layer | required | what is read from it |
|---|---|---|
| `hazards` | **yes** | geometry only. Set `dataProvenance` to `real` or `synthetic`. |
| `boundary` | **yes** | one polygon: the study area and the extent of the risk grid |
| `roads`, `waterways`, `buildings` | **yes** | geometry only |
| `elevation`, `population` | **yes** | rasters, band 1; `slope` is derived from elevation |
| `education`, `airports`, `health`, `control_areas` | no | must carry the column named by `type_field` |
| `conflicts` | no | must carry `best` (death toll) |
| `financial` | no | geometry only |

An absent optional layer is skipped; its feature column is dropped with a warning.

Two notes on GeoJSON, neither of them a reason to avoid it:

- **It is WGS84 by specification** (RFC 7946), so a GeoJSON layer arrives in EPSG:4326. Nothing
  to do about it - every layer is reprojected to the working metric CRS on read.
- **It carries no spatial index, where GeoPackage does.** Irrelevant for most layers; noticeable
  on a very large one, such as country-scale building footprints. A file-size consideration,
  not a support one.

The metric CRS is taken from the hazard layer when `project.crs_metric` is `auto`, so that
layer sets the frame for everything else.

## Sensitive corpora

Nothing in `workspaces/` is tracked, but the safest arrangement keeps the data out of the
checkout altogether: point `paths:` at absolute paths on a controlled mount. Absolute paths
are used verbatim.

## What not to put here

Do not edit method settings - `sampling`, `features`, `graph`, `evaluation.n_splits`,
`evaluation.block_size_m` - in a workspace config. Those belong to `configs/ml_phase.yaml`
and are what make two deployments comparable. Overriding one silently forks the method.

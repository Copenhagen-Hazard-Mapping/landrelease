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
    data/outputs/         YOUR RESULTS: predictions.gpkg, metrics.json, models/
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

Put these in `data/raw/`. Any format GDAL reads (GeoPackage, GeoJSON, Shapefile,
FlatGeobuf...), in any declared CRS - layers are reprojected automatically.

| file | required | what is read from it |
|---|---|---|
| `hazards.gpkg` | **yes** | geometry only. Set `dataProvenance` to `real` or `synthetic`. |
| `boundary.gpkg` | **yes** | one polygon: the study area and the extent of the risk grid |
| `roads.gpkg`, `waterways.gpkg`, `buildings.gpkg` | **yes** | geometry only |
| `elevation.tif`, `population.tif` | **yes** | band 1; `slope` is derived from elevation |
| `education`, `airports`, `health`, `control_areas` | no | must carry the column named by `type_field` |
| `conflicts.gpkg` | no | must carry `best` (death toll) |
| `financial.gpkg` | no | geometry only |

An absent optional layer is skipped; its feature column is dropped with a warning.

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

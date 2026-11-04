# Reading the raster provenance sidecar

`scripts/fetch_rasters.py` writes `rasters.provenance.json` beside the rasters it fetched. The
rasters are ordinary GeoTIFFs that any GIS will open; this file is the record of **where they
came from and what was done to them**, and it is the artefact an acquisition claim is checked
against.

Two rasters are not supplied with a deployment and must be obtained: the **elevation** model,
from which slope is derived, and the **population** surface. Both come from open sources with no
credentials. This file says which release, which tiles, on which day, and with which digest, so
that a run can be reproduced or a discrepancy traced without asking the person who ran it.

It is written **whether the run succeeded or failed**. A run that aborts still leaves its
measurements here.

## The envelope

| field | meaning |
|---|---|
| `schema` | The shape of this file — currently `landrelease/rasters-provenance/1`. See *Versioning*, below. |
| `status` | `"ok"` or `"failed"`. **Read this first.** A file can be complete, well-formed and describe a run that did not finish. |
| `failure` | `null` on success; on failure, the message, naming what went wrong. |
| `created_utc` | When this file was written, UTC, ISO 8601. |
| `landrelease_version` | The package version the script ran under. |
| `boundary` | The area the rasters were fetched for and cut to. A written raster may be smaller than it where the source does not reach. Below. |
| `rasters` | One entry per raster written, keyed by its configured name. Below. |
| `coverage` | How much of the buffered boundary each checked source leaves uncovered, keyed by raster name. Written on every run, a failed one included. Below. |

On a failed run, `rasters` holds an entry for **every raster that was actually written** and
**no entry at all** for one the run never reached. There is never an entry with empty fields: a
name present here means a file exists.

## `boundary`

| field | meaning |
|---|---|
| `path` | The boundary layer as resolved from the workspace config, relative to the workspace root; a `--boundary` file outside the workspace is recorded as `<outside>/<name>`. |
| `sha256` | Digest of that file. A different boundary is a different acquisition. |
| `margin_m` | Metres the boundary was buffered by before anything was fetched, so that a cell on the edge still has raster underneath it after reprojection. Defaults to one grid cell. |
| `bbox_wgs84` | `[minx, miny, maxx, maxy]` of the buffered boundary in EPSG:4326, which is what the tiles were enumerated from. **Not a promise about the written rasters' extent:** a written raster may be smaller than this box where its source does not reach, and the cells beyond the source are then absent from the file. `coverage` records how much. |
| `target_crs` | The metric CRS every written raster is in, from `project.crs_metric`. |

## `rasters.<name>`

| field | meaning |
|---|---|
| `written` | Path of the file this entry describes, relative to the workspace root. |
| `sha256` | Digest of the file **as written** — after mosaic, reproject and clip — not of the download. That is the file the pipeline reads. |
| `size_bytes` | Size of the written file. |
| `source` | The organisation or programme, e.g. `Copernicus DEM`, `WorldPop`. |
| `product` | The specific product and configuration, e.g. `GLO-30`, or `Global_2015_2030 R2024B, 100 m, constrained`. |
| `unit` | The unit of the written values. **Mandatory.** A value without a unit is not a measurement. |
| `nodata` | The nodata value written into the file. **Mandatory** — the pipeline maps it to NaN on read, so a reader has to know which value that was. |
| `version` | The release or edition string, and for a tiled product the day its tile list was fetched. |
| `urls` | Every URL actually fetched, in fetch order. |
| `sources` | One object per downloaded file, in the order of `urls`: its `url`, and the `sha256` and `size_bytes` of the file **as downloaded**, before any processing. A source replaced at the same URL shows as a different digest between two runs. |
| `tiles` | The validated tile names for a tiled product; **`null`** for a product that is not tiled. Never `[]`, which would read as "tiled, and none were needed". |
| `fallback` | `null` when the product named above was the one preferred. Otherwise an object saying which product was tried first and which tiles it was missing. Below. |
| `downloaded_utc` | When the fetch ran, UTC. |
| `conservation` | Population only. Below. |
| `notes` | Caveats a reader must see before using the raster. Below. |

### `unit` and `nodata`

The two rasters use **different nodata values, deliberately**. The rule is that the sentinel
lies outside its own raster's valid range, not that one number serves both:

| raster | unit | nodata | why |
|---|---|---|---|
| elevation | `m` | `-9999.0` | Elevation is legitimately negative in places, so a small negative sentinel would erase real ground. |
| population | `persons/km2` | `-1.0` | A density cannot be negative. It must not be `0` either: a density of `0` means "nobody lives here", which is a measurement, and mapping it to NaN would delete it. Cells inside the boundary that the source does not reach carry no measurement either: where they lie beyond the written grid they are absent from the file, which a reader treats like nodata, and `coverage` records their extent; where they lie inside the written grid - off the central meridian the grid's corners reach past the source - they are written as `-1.0`, because the reprojection would otherwise leave them at `0`, a measurement nobody made. A cell the source touches at all keeps its value. |

Both are written as float32.

### `fallback`

The elevation model has a preferred product and a coarser one behind it. When the preferred
product is missing even one tile of the extent, **the whole mosaic** is taken from the fallback
rather than splicing two resolutions into one raster. `product` then names the coarser product,
and this object says why:

| field | meaning |
|---|---|
| `preferred` | The product that was tried first and could not cover the extent. |
| `missing` | The tile names it was missing. These are the actionable part: they say where the preferred product has a hole. |

`null` means no fallback happened. **`product` alone cannot tell you this.** A reader who sees
the coarser product and no `fallback` object would have no way to know whether it was chosen
deliberately or fallen back to, nor which tile forced the change, without the run's log.

### `notes`

An array of strings, each a caveat that changes how the raster should be read. Two are always
present:

- **Elevation is a DSM, not a DTM.** The Copernicus DEM records surface heights, including tree
  canopy and buildings. Slope derived from it therefore partly measures what is standing on the
  ground rather than the ground. This note is present whichever Copernicus product supplied the
  tiles.
- **Population was converted.** The source values are counts per source cell; the written file
  is a density. The note records both the conversion and where the unit comes from.

## The population variant is a domain decision

WorldPop publishes the 100 m surface in two variants, and **which one a deployment uses changes
what the model sees**. The script takes the variant as a required argument with no default, so
this file can never record a choice nobody made.

| variant | what it does with a cell that has no mapped buildings |
|---|---|
| `constrained` | Sets it to **zero**. Population is allocated only to settlement that appears in the building footprints the release was built from. |
| `unconstrained` | Allocates population across it anyway, spread by the covariates the model uses. |

**The paper this pipeline follows used neither.** Its population feature came from GPWv4, which
allocates population across **all** land cells within an administrative unit, in proportion to
area rather than to any settlement layer. So GPWv4 is closer in behaviour to the unconstrained
variant than to the constrained one, and a constrained surface is a departure from the paper's
input, not a higher-resolution version of it.

Both directions are defensible and neither is an acquisition default:

- A **constrained** surface agrees with a buildings-derived feature about where people are. Two
  features that disagree about the same fact is a real problem when both are in the model.
- An **unconstrained** surface does not zero out places where people live but no building was
  mapped. In a country with incomplete building coverage that zero is an artefact of the map,
  not of the ground, and hazard assessment is not indifferent to it.

The variant in force is recorded in `product` and named in full, never implied by omission.

### The release is checked, and is not the newest

The script validates `--release` against the series index **before any tile is requested**, so a
retired release or a typo is an error at the start of the run rather than a 404 on the
population file after the elevation tiles have already been fetched.

Verified live on 2026-09-11, the series publishes **R2024A, R2024B and R2025A**. This project
targets **R2024B**, which is *not* the newest. That is deliberate and not an oversight: R2024B
is the release the acquisition was specified and measured against, and moving to R2025A changes
the population input to every model trained afterwards. The run logs a warning naming the newer
release each time, so the choice stays visible rather than becoming invisible through habit.
Whether to move is the deployment's decision.

Note also that the release publishes **projections beside observations** under identical
filenames. Years past the last observed one are forecasts, and a forecast inside a baseline is
a forecast dressed as a measurement. The year is a required argument for the same reason the
variant is.

## `coverage` — population only

`coverage.<name>` describes how much of the **buffered boundary polygon** the named raster's
source leaves uncovered. It is keyed like `rasters`, by the raster's configured name, but it is
written for every source that was checked - **including one that aborted the run**, which has no
entry under `rasters`. Only population is checked: a single country file can stop short of the
boundary, while elevation's tiles are enumerated from `bbox_wgs84` itself. A run that fails before
population is checked has `coverage: {}`.

| field | meaning |
|---|---|
| `uncovered_km2` | Area of the buffered boundary outside the source's footprint, in km², measured in EPSG:6933 (equal-area). |
| `uncovered_fraction` | That area as a fraction of the buffered boundary's area, same CRS. |
| `max_edge_distance_m` | The farthest the uncovered area reaches from the footprint, in metres in `boundary.target_crs`, taken over the uncovered area's vertices. `0` when nothing is uncovered. |

The **footprint** is the source file's bounding box, densified every 0.001° before projection so
its projected edges keep their curvature.

**All three fields are measured against that bounding box, not against the source's valid-data
mask, so source nodata inside the box is not counted as uncovered.** Such cells become a count of
zero before the sum, as `conservation` describes, and are written as a density of `0`. The
difference is not small: on the one deployment measured these fields report only a few km²
uncovered, while an area orders of magnitude larger inside the buffered boundary is source nodata
written as `0` — water, and strips along
the borders where the source's own country mask stops short of the boundary. Read these fields as
what the source's *extent* misses, and nothing more.

### Three outcomes

1. **Within the margin - recorded, no warning.** `max_edge_distance_m` is at most
   `boundary.margin_m`. The buffer extends the boundary by exactly the margin, and a country file
   stops at its own border, so a strip up to the margin wide is uncovered by construction on
   every run. A warning that fires on every run is no warning.
2. **Beyond the margin - recorded, and the run warns.** The source and the boundary disagree about
   where the border is by more than the buffer explains. The run continues: the cells concerned
   carry no population data, and which source is right about the border is a question for whoever
   owns the boundary.
3. **Below the wrong-country threshold - recorded, and the run fails.** `uncovered_fraction`
   exceeds `0.1`, i.e. the source covers less than 90 % of the buffered boundary. The right
   country's file misses only border slivers - thousands of times less than a tenth of the area -
   so a file that misses a tenth is about a different area: the wrong country, the wrong product,
   or a release that moved. The threshold is set well above the slivers rather than at one half
   because the footprint is a bounding box, and a neighbouring country's box can overlap much of
   the boundary without covering it.

The tolerance comes from the configuration (`boundary.margin_m`), never from the gap a particular
run happened to find, and it is not widened to make a run pass.

## `conservation` — population only

Population arrives as **counts per cell** on a geographic grid whose cells are neither square
nor constant in area with latitude. Reprojecting counts with a point-like resampler does not
conserve the total: source cells get sampled twice or not at all. The script therefore reprojects
with an area-weighted sum, and records what that sum did to the total.

| field | meaning |
|---|---|
| `checked` | Which pair the enforced check was applied to. Currently `"window"`. |
| `bound` | The threshold that check used, as a fraction. Currently `0.001`. |
| `window` | The enforced pair. Below. |
| `boundary` | The descriptive pair. Below. |

Each pair holds:

| field | meaning |
|---|---|
| `source_total` | Total count over the region, in the source raster. |
| `reprojected_total` | Total count over the same region, after reprojection. |
| `relative_error` | `(reprojected_total - source_total) / source_total`. **Signed** — the sign says whether the reprojection gained or lost people, which a magnitude would hide. |
| `region` | Which cells entered the two totals, in words. |

All four totals are **counts**, taken before the division by cell area. The written raster is a
density; these figures describe the step before that conversion, because that is the step they
are testing.

### The two pairs mean different things

**`window` is the enforced pair.** Its region is the margin-clipped source window in full,
against the target grid that covers it in full. The script verifies that coverage **before**
comparing anything. Nothing is masked and nothing is clipped, so every source cell has somewhere
to land, and the only thing the comparison can detect is the reprojection itself. **A run fails
when `abs(relative_error)` exceeds `bound`.**

**`boundary` is descriptive and never fails a run.** Its region is the cells whose centre falls
inside the boundary polygon, masked in each raster's own CRS: EPSG:4326 for the source, the
target CRS for the reprojected counts. It answers "how many people are inside the area of
interest". A boundary cuts through cells, and the two grids cut them differently, so a
difference here is **geometry, not loss**. Failing a run on it would fail runs for being correct.

### Where the bound comes from

`bound` is **empirical, not a guarantee**. It was set from a measurement on 2026-09-11: a
1 500 × 1 500 window of the delivered population file, reprojected to a metric CRS at four target
resolutions — 30 m, 84.6 m, 250 m and 500 m — where the area-weighted sum conserved the total at
every one. GDAL documents that resampling as weighting by an **approximate** area fraction, not
an exact one, so `0.001` is headroom over a measured result rather than a documented property.

The acquisition specification states a looser tolerance than this. That is deliberate: the looser
figure is what the phase promises, `bound` is what this configuration actually achieves, and a
check set at the promise would pass a reprojection that had quietly stopped conserving.

When the check fails, the message names three causes **in the order they are worth checking**:

1. The target grid does not cover the source window.
2. Nodata was not zeroed before the sum. The source nodata is a large negative number, and
   summing it unconverted produces a total wrong by many orders of magnitude, not by a few
   percent.
3. The resampling method is not the area-weighted sum.

## Land cover and NDVI — `rs.provenance.json`

`fetch_rasters.py --rasters lulc,ndvi` writes the remote-sensing rasters into `rs/` beside the
elevation raster, and describes them in a **second sidecar**, `rs/rs.provenance.json`, with the same
envelope, `schema` and `boundary` as above. It is a separate file so that fetching land cover never
rewrites the evidence of the elevation and population run. It adds `lattice` (CRS, cell size, shape,
transform): every raster is written **on the prediction grid itself**, one pixel per grid cell.

- **`rasters.lulc<year>`** — 10m Annual Land Use Land Cover (9-class), Impact Observatory, Microsoft
  and Esri, CC BY 4.0. One float32 raster per class, `lulc<year>_<class>.tif`: the share of the
  cell's *observed* area in that class. Cloud and nodata pixels are in neither numerator nor
  denominator; a cell with nothing observed is nodata (`-9999`). `lulc<year>_observed.tif` is the
  observed fraction of the cell, for the record, not a feature. `keys` lists each tile with the
  size and ETag the bucket listing gave (an ETag of a multipart upload is not a content hash);
  `files` the sha256 of every raster written. The tiles overlap past their UTM zone and latitude
  band edges, so each counts only the pixels whose centre lies in its own zone and band.
- **`rasters.ndvi<year>`** — ESA WorldCover Sentinel-2 yearly NDVI percentiles, CC BY 4.0, with the
  provider's `attribution` and `citation`. Three float32 rasters, `ndvi<year>_p10`, `_p50`, `_p90`
  (bands 3, 2, 1 of the source, as its tags state): the area-weighted mean over the cell of each
  pixel's own percentile, after the source's scale and offset (`0.008 · DN − 1`), nodata (255)
  excluded per band.
- **`coverage.ndvi<year>`** — `valid_share`: the share of the boundary's source pixels valid in all
  three bands, measured at full resolution. Below `threshold` (0.99) the run stops, writes no NDVI
  raster, and records the figure here with `status: "failed"`.

## What this file does not claim

- **Not that the rasters are suitable for a given area of interest.** It records that they were
  fetched from the named products at the named versions.
- **Not that the source data is correct.** Upstream accuracy is the upstream product's claim.
- **Not that the run succeeded.** That is `status`, and it is the first field for a reason.

## Versioning

`schema` names the shape of this file. A field added in a backward-compatible way does not
change it; removing a field, renaming one, or changing what an existing field means does, and
the version is incremented. A reader that does not recognise the version should say so rather
than guess.

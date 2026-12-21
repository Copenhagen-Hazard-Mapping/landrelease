# Third-party data

`scripts/fetch_rasters.py` derives rasters from the open datasets below: elevation and population
by default, land cover and NDVI with `--rasters lulc,ndvi`. The software in this repository is
Apache-2.0 (`LICENSE`, `NOTICE`); these datasets keep their own licences, and any map, table or
model output built on them carries the attribution below. Replace `<date>` with the access date that
`data/raw/rasters.provenance.json` (elevation, population) or `data/raw/rs/rs.provenance.json` (land
cover, NDVI) records for each source (`downloaded_utc`).

**Elevation.** Copernicus DEM GLO-30 (Copernicus WorldDEM-30), Cloud Optimized GeoTIFF tiles from
https://registry.opendata.aws/copernicus-dem (s3://copernicus-dem-30m/), used under the "Licence for
the use of the Copernicus WorldDEM-30" (free and open). Accessed `<date>`; the milestone run's
record says 2026-09-15. **Changes:** mosaicked, reprojected and clipped onto the prediction grid;
slope is derived from it. It is a surface model, so slope in built-up or wooded ground partly
measures what stands there. Notice (licence, Article 6(b), for adapted or modified data): "produced
using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018
provided under COPERNICUS by the European Union and ESA; all rights reserved". **Liability**
(Article 6(c)): any licence, legal warning or notice under which the data, modified or not, reach the
public carries the sentence "The organisations in charge of the Copernicus programme by law or by
delegation do not incur any liability for any use of the Copernicus WorldDEM-30". Nothing built on
it may suggest that the Copernicus entities endorse it (Article 6(d)).

**Population.** WorldPop, Global_2015_2030 R2024B, 100 m, unconstrained, 2020 (v1), from
https://data.worldpop.org/GIS/Population/Global_2015_2030/R2024B/. "WorldPop datasets are licensed
under the Creative Commons Attribution 4.0 International License" (WorldPop hub). Accessed `<date>`;
the milestone run's record says 2026-09-15. **Changes:** counts per source cell summed, area-weighted,
into the prediction grid and written as persons per km², with the reprojection's conservation of the
total recorded. No citation for this release was found on the pages read; cite the product as named
here.

**Land cover.** 10m Annual Land Use Land Cover (9-class), 2018, by Impact Observatory, Microsoft
and Esri, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Accessed
`<date>` from https://registry.opendata.aws/io-lulc (s3://io-10m-annual-lulc/). Karra, Kontgis,
et al. “Global land use/land cover with Sentinel-2 and deep learning.” IGARSS 2021-2021 IEEE
International Geoscience and Remote Sensing Symposium. IEEE, 2021. **Changes:** aggregated to the
share of each class in 250 m grid squares, cloud and nodata pixels excluded.

**NDVI.** © ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020)
processed by ESA WorldCover consortium. VITO. (2026). ESA WorldCover Sentinel-2 yearly NDVI
percentiles composite 2020, 10 meter COG format. Flemish Institute for Technological Research.
https://doi.org/10.71570/rnbr-y286. Licensed under CC BY 4.0. Accessed `<date>` from
https://registry.opendata.aws/esa-worldcover-vito-composites (s3://esa-worldcover-s2/).
**Changes:** scaled to NDVI and averaged, area-weighted, in 250 m grid squares, nodata excluded.

## Context layers supplied by CHM

CHM (Copenhagen Hazard Mapping) supplied the context layers of the milestone run. They are **not in this repository and
are not redistributed**. The sources below are as CHM's overview of the data names them. Their
licences follow those sources and **are to be confirmed by CHM**; nothing more is claimed here.

| layer | source as named by CHM |
|---|---|
| buildings, rivers | Geofabrik (OpenStreetMap extracts) |
| education and financial points | HOT OSM |
| airport points | not named in CHM's overview (its airport polygons: HOT OSM) |
| roads, health facilities | HDX (OCHA) |
| conflict events | UCDP |
| national boundary | geoBoundaries |
| hazard records | CHM and the mine-action organisations whose records it holds |
| town-level incident layer (`configs/ml_phase_rs_llm.yaml`) | AOAV (Action on Armed Violence) incident records, via landrelease-llm's export. AOAV publishes the data under CC BY; attribution: "Source: Action on Armed Violence (AOAV), explosive violence data". This repository holds no AOAV record and nothing derived from one. |

OpenStreetMap data is "licensed under the Open Data Commons Open Database License" (ODbL,
openstreetmap.org/copyright). **Every map built on an OpenStreetMap-derived layer carries "©
OpenStreetMap contributors"**, with the full source list where the map is published. Whether that
short form meets each licence is to be checked before any public use.

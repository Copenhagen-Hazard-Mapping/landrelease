# Third-party data

`scripts/fetch_rasters.py --rasters lulc,ndvi` derives rasters from the open datasets below. The
software in this repository is Apache-2.0 (`LICENSE`, `NOTICE`); these datasets keep their own
licences, and any map, table or model output built on them carries the attribution below. Replace
`<date>` with the access date that `data/raw/rs/rs.provenance.json` records for each source
(`downloaded_utc`).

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

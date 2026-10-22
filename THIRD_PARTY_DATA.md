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

## Event data supplied by the client

The method configs `configs/ml_phase_rs_llm_SOURCE_mine.yaml`, `configs/ml_phase_rs_llm_SOURCE.yaml`
and `configs/ml_phase_rs_llm_events.yaml` read two event layers that the client supplied as
extracts. They are **not in this repository and are not redistributed**. The distance layers derived
from them stay internal: a distance layer is zero at each event, so it would give the event
locations away.

**SOURCE.** Source: SOURCE (SOURCE), https://SOURCE.com. Extract
supplied by the client; accessed `<date>` — the access date of the extract is to be confirmed by
the client, and is not earlier than 2026-03-27, the latest event date in it. The extract holds
events dated 2016-01-01 to 2026-03-27. **Filter applied:** `SOURCE` is "SOURCE" or "SOURCE" (`scripts/filter_layer.py`); no time filter. **Changes:**
used as the distance from each grid cell and sample to the nearest filtered event and that event's
`SOURCE`; no event is added or amended. Use is subject to SOURCE's SOURCE
and SOURCE. Every map, figure or slide of a model that uses this layer carries, on the
visual itself at the bottom or in the legend: *Source: SOURCE (SOURCE), SOURCE.com, accessed `<date>`; events with SOURCE "SOURCE"
or "SOURCE", used as distances.*

**SOURCE.** Source: SOURCE (SOURCE) incident data, used under the
client's SOURCE partner access. The extract holds incidents dated 2015-11-09 to 2026-06-25. **No
filter:** all incidents; no time filter. **Changes:** used as the distance to the nearest incident
and that incident's `SOURCE`. SOURCE's terms are not public; nothing beyond the client's
partner access is claimed.

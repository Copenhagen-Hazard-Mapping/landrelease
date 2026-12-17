# Security

## Reporting a vulnerability

Report a suspected vulnerability privately to the maintainers at Copenhagen Hazard Mapping and GeoLambda GmbH,
through GitHub's private vulnerability reporting: on the repository page, open the **Security** tab and choose
**Report a vulnerability**. Do not use public issues, pull requests or discussions for vulnerabilities.

## Trust model

LandRelease runs on the operator's own machine, against the operator's own workspace. It treats the
following as trusted input, like code:

- **Configs.** A config names the files a run reads and writes, and they are used as given. Run only
  configs you wrote or reviewed.
- **Model artefacts.** The `.joblib` bundles under `data/outputs/models/` are Python pickles, and loading
  one runs code. The digest kept beside each bundle detects an accidental change, not a deliberate one.
  Load only bundles you created yourself or received from someone you trust, over a channel you trust;
  never load one from an unknown source.
- **Input data.** Inputs named in a config must be local files: GDAL virtual paths and URLs are refused,
  vector layers must be GeoPackage or GeoJSON and rasters GeoTIFF, and each file is opened only with the
  driver of its format. These checks refuse some malformed or mislabelled inputs, but they are not a
  defence against a file crafted to attack GDAL itself. Use layers from sources you trust.
- **The completion-report parser** (`parser/`) reads `.docx`, `.xlsx` and `.pdf` files with third-party
  libraries. Use it only on files from a trusted source.

This trust model covers local use.

## Sharing run outputs

This applies to any organisation that operates a workspace. Run outputs are derived from the data a deployment
holds, so the organisation holding that data decides what leaves it.

- **May be shared, when the organisation holding the data decides so:** the map sheet (`map_<model>.pdf`), the
  legend page (`legend_<model>.pdf`) and the class layers (`priority_<model>.tif`, the classes of
  `priority_<model>.gpkg`, `priority_<model>_classes.geojson`). They show classes of grid cells, not records.
- **Only with the consent of the data owner:** the layer of recorded hazards, and any map or layer that shows it,
  such as a sheet drawn with `--hazard-on-record` and its `hazard_on_record` layer. It shows where the owner's
  hazard records lie.
- **Stay internal:**
  - run manifests (`input_manifest_<config>.json`): a manifest lists every input with its size and digest;
  - the notes file (`priority_<model>_notes.txt`): it carries the small print kept off the sheet, among it the
    sources and the date the hazard records were last received;
  - model bundles (`data/outputs/models/*.joblib`): a model bundle is a pickle fitted on the data, and loading one
    runs code;
  - everything else under `data/`: the input layers and every intermediate file, among them the samples drawn
    inside the recorded hazards.

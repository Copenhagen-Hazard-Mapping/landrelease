# Security

## Reporting a vulnerability

Report a suspected vulnerability privately, through GitHub's private vulnerability reporting: on the
repository page, open the **Security** tab and choose **Report a vulnerability**. Please do not open a
public issue, pull request or discussion for it.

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

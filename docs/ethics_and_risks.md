# Ethics and risks

This project is intended for humanitarian mine-action desk assessment.

The model should support expert prioritization, not replace field investigation. False
negatives may endanger people. False positives may waste scarce clearance resources.
Sensitive source data and prediction outputs should be handled carefully.

## Operational guardrails

- **Human-in-the-loop.** Outputs are a prioritization aid; every area must still be assessed
  and cleared by qualified experts following established mine-action procedures.
- **Asymmetric costs.** A missed hazard (false negative) is far more harmful than a false
  alarm. Thresholds should be chosen to favour recall, and low-probability areas must never
  be interpreted as "cleared". The operating threshold is `evaluation.threshold`; it is
  recorded in every metrics artefact, and a model cannot be scored at a threshold other than
  the one its metrics were measured at.
- **False alarms are an upper bound.** Negatives are weak labels: ground outside a recorded
  hazard polygon may be uncharted contamination rather than clear land. Both reported
  false-alarm figures may therefore overstate the true rate, and neither is evidence that the
  flagged ground was flagged wrongly.
- **Data sensitivity.** Hazard locations and predictions can expose vulnerable populations.
  Store inputs and outputs securely and share only with authorized stakeholders.
- **Distribution shift.** A model trained in one region/time may not transfer. Re-validate
  before applying to a new area, and document the training region and date.
- **No individual-mine claims.** The system estimates area-level risk only; it never asserts
  the presence or absence of a specific device.

## Dual use

The source paper raises this explicitly (its section 7): a system that predicts where mines are
likely to be is inherently dual-use, and the same output that helps prioritize clearance could
inform hostile activity. The paper's mitigation is procedural rather than technical — sustained
engagement with demining NGOs and mine-action bodies, and transparency about the intended
application. The same applies here:

- Share models, predictions and hazard inputs only with recognised mine-action actors.
- Record who received an export and for what purpose.
- Treat the risk grid as sensitive data in its own right, not as a derived artifact that is
  safe to publish because the source data was already held.

### A trained graph model carries the training coordinates

`GCNClassifier` keeps the training points as spatial context for inference: a fitted model
holds `context_coords_`, the **raw coordinates it was trained on**, up to `max_context`
(default 20 000 — large enough that in practice it is all of them), together with the
standardised features. Positives are sampled inside hazard polygons and hard negatives on
rings around them, so that array is a point cloud of the hazard geography.

**For the graph models the artifact is the data.** A `gnn.joblib` shared with a partner
discloses where the training hazards are, whether or not the predictions are shared. Treat one
as you would the hazard layer itself. The tabular models (`random_forest`,
`logistic_regression`) do not retain coordinates.

Before a graph model leaves your control, either reduce `max_context`, express coordinates
relative to a scene origin, or decide deliberately that the recipient may hold the underlying
hazard geography.

## What is enforced technically

Policy above; mechanism here. Hazard evidence is excluded from version control by extension,
anywhere in the tree, and `tests/test_artifact_integrity.py` fails the build if coordinates,
record identifiers, place names or home-directory paths reach a committed file. Fabricated
data cannot be read as evidence, and cannot overwrite evidence, without an explicit call-site
override (`landrelease.provenance`). None of that substitutes for the judgement above —
it only removes the failure modes that are mechanical.

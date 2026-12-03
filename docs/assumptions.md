# Assumptions

This pipeline implements the method described in the reference paper (Cirillo et al., 2024,
[arXiv:2405.09444](https://arxiv.org/abs/2405.09444)). It is an independent implementation
written from that paper, not a port of the authors' system.
This document records the assumptions the method rests on, and — in the second half — every
place where this implementation deliberately departs from the paper.

## Labelling assumptions

1. Known hazardous polygons are treated as positive examples.
2. Areas outside known hazardous polygons are **not** guaranteed safe.
3. Negative samples are therefore weak labels.
4. Hard negatives are sampled near hazardous polygons on the reasoning that ground close to a
   confirmed hazardous area is far more likely to have been surveyed — and found clear — than
   remote ground. That is an assumption about *survey coverage*, not about mine density.
5. Predictions are decision-support risk estimates, not ground truth.
6. Operational use requires domain-expert review.

## Modelling consequences

- Because negatives are weak labels, absolute probabilities are **not** calibrated to a true
  base rate. Treat model output as a **relative ranking** for prioritization. The five risk
  bands (`risk_label`) inherit that caveat: their cut-offs are conventional, and the paper is
  explicit that an operational deployment must have them set by mine-action experts.
- Spatial autocorrelation means naive random cross-validation is optimistic. Evaluation uses
  **spatially blocked** cross-validation so nearby points cannot appear in both the training
  and validation folds.
- `class_weight: balanced` is used so the (weakly labelled) negatives do not dominate learning.
- Every dataset in the sampling matrix shares the same positives. The train/test split is
  therefore drawn **once, over spatial blocks**, and only then intersected with each dataset;
  splitting per dataset would place the same positive point in one dataset's training half and
  another's test half, and inflate every number in the matrix.
- The models are trained on features that individually correlate only weakly with hazard
  presence. The paper reports the same (its Fig. 13), and it is the reason the output is useful
  as a prioritization surface rather than as a detector.

## Deviations from the paper

Each of these is a considered choice, not an oversight.

### Coordinate reference system
The paper works in QGIS and does not state a projection. Here every geometric operation runs in
a projected, metre-denominated CRS, resolved automatically to the UTM zone covering the data
(`project.crs_metric: auto`). Web Mercator is rejected with a warning: its scale factor is
`1 / cos(latitude)`, which would turn a 500 m buffer into 412 m at Kabul and 490 m at Phnom
Penh — a systematic, latitude-varying error in every buffer, distance and grid step.

### Distance to lines
The paper explodes road and waterway lines into ~4.6 M and ~1.0 M vertices and runs QGIS's
"Distance to nearest hub (points)", because that tool cannot take a line as a destination. This
implementation computes the true point-to-geometry distance with a spatial index. It is the
same quantity without the vertex-spacing discretisation error, and it is faster.

### Hard-negative placement
`hard_mode: ring_line` (the default) reproduces the paper's QGIS recipe — buffer, polygons to
lines, QChainage — placing negatives at *exactly* the buffer distance from a hazard, which is
what makes a "500 m dataset" mean what its name says. `hard_mode: annulus` fills the band
between consecutive buffers instead; it gives denser coverage, but a point's buffer label then
only bounds its distance from above. Both filter out candidates that land inside another hazard
polygon, as the paper prescribes.

Any buffer that cannot supply its quota of negatives — a thin ring clipped away by the national
border, say — hands the shortfall back to the other buffers, so the positive/negative balance
the method relies on is preserved rather than silently lost.

### Graph edge weights
The paper states that the GNN edge weight "corresponds to the distance between two location
points". Taken literally, a raw distance makes *farther* neighbours contribute *more*, which
inverts the spatial prior the graph exists to express. The default is therefore an
inverse-distance weight, `1 / (1 + d / scale)`, bounded in `(0, 1]` and monotonically decreasing.
`graph.weight: raw` reproduces the literal reading and `graph.weight: none` gives the
unweighted graph the paper calls "GNN" as opposed to "GNN with weights".

### Graph convolution at inference time
The paper's GNN is a transductive node classifier over one graph built from all sample points.
To predict for locations not present at training time, this implementation rebuilds the graph
over the union of the training anchors and the query points and reads back only the query rows.
Training *labels* never enter the forward pass, so this adds spatial context without leaking
supervision.

### Neural network implementation
The FNN and GCN are written directly on NumPy rather than Keras/PyTorch. The networks are small,
the dependency is heavy, and the explicit backward passes are checked against finite differences
in the test suite. Architecture follows the paper: an FNN module produces initial node
representations, two graph-convolution layers aggregate neighbours (more would over-smooth), a
second FNN module follows, and a sigmoid produces the class. Optimisation is AdamW with early
stopping on validation accuracy at patience 50.

### Held-out study areas
`evaluation.study_areas` names regions reserved from training. Two things now protect them, and
neither is optional:

* **They are removed from the development data.** Cross-validation, the strategy matrix and the
  multicollinearity / importance diagnostics all run on the rows *outside* every declared area.
  Previously they ran on the whole dataset, so the reserved region influenced which model,
  feature set and hyper-parameters were chosen even when nobody read a study-area number.
  Withholding a region from the final fit while tuning on data drawn from it is not a holdout.
* **They are not scored unless asked.** `landrelease experiment` reports nothing for them;
  `--holdout` (API: `run_experiments(holdout=True)`) scores them and appends a record to
  `paths.holdout_log` with a fingerprint of the settings used. A holdout cannot be protected
  from being looked at, but the number of looks - and whether they were at the same candidate
  or at different ones - can be made countable after the fact, which is what the log is for.

The shipped configs declare no study areas, so development is the whole dataset and none of the
existing numbers move until a region is actually reserved.

### What a positive label means
The corpus is completion reports, and `landrelease.hazards.label_state` classifies each into
`positive` (items were found), `zero` (a findings list was parsed and was empty - the ground was
surveyed and found clear) or `unknown` (the report does not say). Until now the sampler ignored
that column and drew positives inside every polygon, including the `zero` ones.

`sampling.positive_label_states` now governs this, defaulting to `[positive, unknown]`:

* `zero` is **excluded**. That record establishes the opposite of contamination; a positive drawn
  inside one teaches the model the reverse of the evidence. In the corpus measured these are a
  small share of the polygons - small, and wrong in the direction that matters.
* `unknown` is **admitted**, and this is the load-bearing assumption. Those records attest that an
  area was worked, not that anything was found in it. In the corpus measured they are the large
  majority of the polygons, so the models are substantially learning *where survey happened*
  rather than where contamination is. Restricting to evidenced records alone leaves too few
  polygons and positive points to train on; admitting them is the lesser problem, but it is a problem and belongs beside
  every metric this pipeline reports. `landrelease check` states the breakdown, and both the model
  bundle and the experiment report record the policy a result was produced under.

A polygon excluded from the positives still shapes the negatives: it stays inside the exclusion
buffer and inside the union the hard-negative rings are offset from, because "not usable as a
positive" is not the same claim as "ordinary ground". The one exception is released land: a
`zero` record supplies negatives of its own under `hybrid` — see *Negatives on released land*. A hazard layer carrying no `label_state`
column is unaffected - every polygon supplies positives, as before.

**Survey-status layers.** Hazard layers exported from operators' databases carry a survey status, a
hazard class, device counts or area fields instead of a parsed findings list. They are mapped onto
the same three states by evidence, applied per record in order. A recorded device count above zero
is `positive`. Otherwise a cancelled record — a cancelled status, or a closed record whose only
non-zero area field is the cancelled area — is `zero` when it carries no confirmed-hazard evidence:
cancellation after non-technical survey is evidence of absence (IMAS 07.11), which widens `zero`
beyond a parsed, empty findings list. A cancelled record that does carry such evidence is
contradictory and is `unknown`, since absence and confirmed presence cannot both hold. Otherwise a
confirmed hazardous area (CHA), by class field or by remaining confirmed area above zero, is
`positive` whatever the status, following RELand (Rubio et al. 2023, arXiv:2311.03115, §3.2);
Rafique et al. (2019) likewise trained on previously demined areas (abstract). Everything else is
`unknown`: a suspected hazardous area rests on indirect evidence only. **Clearance without recorded
finds is `zero` — decided 2026-09-22.** Where a technical survey or clearance was completed, the land
released and handed back, and the findings recorded as none, the record evidences the absence of
contamination and enters training as a negative; in IMAS 04.10 terms that is reduced land, no
evidence of contamination found through intrusive intervention. Cancelled land — no evidence found
without intrusive intervention — stays `zero`. A record whose findings fields are blank is excluded
from training: a blank is not a zero, and absence of a record is not a record of absence. *Superseded,
kept as history:* until 2026-09-22 clearance without recorded finds was held to evidence neither
contamination nor its absence, and was `unknown`, never `zero` (IMAS 07.11). One field combination in the
corpus measured meets the new rule — a cleared status with a recorded device count of zero, in a single
layer — moving those records from `unknown` to `zero` and leaving every other layer unchanged; no
positive changes state. The blank-fields exclusion is the
narrow one, settled the same day: a record whose only information is a blank or absent findings
field supplies no positives, which is what the strict
`positive_label_states = [positive]` policy already does, and that policy excludes a superset of
them. No model-level figure has been remeasured under it.
The area fields' units are undocumented
and their values do not add up to the polygon they describe — per polygon the fields sum to
anywhere from well below to well above its area, and a large share of polygons carry no
value above zero — so only `> 0` indicators are used. Of the positives across the layers, a
minority rest on recorded finds, very few on remaining confirmed area, and the majority on a class
field. A large part of those come from one layer of completion polygons whose CHA class is a value
added for every record during cleaning, not a source field; the only source field bearing on outcome
is the form name, and its meaning for land status is not established. In another layer the class
field is not corroborated by survey outcome in a number of records — most of those cancelled by
status, and some closed with only a cancelled area — which are classed CHA but were cancelled; it
also classes every record with a rejected status CHA, and what that status means in the operator's
IMSMA configuration is not established. The contamination recorded in that layer is mostly cluster
munitions and IEDs, with a smaller share of ERW and a few battlefield, minefield, confrontation-area
and BAC records, and a noticeable number of records with no type; whether positives should be
stratified by type is open. ERW and UXO incident points from incident-reporting sources are not
part of the hazard layer: a point has no area
and supplies no positive sample (`src/landrelease/sampling.py:272`). Whether incident data enters
the pipeline by another route is open. Two further choices are made where the paper is silent.
Positive points are placed by uniform rejection sampling over each polygon's bounding box, with an
interior fallback for polygons that defeat it (`src/landrelease/sampling.py:112-146`, `:183-205`):
arXiv:2405.09444 §4.2 prescribes two points per polygon but not their placement. Hazard records are
merged without de-duplication: the paper addresses overlapping records only for negatives, filtering
buffer points that fall inside another hazard polygon (§4.2), and not for positives. The reference
paper is silent on SHA and on cleared land, so this rule is this project's, not the paper's.
RestoreAI (arXiv:2507.19873) addresses technical survey rather than desk assessment and does not
bear on this rule; it is out of scope here. In that same layer the class field is assigned loosely:
most of its records are classed CHA, among them most of the records whose status is closed and
most of the closed records whose only non-zero area field is the cancelled area.

### Negatives on released land
The paper draws every negative outside the recorded hazards. This implementation adds one stratum
it does not have: under `strategy: hybrid`, a hazard record whose `label_state` is `zero` —
cancelled after non-technical survey, or cleared with no finds recorded — supplies **negatives
inside it**, source and kind `zero_land`. Such a record states the absence of contamination on
that ground, which is the only negative evidence the corpus holds; every other negative is weak.

They are **added** to the hybrid set, not taken from its quota: `negatives_per_positive` still sets
the random and hard negatives, and `zero_land` comes on top. They sit on the cell centres of a grid
at `ring_spacing_m`, the hard-negative spacing, laid per polygon; points within
`exclusion_buffer_m` of any non-zero record — whatever the positive policy admits — or outside the
study area are dropped. They carry `label_state` `zero`, and they are a dataset of their own in the
strategy matrix. The random and hard strata still keep out of `zero` polygons, as before.

Released land is not proven clear: residual contamination is possible after all reasonable effort,
so a `zero_land` negative is stronger evidence than a random one, not a certainty. Left alone, the
stratum's size would follow the released area rather than the number of positives, so it is
**capped at `zero_land_fraction` of the quota negatives**: above the cap the points are drawn at
random with the project seed, below it every one is kept.

**The stratum is off in both shipped configs** (`zero_land_fraction: 0.0`). On the one corpus
measured, nearly all capped points came from a very few cancelled polygons, and nearly all of them sat in
a cross-validation fold whose training half held points from the same polygon — a leak the block
buffer cannot reach, because the polygons are larger than the blocks. The mechanism stays built
and tested; it is worth reconsidering once samples can be grouped by their source record and a
corpus holds released land spread over more than a few polygons, and a cap per polygon is then
the form to test.

### Missing values
The paper drops nothing explicitly. Here a row is dropped only if *every* feature is missing;
otherwise numeric features are median-imputed and categorical features fall back to `unknown`.
Imputation is fitted inside each cross-validation fold, so no statistic of a held-out block
reaches the training data. Dropping any row with a single missing value would discard points
that merely fall outside one raster's footprint, which is common along a national border.

### Geometry repair
Hazard polygons digitised over decades by many organisations routinely contain
self-intersections, and GEOS refuses to union such a layer. Invalid rings are repaired with
`make_valid` on read, and null/empty geometries are dropped with a warning.

### Cross-validation
The paper reports a 75/25 split. This implementation additionally runs **spatially blocked**
`GroupKFold`, which is a stricter and more honest estimate of out-of-area performance. The
75/25 blocked holdout is still used for the sampling matrix, to keep that experiment comparable
to the paper's.

`landrelease check` also **recommends** a `block_size_m`, which the paper does not: the 90th
percentile nearest-neighbour distance between distinct hazard locations, rounded up to the next
500 m and floored there. It is advisory and changes nothing on its own.

**The basis is a proxy and is labelled as one wherever the number appears.** Nearest-neighbour
distance measures label clustering, not spatial autocorrelation; the appropriate basis is the
autocorrelation range of the features (Roberts et al. 2017, *Ecography* 40(8), 913-929). The
proxy is used because it needs only the hazard layer, which exists before any feature is built.

The p90 basis was measured rather than assumed: on the corpus measured, the recommended block
split only a small share of close neighbour pairs, a markedly smaller block split several times
as many, and doubling the block bought little at half the block count. `check` reports the
current number.

### Detection metrics: PoD, FAR, polygon overlap
The paper reports macro-F1, accuracy and ROC/AUC, and describes ROC as TPR against FPR across
thresholds. It never uses "PoD" or "FAR". This implementation adds that vocabulary, because the
reader at a mine-action organisation has the CWA 14747:2003 §8.5 meaning in mind — the standard
adopted by IMAS as Test and Evaluation Protocol 07.05, and the one a co-author of the paper uses
in his own ICRC work (Jebens et al., *JCWD* 24.1, 2020). Reporting only the machine-learning
names would leave that reader to translate, and translating is where a denominator gets lost.

Nothing is renamed: `recall`, `f1_macro` and the rest keep their names and values. `pod` is the
same number as `recall`, computed once and published under both names.

**Two false-alarm figures, with different denominators, and the difference matters.**
`far_rate` is `FP / (FP + TN)` at the operating threshold — the machine-learning false-positive
rate, and the only one that exists per cross-validation fold. `far_per_km2` divides the flagged
cells that hit no hazard by the **assessed grid area**, which is the CWA sense: false alarms over
the area *searched*. False positives per km² of *flagged* area is a third quantity, is easily
mistaken for the second, and is deliberately not implemented.

**PoD carries a Wilson 95 % interval; `far_per_km2` carries none.** The binomial interval CWA
practice asks for is right for PoD: it is a count of detections over a count of targets. The
matching Poisson interval for a per-area FAR is not, and is rejected. Poisson assumes independent
discrete alarms along a searched lane; contiguous raster cells of a smooth probability surface
are not independent events — neighbouring cells share features and are spatially autocorrelated,
which is the same property that forces spatially blocked cross-validation everywhere else in this
project. The interval would be narrow and wrong, which is worse in a gate artefact than no
interval at all.

**Both false-alarm figures are an upper bound**, and this is stated wherever they are. Negative
labels are not ground truth — the paper says so itself — and ground outside a recorded hazard
polygon may be uncharted contamination rather than clear land. A counted false alarm may be a
true detection nobody has surveyed.

**Partial overlap: any intersection is a hit.** A flagged cell that intersects a hazard polygon
at all counts as a detection; one that touches a boundary with zero intersection area does not.
The conservative direction, and consistent with positives being sampled anywhere inside a
polygon rather than at its centre. A centroid test was rejected — it calls a cell 49 % covered by
a hazard clean, which is the wrong way to be wrong in mine action — and so was a minimum overlap
percentage, which needs a cut-off nobody has evidence for. `n_flagged_partial_overlap` reports how
many cells the rule actually governs, so its influence on a given run is visible rather than
assumed.

**Hazard geometry is repaired before it is dissolved.** Field-digitised polygons can be
topologically invalid, and an invalid polygon does not fail loudly: a self-intersecting "bow-tie"
has an area of exactly zero under the shoelace formula, so the hazard would disappear from every
areal metric silently. Null and empty geometries are dropped, the rest are passed through
`make_valid`, and anything still invalid stops the run. `n_hazard_input`,
`n_hazard_empty_dropped` and `n_hazard_made_valid` are reported so a reader can see how much
repair stood between the input and the number. In the corpus measured the delivered layer is
already clean — the importer filters on validity — and invalid records observed are held back in
the parser's quarantine output.

**"Unflagged", not "reduced".** The share of assessed ground the model did not flag is reported
as `unflagged_area_share` and described as the **share of area not prioritised**, and nothing
more: low risk is not cleared, and a cancellation decision rests on survey evidence, which a model
score is not. Under IMAS 07.11 *reduction* is by definition the output of a technical survey, which
is intrusive; this is a desk assessment and cannot produce it. A test asserts no field in any
metrics artefact claims otherwise, and another that no shipped text presents model output as the
basis of a cancellation.

References: Cirillo et al. 2024 (arXiv:2405.09444); CWA 14747:2003 §8.5, adopted as IMAS T&E
Protocol 07.05; Gaal, Mueller, Ewert, Wilrich, Spyra 2006, ECNDT (PoD/FAR formulas and their
confidence assumptions); Jebens, Sawada, Shen, Tollefsen 2020, *JCWD* 24.1; IMAS 07.11 *Land
Release*.

### Hyperparameter search
The reference paper reports its models at fixed settings. This implementation keeps fixed settings as the defaults
and adds an opt-in **nested search** (`landrelease tune`, optional `tuning` extra) over a few parameters of the random
forest and LightGBM. It asks whether other settings carry over to ground the models never saw, so the search is
built not to flatter itself:

* **Whole regions are held out.** The outer folds are grid squares of 100 km, in a seeded balanced order. Each
  cross-validation group goes whole to one region, so no hazard record sits on both sides. Ordinary blocked folds
  would measure how parameters fill gaps inside a known area, which is a weaker question.
* **Nothing of the held-out fold enters the inner loop.** That covers its rows, its cells and the hazard ground of
  its groups. A test poisons all of them and finds every inner value unchanged.
* **The objective is capture, on a cell sample.** It is the mean share of positive hazard ground under the flagged
  cells at the four budgets. The sample is every cell with hazard ground plus a seeded, weighted background draw;
  kept whole it gives the report's value. The pilot compares it with the whole inner area before it is relied on.
* **The inner folds can hold out regions too** (`--inner regions`). Then the inner test asks the outer one's
  question, and each inner fold's capture counts equally. Blocked inner folds (the default) reward filling gaps
  inside known regions; tuning with the assessment's own spatial partitioning follows Schratz et al. (2019).
  With few regions one inner assignment is noisy, so the objective can average several (`--inner-repeats`), the
  same for every trial: repeated cross-validation, which lowers the assignment noise and keeps trials paired.
* **Trial 0 is the current defaults.** The search is compared with the model in use, never with a weaker one.
* **Outer folds count equally.** The figure read is the worst fold, beside the mean without the fold that holds the
  largest group. A per-fold cap on hazard ground was dropped: when one group holds a large share of all the ground,
  the cap cannot be met.
* **Declared study areas are refused.** The search reads every training row, which still includes any reserved
  region.

**No default changes in the phase that built the search.** A changed default is decided on the spread over the
region folds, recorded here, and is a further departure from the paper's fixed settings.

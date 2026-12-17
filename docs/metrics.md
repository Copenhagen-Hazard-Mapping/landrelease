# Reading the metrics artefacts

Three files carry the numbers this pipeline reports, and this page defines every field in them.
It is meant to be enough on its own: nothing here assumes access to the project's planning
material.

| file | written by | holds |
|---|---|---|
| `data/outputs/metrics.json` | `landrelease train` | sample-level metrics per model, from spatially blocked cross-validation |
| `data/outputs/areal_metrics.json` | `landrelease predict` | metrics that need the prediction grid and the hazard polygons — **in-sample** |
| `data/outputs/oof_metrics.json` | `landrelease predict` | the same questions asked **out of fold**: every cell and every sample scored by a model that never saw its ground |

All three carry the same header, and the files from one run agree on it field for field. The
heat-map rasters `predict` also writes have their own section, after `oof_metrics.json`.

## The header

| field | meaning |
|---|---|
| `run_id` | identifies the run: a 16-character fingerprint of the settings, a hyphen, then the UTC time the run started in ISO 8601 basic form to whole seconds — `802475a2b85502b7-20260908T103818Z`. `predict` takes it from the model bundle it loaded, so a risk grid scored weeks later still pairs with the training run that produced the model. |
| `threshold` | the **operating threshold**: at or above this probability a cell counts as *flagged*. Every decision drawn from a probability uses it. |
| `risk_thresholds` | the four cut-offs between the five risk bands: very low, low, medium, high, very high. |
| `flagged_band_min` | the lowest band a flagged cell can be in — `"high"` when the threshold is 0.4. The threshold is required to sit on a band cut-off, so "flagged" and "this band or above" always describe the same cells. Recorded rather than reconstructed. |
| `positive_label_states` | which hazard records were allowed to supply positive samples. **Every figure in the file was produced under this policy**; a metric read without it means something else. |
| `hazard_filter` | which hazard records the **areal** metrics were scored against. See the note below — it is not the same set as `positive_label_states`. |
| `resolved_inputs` | which file each input layer resolved to, one entry per input key. See *Which files were read*, below. |
| `input_digests` | size and SHA-256 of the hazard and boundary layers. |
| `caveats` | see *The upper bound*, below. It is repeated in the file because it belongs beside the numbers, not in a footnote. |
| `created_utc`, `landrelease_version`, `feature_set` | when, with which code, over which feature set. |

The operating threshold is a **domain decision**, set by a deployment's mine-action experts. It
is not a property of the model, and changing it changes what every figure below means — which is
why `predict` refuses to score a model at a threshold other than the one it was measured at.

**The two hazard sets are not the same set.** `positive_label_states` says which hazard records
were allowed to supply training positives. The strict policy `[positive]` is a **superset** of the
exclusion of records whose findings field is blank: in the corpus measured it excludes markedly
more records than that exclusion alone, and most of them are `unknown` with no evidence and no
findings value; `check` reports both counts. `hazard_filter` says which ones the areal metrics were
scored against: **every hazard polygon except released land**, `label_state` `zero`. So an
`unknown` record excluded from training by the strict policy can still turn a flagged cell into a
hit, while a `zero` record never can. Read the two fields as what they are: one describes the
training labels, the other the scoring geometry.

### Which files each input key resolved to

Input layers may be declared by extension-less stem — `data/raw/hazards` rather than
`data/raw/hazards.gpkg` — in which case the pipeline finds the one file of that name with a
recognised extension. That convenience creates a question the artefact has to answer: **which
file did that stem point at for this run?**

`run_id` cannot answer it. It is a fingerprint of the *method* — sampling, features, models,
evaluation settings — and deliberately excludes file paths, so two runs that read different
hazard layers can carry the same `run_id`. `resolved_inputs` closes that gap.

| | |
|---|---|
| `resolved_inputs` | Every input key, mapped to the path it resolved to, relative to the workspace root; an input outside it as `<outside>/<name>` — such inputs are named explicitly in the config, and `input_digests` covers `hazards` and `boundary`. **A key that resolved to nothing is `null`, never omitted** — so "this deployment has no conflict data" is distinguishable from "nobody looked". |
| `input_digests` | For `hazards` and `boundary` only: `size_bytes` and a `sha256` of the resolved file. These two decide what the model learned and where it looked, which is why they are worth hashing; digesting a country-scale raster on every run is not. |

`resolved_inputs` records which file each input key resolves to for the process that wrote the
artefact, not which files that process opened; `predict` reads the feature layers too, so they
are normally populated in both artefacts.

Two artefacts from one run agree on both blocks, as they do on `run_id`.

### Rounding

Every floating-point number in both files is rounded to **six decimal places** as the last step
before it is written. That is finer than anything here is measured to — a square metre expressed
in km² is 1e-6 — and it is one uniform rule over every field rather than a list of special cases.

Nothing computed from these values is rounded: the rounding happens at the file boundary only,
and the order of a ranking is fixed before it is applied. Its purpose is to stop two figures that
are equal in principle from differing in the fifteenth decimal because of the order the additions
happened in, which invites a reader to look for meaning in noise.

## `metrics.json` — sample-level

Per model, under `models.<name>.cv`. The cross-validation is spatially blocked: samples that sit
close together are correlated, so whole blocks of ground stay inside one fold.

| field | definition |
|---|---|
| `confusion_matrix` (per fold) | `tp`, `fp`, `tn`, `fn` at the operating threshold. |
| `confusion_matrix_total` | those counts **summed** over the folds. |
| `pooled.pod` | **Probability of Detection**: `tp / (tp + fn)`, recomputed from the pooled counts. Equivalent to CWA 14747 §8.5 PoD — detected targets over total targets. Identical in value to `recall`; two names for one number, so the file can be read in either vocabulary. |
| `pooled.pod_ci95` | Wilson 95 % binomial interval on PoD. `null` when there were no positives to bound. |
| `pooled.far_rate` | **false-alarm rate**: `fp / (fp + tn)`. This is the ML false-positive rate. It is **not** the per-area FAR a mine-action reader may expect — that one is in the other file. |
| `mean`, `std` | mean and standard deviation of the per-fold values. **`mean.pod` is a mean of ratios and is not the same as `pooled.pod`**: it weights a fold holding three positives as heavily as one holding three hundred. Quote the pooled figure. |
| `n_groups` | how many cross-validation groups the rows were split by. **A group is a connected component over spatial blocks and hazard records**: a block is joined to every hazard record it holds a point of — a positive's own record, a hard negative's nearest record(s) when it lies within 50 m, a `zero_land` point's `zero` record(s) — and two records are joined where their polygons overlap. No group is ever divided between folds, so no fold is tested on ground whose record, or a record overlapping it, was in training. Artefacts written before record grouping counted **blocks** here, one group per block; the two counts are not comparable. |
| `largest_group_rows` | the rows in the largest group. It sits whole in one fold's test half, so a large value means that fold is partly a regional holdout. Sampling and training refuse a split whose largest group exceeds 10 % of the rows. |
| `n_folds` | how many folds stood behind each `mean`. A metric is undefined in a fold with no positives, and such a fold contributes nothing — so a mean over three of five folds says so here. |
| `f1_macro`, `precision`, `recall`, `accuracy`, `balanced_accuracy`, `roc_auc`, `average_precision` | standard classification metrics. F1 is macro-averaged over both classes. |
| `cv.importance` | permutation importance — see *Feature rankings*. |
| `models.<name>.impurity_importance` | how often the fitted trees split on each column. A different question from permutation importance, so a different key; never merge the two rankings. |
| `models.<name>.params` | every parameter the final model was built with, resolved: what the config names, then `models.DEFAULTS` (skipped for a model in `models.pinned`), then the library's default. Floats rounded like every other float in the file. Absent from artefacts written before 2026-11-23. |
| `library_versions` | the installed versions of the libraries that decide what an unnamed parameter resolves to (numpy, pandas, scipy, scikit-learn, and lightgbm, xgboost, catboost and optuna where installed). `params` holds only with these. |

The split behind every fold is recorded in the config: `evaluation.fold_seed` unset is the unshuffled `GroupKFold`
of every run before the setting existed; set, the groups are taken in a seeded order, each into the fold with the
fewest rows so far (`landrelease.folds`). `models.seed` unset falls back to `project.seed`; it seeds the models and
the permutation importance, never the sampling.

## `areal_metrics.json` — on the grid

**These figures are in-sample.** They score the final model, fitted on every sample, against the
hazard layer that supplied its positives: inside known hazards the map reflects the training
labels, so no figure here is a detection rate. The out-of-fold figures are in `oof_metrics.json`,
below; `basis` says which a file is.

The prediction grid is a lattice of square cells. A cell whose features could not be built has no
probability: it was **not assessed**, it can never be flagged, and it is outside every
denominator here.

| field | definition |
|---|---|
| `basis` | `"in-sample: ..."` — what the file measures, in words. |
| `status` | `"ok"`, or `"skipped"` with a `reason` when the workspace has no hazard layer to score against. The file is always written, so a run with no areal metrics is distinguishable from a run nobody made. |
| `n_cells`, `n_assessed`, `n_flagged` | cells in the grid; cells with a probability; cells at or above the threshold. |
| `assessed_area_km2` | the assessed cells' own area. Cells at the edge of the boundary are not clipped: this is the ground the model actually looked at. |
| `flagged_area_km2` | the flagged cells' area. |
| `far_per_km2` | **false alarms per km² searched**: flagged cells that are not hits, divided by `assessed_area_km2`. A flagged cell over `zero` ground alone is a false alarm: released land records no evidence of contamination, the same standing as any other non-hazard ground. This follows CWA 14747 §8.5, where the denominator is the area *searched*. False positives per km² of *flagged* area is a different quantity, is easy to confuse with this one, and is deliberately not reported. |
| `polygon_overlap_iou` | intersection over union of the flagged area against the hazard polygons, **clipped to the assessed area**. Hazards outside the grid could never have been flagged, so counting them would lower the score for a reason unrelated to the model. `null`, with a `reason`, when no hazard falls inside the assessed area — undefined is not the same finding as zero. |
| `hazard_area_km2`, `hazard_area_clipped_km2` | the hazard union before and after that clip, so the clip is visible. **Released land is not in it**: since `landrelease/areal_metrics/2` the union excludes `zero` ground. |
| `polygon_pod` | **target-level probability of detection** (CWA 14747): the share of hazard polygons that at least one flagged cell intersects, with `n_detected`, `n_polygons` and the counts per `label_state` — `null` where the hazard layer declares none. `zero` polygons are not targets and are not counted here; see `zero_polygons_flagged`. **One flagged cell suffices**, whatever share of the polygon is flagged: this answers "would a surveyor have been sent to this area at all", not "how much of it was covered". The denominator is the polygons intersecting the assessed area, as for the IoU; `n_polygons_outside_assessed` counts the rest. Unlike the sample-level PoD in `metrics.json`, which draws the same two points from every record, each polygon counts once here regardless of size. |
| `hazard_area_flagged_share` | the **area view**: hazard area under flagged cells over `hazard_area_clipped_km2`. Same numerator as `polygon_overlap_iou`, but divided by the hazard alone rather than by the union, so flagging clean ground cannot lower it. |
| `unflagged_area_share` | `1 − flagged / assessed`: the **share of area not prioritised**. See *Not prioritised, not cancelled, not reduced*. |
| `zero_polygons_flagged` | **released land marked as risk**: of the `zero` polygons intersecting the assessed area (`n_polygons`), how many at least one flagged cell reaches (`n_flagged`), their share (`value`), and `n_polygons_outside_assessed`. The same one-cell rule as `polygon_pod`, over the polygons `polygon_pod` leaves out. Not a detection. `null` where the hazard layer declares no `label_state`. **It counts polygons, not ground**: where released land is many small polygons beside a few large ones, the small ones decide it, and it does not measure how much released land is flagged. Read `zero_area_flagged_share` for that. |
| `zero_area_flagged_share` | **the area view of released land marked as risk**: `zero` area under flagged cells over the `zero` area inside the assessed cells, the `zero` polygons dissolved first so overlapping records count once — the same measure as `hazard_area_flagged_share`, over the ground that one leaves out. `null` where the hazard layer declares no `label_state`, or no `zero` ground lies inside the assessed area. Added within `landrelease/areal_metrics/2`: a file without the key predates it. |
| `n_hazard_polygons` | how many polygons were scored against, after the repair step below — released land excluded. |

Every hazard figure above — `polygon_pod`, `hazard_area_flagged_share`, `polygon_overlap_iou`, the
hazard areas and the hit test behind `far_per_km2` — is computed over the hazards the run scored,
under the `hazard_filter` this file records: every polygon except `label_state` `zero`. A layer
that declares no `label_state` has no released land to set apart, and every polygon counts.

**`landrelease/areal_metrics/1` and `/2` polygon-level figures are not comparable.** Under `/1`
every hazard polygon was a target, so a flagged `zero` polygon counted as a detected one and a cell
over `zero` ground as a hit; under `/2` released land is left out of the targets and reported apart.
`polygon_pod`, its denominator, `polygon_overlap_iou`, `hazard_area_flagged_share`, `far_per_km2`,
`hazard_area_km2` and `hazard_area_clipped_km2` all change meaning between the two; compare only
figures carrying the same `schema`.

### Hit or false alarm

A flagged cell that intersects a hazard polygon **at all** is a hit. A cell that merely touches a
polygon's boundary — sharing an edge or a corner, with zero intersection area — is a false alarm:
none of it is contaminated.

This is the conservative rule. It never turns a partly contaminated cell into a false alarm, and
it matches how positive samples are drawn in the first place: anywhere inside a polygon, not at
its centre. Two alternatives were considered and rejected — a centroid test, which calls a cell
49 % covered by a hazard clean, and a minimum overlap percentage, which needs a cut-off nobody
has evidence for.

**`n_flagged_partial_overlap`** counts the flagged cells that intersect a hazard without lying
wholly inside one. That is the population the rule governs: if the count is large, the choice
matters on this run; if it is small, it does not.

### Geometry repair

Hazard polygons digitised in the field can be topologically invalid. Dissolving an invalid
polygon either fails or, worse, silently returns a wrong area: a self-intersecting "bow-tie"
measures **exactly zero** under the standard area formula, so the hazard would vanish from every
figure without a word. Before anything is measured, null and empty geometries are dropped, the
rest are repaired, and anything still invalid stops the run.

| field | meaning |
|---|---|
| `n_hazard_input` | hazard records received. |
| `n_hazard_empty_dropped` | records with no geometry, or an empty one. |
| `n_hazard_made_valid` | records that had to be repaired. **If this is not zero, the metrics describe the repaired geometry**, which is the right thing to measure but worth knowing. |

### Not prioritised, not cancelled, not reduced

`unflagged_area_share` is the share of assessed ground the model did not flag: the **share of area
not prioritised** at that cut-off, and nothing more. Low risk is not cleared. A cancellation
decision rests on survey evidence (IMAS 07.11), which a model score is not.

It is deliberately not called "reduced land". Under IMAS 07.11, reduction is the output of a
**technical survey**, which is intrusive. This is a desk assessment: it prioritises ground for
survey, and decides nothing on its own.

## `oof_metrics.json` — out of fold

The questions `areal_metrics.json` asks, asked of ground the model never saw. Cross-validation
fits one model per fold; each **sample** is scored by the fold model that held it out, and each
**grid cell** by exactly one fold model, chosen in this order: the fold that held out the hazard
records under the cell (`record`); where those records sit in several folds, the fold of the one
with the largest share of the cell (`mixed`); otherwise the fold of the cell's own block of samples
(`block`); otherwise the fold of the nearest block holding samples (`nearest`). A rule that lands
on a fold that was never scored leaves the cell **unassessed**: every remaining model trained on
that ground. Graph models get no out-of-fold surface.

Cells are ranked by score, ties by position. An **area budget** flags exactly that share of the
assessed cells, rounded half up — counted, so ties cannot move the area. The threshold row flags
every cell at or above the operating threshold.

| field | definition |
|---|---|
| `schema` | `landrelease/oof_metrics/1`. |
| `basis` | `"out-of-fold: ..."` — what the file measures, in words. |
| `budgets` | the area budgets, as shares of the assessed area: 1, 2, 5 and 10 %. |
| `n_cells` | cells in the prediction grid. |
| `rule_counts` | per rule — `record`, `mixed`, `block`, `nearest` — the `cells` it decided, how many it left `unassessed`, and their `hazard_area_m2` (target ground in those cells). |
| `lift_note` | what `lift` is, and that it is provisional. |
| `unflagged_area_note` | what `unflagged_area_share` is — see *Not prioritised, not cancelled, not reduced*. |
| `not_computed` | enabled models with no out-of-fold surface: graph models. |
| `models` | per tabular model, the three blocks below. |
| `threshold_free` | per model, over every held-out sample: the scores that need no cut-off. |
| `roc_auc` | ROC AUC over all out-of-fold samples pooled — beside, not instead of, the fold means in `metrics.json`. `null` when one class is missing. |
| `pr_auc` | PR AUC over the same samples, estimated as average precision. **It moves with the positive share**, and the sampled share is not the prevalence on the ground. |
| `positive_share` | the share of positives among those samples — the PR AUC of a model that ranks at random. |
| `n_samples` | the out-of-fold samples behind the three figures. |
| `table` | per model, one row per budget and one at the threshold, with the columns below. |
| `row` | `"budget"` or `"threshold"`. |
| `area_budget` | the row's budget; `null` on the threshold row. |
| `threshold` | the operating threshold on the threshold row; `null` on a budget row. |
| `cut_off` | the lowest score flagged on a budget row; the threshold on the threshold row. |
| `area_share` | flagged cells over assessed cells. |
| `n_flagged` | flagged cells. Like every field from here to `unflagged_area_share`, it is the `areal_metrics.json` field of the same name, computed by the same code on the row's flagged cells over the out-of-fold surface. |
| `flagged_area_km2` | the flagged cells' area. |
| `far_per_km2` | false alarms per km² searched — an upper bound. |
| `polygon_overlap_iou` | flagged area against the hazard union, clipped to the assessed area. |
| `hazard_area_flagged_share` | target hazard ground under flagged cells over the target ground inside the assessed cells. |
| `polygon_pod` | target-level probability of detection, with `by_label_state`: a polygon counts once one flagged cell touches it. |
| `zero_polygons_flagged` | released land reached by a flagged cell — not a detection. |
| `unflagged_area_share` | the **share of area not prioritised** at the row's budget. The partner's acceptance criteria call this "area reduction"; in this file that term means the share of area not prioritised at the budget, and nothing more. |
| `pod` | sample level: held-out positives whose own out-of-fold probability is at or above the row's cut-off, over all held-out positives. |
| `pod_ci95` | the Wilson 95 % interval on `pod`. |
| `far_rate` | sample level: held-out negatives at or above the cut-off, over all held-out negatives — an upper bound. |
| `positive_area_covered_share` | `positive` hazard ground under flagged cells, over the `positive` ground inside the assessed cells. |
| `lift` | `positive_area_covered_share / area_share`. **A provisional efficiency measure**: 1.0 is what flagging at random captures. Its definition awaits the partner. |
| `mixed_excluded` | the row again with the `mixed` cells — and the samples lying in them — left out of the ground and the samples. The cells whose fold model trained on part of their ground are the only ones out of fold by majority, not wholly. |
| `n_cells_excluded` | the `mixed` cells left out. |
| `curve` | per model, the captured shares at every 0.5 % of the assessed area, at the budgets and at the threshold, as parallel lists. |
| `area_share` | see the table: flagged over assessed, at each point. |
| `cut_off` | the lowest score flagged at each point. |
| `points_captured` | the share of positive sample points whose cell is flagged. |
| `polygons_touched` | per `label_state`, the share of its records with at least one flagged cell — the one-cell rule of `polygon_pod`, over the records touching an assessed cell. |
| `hazard_area_covered` | per union — `targets` (every record but released land), and each `label_state` — the share of its ground inside the assessed cells that lies under flagged cells. |

Three files beside it hold what these figures are computed from, so they can be recomputed without
refitting: `oof_predictions.parquet` (one row per model and held-out sample: `fold`, `label`,
`label_state`, `kind`, `x`, `y`, `probability`), `oof_surface.parquet` (one row per model and
cell: `rule`, `fold`, `score`) and `hazard_cells.parquet` (which records lie under which cell —
`record` rows; how much ground of each union — `union` rows; and every record touching no cell —
`untouched` rows, `cell_id` -1, so the polygons outside the grid are counted too). Each of them,
and `final_surface.parquet`, has `run_id` as its first column; `predictions.gpkg` carries it in
its layer metadata, not as a column.

**`landrelease audit --config <run.yaml>` recomputes every number in this file** from those three
files and the cell points of `predictions.gpkg`, with code of its own that shares nothing with the
code that wrote them, and exits non-zero on any difference. Counts must match exactly; a float may
differ by at most one unit in the sixth decimal, the precision the file is written to. **It refuses
files of different runs**, naming them: the file names carry no run id, so a stale file from an
earlier run would otherwise sit under the same name. It also checks every heat map below: each
raster's `run_id` tag, and per class raster the pixels of classes 1–4 against the cell counts of the
1, 2, 5 and 10 % budgets.

### Which model a run reports

When a run enables several tabular models, the one it reports is chosen from this file by a rule
fixed on 19 October 2026, before any out-of-fold result existed: **the highest mean of
`positive_area_covered_share` over the four `budget` rows of `table` (1, 2, 5 and 10 %), a tie
broken by the higher `threshold_free.pr_auc`.** A tie is equality of the means computed from the
stored values. No command applies the rule yet; it reads nothing but this file, so anyone holding
the file can apply it again. The out-of-fold files hold every model, but `predictions.gpkg` and
`areal_metrics.json` hold one: the model named by `predict --model`, by default the first enabled.
If the rule chooses another, `predict` is run again with `--model <name>`.

## Repeats — `repeats/<set>/`, written by `landrelease repeat`

A repeat refits the run's own samples under another fold seed and model seed and scores them out of fold; it never
resamples, so the spread over a set's repeats is **seed noise on fixed samples**, not uncertainty about new ground.
Every model runs on one thread. A set's folder holds `repeat_set.json` and one folder per repeat (`seed_<n>`, or
`legacy` when no seed is set).

- **`repeat_set.json`** links the repeats to the run they came from: the base run's `run_id`, the samples' sha256
  (and whether it was unchanged at the end), the config fingerprint, the mode (`seeded`, `legacy`,
  `model_seed_only`), the seeds, the models, the cell-feature cache, each repeat's `run_id` and wall time, and every
  task's exit, wall time and peak memory.
- **Per repeat:** `oof_metrics.json` (the section above, with `models.<name>.params` and `library_versions`),
  `oof_predictions.parquet`, `folds.parquet` (`sample_id`, `group`, `fold`, `label`), `assignment.json`, and:
  - **`fold_balance.json`** — per fold its rows, positives, sites (hazard records with a positive row in the fold)
    and hazard ground held out, each also as a share of the total; ground no sampled record covers is reported once,
    beside the folds;
  - **`sites.parquet`** — per model and scored hazard record (released land is no site): whether it touches the
    assessed area, its positive hazard ground in assessed cells, and per table row (the four budgets, then the
    threshold) its ground under flagged cells and whether a flagged cell reaches it. No record id, no geometry. A
    cell's union ground is shared among the positive records touching it in proportion to their overlap, so the
    sites' ground adds up to `positive_area_covered_share`'s denominator;
  - a **legacy** repeat also writes `oof_surface.parquet`, so that its comparison with the base run can check the
    scores themselves. In that comparison a thread parameter that differs (`n_jobs`, CatBoost's `thread_count`)
    is listed as *set by repeat* and does not fail; every other parameter is compared strictly.

`landrelease repeat-summary` prints, per model, each figure's mean, sd (ddof 1), min and max over a seeded set, with
a legacy set's value beside and a model-seed-only set in its own table; per repeat its cells per out-of-fold rule and
its fold balance; with `--pair`, per-seed differences against the set before, how many seeds share the mean's sign,
the ratio `|mean| / sd` (column `|mean|:sd`), and whether `|mean| > 2 sd` with at least N - 1 seeds of that sign. It
prints no path and no coordinate.

- **`bootstrap.json`** (`--bootstrap <seed>`, beside that repeat) — 1,000 resamples with a fixed seed: of the sites
  for capture and polygon PoD, of the cross-validation groups for PR and ROC AUC; per figure the point estimate (every
  site and group drawn once, which gives the report's value) and the 2.5-97.5 % interval. It does not refit, so it
  understates the uncertainty of a retrained model.
- **`noise_band.json`** (`--noise-band`, in the set's folder) — per model, `class_held_sd`: the sd over the repeats
  of what each Ranking Heatmap class held at the configured `field.limits`. `field-map --noise` reads it. Built for the
  `area_share` rule only. With `--bootstrap <seed>` too, the site bootstrap of that repeat also gives per class the
  2.5-97.5 % interval of what the class held (target ground, every site drawn as in `bootstrap.json`), and the file
  (schema `noise_band/2`) holds per class `class_band` - the wider of twice the sd and the interval's half-width -
  and `band_source`, `seeds` or `sites` (a tie goes to the seeds). Each repeat's `sites.parquet` carries the target
  ground per site for this, at the `field.limits` of its config.

### Baselines — `repeat --baseline <name>`

A baseline set is a seeded repeat set of one baseline instead of the models: the same samples, rows and split per
seed, and the same `oof_metrics.json`, filed under the model name `population_rank` or `random_forest`.
`repeat_set.json` records `baseline`, and `reference` for the population baseline.

- **`population_rank`** fits nothing. A cell's score is its `population` feature. Ties are broken per seed by a
  seeded permutation (`SeedSequence([seed, 1])`), and assessed cells without a value rank last. The score written is
  the rank, from 1 down to 1/n, so every budget flags exactly the seeded top cells.
  - **Threshold row:** there is no probability to threshold, so this row is taken at the random forest's flagged
    count at the threshold. That count comes from the same seed of the `--reference` set, which must have split
    identically and assessed the same cells, or the set is refused. `threshold_row_at` says so.
  - **PoD and FAR:** a sample counts as flagged when its cell is.
  - **PR and ROC AUC:** they take the population at the samples as the score; a tie counts as half in ROC AUC.
  - **`tie_expected_capture`:** per budget, the capture expected over every tie order. A tie straddling the cut is
    credited with the selected share of its cells' ground. It needs no seed.
- **`rf_population`, `rf_population_roads`, `rf_without_population_roads`:** the random forest at its configured
  parameters, on that subset of the set's columns (`feature_spec(columns=...)`, kept in the set's order), scored at
  the threshold. The entry records `columns`. Rows and assessed cells are those of the full set, and the subset's
  model imputes what its columns lack, so its figures are measured on the forest's area.
- **`nearest_positive`** fits nothing. A held-out cell's score is its distance to the nearest positive record of
  the training folds, nearer first; the records are those the fold's positive training rows were drawn from, so no
  record of the held-out fold, or of a group a held-out row belongs to, is used (the run refuses one). The distance
  is to the record's polygon (zero inside), not to its sampled points. Ties are broken per seed as for
  `population_rank`; there is no cut-off in reach. Its threshold row is at the forest's flagged area (`--reference`),
  its AUCs take `1 / (1 + d / 1 km)` at the samples, and it has no tie-expected capture.
  - **What it shows:** how much of the held-out ground lies next to ground already known in the other folds. **What
    it does not show:** later sites often lie next to earlier ones, and clearance is not placed at random, so a high
    figure reflects where clearance went as much as where contamination is.
- **Named forms.** `rank:<feature>:<asc|desc>` ranks the cells by one feature as `population_rank` ranks them by
  population (`asc`: the smallest value first, so `rank:dist_border:asc` is nearest the border first), with the
  same tie-break, the same threshold row at the forest's flagged area (`--reference`) and the same tie-expected
  capture; it is filed as `rank_<feature>_<asc|desc>`. `population_rank` is `rank:population:desc` under its own
  name. `rf_without:<column>[,<column>...]` is the forest on every column but those named, filed as
  `random_forest`. A feature or column the set lacks is refused before the set starts.

`repeat-summary --baseline <set>` prints each baseline's figures over its repeats and, per seed, the baseline minus
the forest of `--set`, by the same paired rule (the forest minus the baseline is the same with the sign turned). For
a rank baseline it also prints the tie-expected capture.

### Record years — `landrelease record-years`

A side table keyed by the record id (`--out`, never over a file; the run's hazard layer is not changed):
`record_year` is the `site_year` of the dated site holding 90 % or more of the record's area (`--min-share`),
measured against each site on its own; when several qualify, the earliest. `record_devices` is that site's
`devices_found`. Otherwise both stay empty. It prints the records with and without a year, per 5-year bin, and the
dated records with zero, one or more, or no devices.

- **The year is the year clearance started**, not the year the ground was found.
- **Zero devices can mean that nothing was recorded**, so a breakdown by devices is a check, not a finding.

### The test by time — `landrelease time-split --cut-year Y`

Training is the positive records dated up to `Y`; the test set is the positive records dated after it. Undated
records and records of state `unknown` are neither, and their ground is taken out of the ranking. The sampler runs
as the run's on the records known at `Y` only, so a negative may fall on a later site. The ranked ground is every
usable cell but those covered by training or excluded records; capture is the share of the test records' ground there
in the top 1, 2, 5 and 10 % of it. Scores: the forest at the run's settings per seed, `forest_static` (without the
NDVI, land-cover and incident-layer columns, listed by name), `nearest_positive` from the training records, `combined`
(the mean of the two ranks), `population_rank` and `chance`. The command fails when a test or undated record enters
the sampling or the distance. It writes `time_split/<set>/` beside `repeats/` and nothing of the run.

The incident layers are the built-in `conflicts`, `aoav_mine` and `aoav_any` and any layer the config names in
`time_split.incident_layers` (a list of its layer names; unset by default, outside the settings fingerprint, a name
that is no layer of the config refused). A layer of recorded incidents that is neither built in nor named there is
treated as static: `forest_static` keeps its columns.

- **What it shows:** whether a ranking made with what was known at `Y` puts later-cleared ground first, and whether
  the forest adds to a distance to the known sites.
- **What it does not show:** the year is the year clearance started, not the year of discovery; later sites often lie
  next to earlier ones and clearance is not placed at random, so `nearest_positive` is a strong baseline for reasons
  that are not contamination alone; the features were measured after the cut year (`forest_static` drops the most
  obvious); open hazards from survey are not in the data, so ground that is contaminated and still unknown is not
  tested.
- **Uncertainty:** the sd over seeds is model noise only (there is one split), not the uncertainty of the comparison.
  For that, a bootstrap over the test sites at seed 42 (overlapping test records form one site; sites without ground
  left are not drawn) gives a 95 % interval for each capture and each paired difference.
- **Breakdowns** by distance to the nearest training record (under 1 km, 1 to 5 km, over 5 km), by year (up to 2019,
  from 2020) and by devices (zero, one or more, not given): zero devices can mean not recorded, so that one is a
  check, not a finding.
- **Negatives** (`--negatives`, this command only): `as-configured` (default), `random` (the whole negative quota
  random) or `far-rings` (hard negatives on the largest configured ring only, `ring_line` mode). The positives are the
  same points and the quota the same number in every variant; the counts by source are printed.
- **Zones and `zoned`:** a cell's zone is its distance to the nearest training record (`--zone-edges`, default under
  1 km, 1 to 5 km, over 5 km); each zone is ranked on its own, at 1, 2, 5 and 10 % of its cells, for the forest,
  `forest_static`, `nearest_positive` and chance, with a bootstrap over the zone's sites for forest minus chance.
  `zoned` ranks the cells within the first edge by distance, then the rest by the forest; the pairs are `zoned` minus
  each of its parts (`combined` is in the table, not in the pairs). What they do not show: a zone's figures say how
  well a score orders the ground at that distance, not how much of a region-wide budget goes there, and `zoned`'s
  edge is chosen after seeing these results, so its pairs on the same run are not an independent test.
- **Pairs of runs with more layers** (`repeat-summary --pair` under block CV, `time-split-pair` for the test by time;
  the latter refuses two sets whose cut year, seeds, negatives, test records or ranked cells differ): they show, seed by
  seed, whether the added layers change the capture on the same samples, folds or test; they do not show that a layer
  caused or marks contamination: a layer dated after a cut year cannot be tested by time, a gain under block CV can come
  from where the layer's features cluster rather than from what caused the contamination, and the context layers are
  a 2026 snapshot, read as unchanged over time.

## Tuning — `tuning/<set>/`, written by `landrelease tune`

The nested search over a few parameters of the random forest and LightGBM (optional `tuning` extra, Optuna). It
measures whether other settings carry over to ground the models never saw; it changes no default. A set sits beside
the repeat sets. The command refuses, before anything is written:
- a model without a search space, or one whose current default lies outside it;
- an outer fold that does not exist;
- a config that declares study areas;
- any outer training set on which the group cap fails: its largest group above `--max-group-share` of its rows
  (default 0.1, the pipeline's). It prints each failing fold with its counts and exits 1.

- **The outer split** holds out whole regions:
  - squares of `--km` kilometres (default 100), anchored at the training rows' lower-left corner;
  - each cross-validation group goes whole to the region holding most of its rows (a tie goes to the lower region);
  - `--n-outer` folds (default 5) of whole regions, in a seeded balanced order (`--outer-seed`, default 42).

  A cell, and a group's hazard ground, follow their group's fold.
- **The inner objective** is the mean capture at the four budgets over a cell sample, not the whole area:
  - **The sample:** every inner cell with hazard ground, plus a seeded background draw of `--background` cells,
    weighted so that the budgets are counted over the whole inner area.
  - **What it equals:** kept whole, the sample gives `positive_area_covered_share` exactly.
  - **What the inner area holds:** the other outer folds' scored cells and their ground, without the ground of the
    held-out fold's groups.
  - **The inner folds** (`--inner`) split the outer training rows, with the block buffer, in a seeded balanced
    order:
    - `blocks` (the default): by cross-validation group, as in cross-validation. The capture is pooled over every
      scored cell.
    - `regions`: by whole regions of the outer split, so the inner test asks the outer one's question, a new region.
      The capture is taken per inner fold over its own cells and averaged over the folds, as the outer score is.
    - An inner fold whose cells hold no hazard ground has no capture. It is left out of the mean and counted.
  - **Inner repeats** (`--inner-repeats N`, default 1): the objective is the mean over N seeded inner assignments,
    the same N for every trial of a study, so the trials stay paired. With 1 it is the single assignment.
- **The ground** is that of the `positive` records when the hazard layer declares label states. Otherwise it is every
  target record's ground (`prepared.json`, `ground_union`).
- **Trial 0** is the current defaults. TPE is seeded per (seed, outer fold, model), the trials run in sequence, and
  the model runs on one thread. `--trials` is the count per study, and `--model-trials lightgbm=80` gives a model
  its own.
- **The outer score:** the defaults and the best trial are each fitted on every outer training row and scored on the
  held-out fold:
  - capture over its own cell sample;
  - PR and ROC AUC;
  - PoD and the false-alarm rate at the threshold. These two are over its sample points, not polygons or area. Both
    false-alarm figures are upper bounds, as everywhere.
- **Pilot** (`--pilot`), with the first (seed, outer fold) only:
  - the defaults are also scored under 10 other sets of N inner assignments (`pilot_spread`), disjoint from the
    objective's and from each other, so each value is one more draw of the objective itself;
  - the sample is compared once per model with the whole inner area (`full_*.json`).

Files:

- **`tuning_set.json`:**
  - the request: seeds, outer folds, models, trials and trials per model, the inner design, the pilot settings and
    the split settings. A rerun with other settings is refused, and a rerun with the same settings keeps finished
    studies. The record does not name the config, so a set prepared from other samples (another run's, or this run's
    before they changed) is refused too, before anything is written. A record without the inner design or the trials per model reads as `blocks` with one count, and one
    without the inner repeats or the group share as 1 and 0.1;
  - `group_cap`: per outer fold its training rows, largest group and share, and the outer fold holding the largest
    group by rows, written by the check before anything runs;
  - whether the set is complete;
  - per task, its exit, wall time and peak memory.
- **`shared/`**, built once by the `prepare` task:
  - `outer_split.parquet`: each group's region and fold;
  - `cells.parquet`: per cell its group, fold, whether any feature has a value, and its hazard ground;
  - `ground.parquet`: the hazard ground per (cell, group);
  - `samples/inner_seed<s>_fold<o>.parquet` and `samples/outer_...`: the drawn cells with their features;
  - `prepared.json`: the samples' sha256 and the counts per fold. It also names the fold holding the largest group,
    by rows and by hazard ground, for the mean without that fold.
- **`results/study_seed<s>_fold<o>_<model>.json`:**
  - the inner design and the inner repeats;
  - every trial's parameters, inner objective, its value per inner assignment, captures, PR AUC, inner folds (the
    fewest of its assignments), inner folds without hazard ground (the most) and seconds;
  - the best trial;
  - `outer`, with the defaults and the best.

  Optuna's journal sits beside it. **`results/full_..._<model>.json`** (pilot) holds the sample's and the whole
  area's objective for the defaults.

`landrelease tune-summary --set <set>` prints:
- the inner design and the inner assignments per trial;
- the group cap, each outer fold's training rows, largest group and share, and the fold holding the largest group;
- per model, the sd of the inner objective across trials, best − trial 0, and seconds per trial;
- per model, the inner folds scored per trial and how many were left out without hazard ground;
- under the pilot, the defaults' spread over the other assignments, and the sample against the whole area;
- the held-out fold, defaults against best;
- per study, each searched parameter whose best value sits on a bound of its space: an integer on it, a float within 1 % of its range (log range when log-scaled). A categorical is never flagged. A flag suggests the range may need widening;
- per study, each searched parameter's value in trial 0 and in the best trial;
- per model, the decision figures: the paired difference tuned − defaults in held-out capture per outer fold, seeds
  averaged first; its mean and sd across folds, the folds sharing its sign, and the rule (|mean| > 2 sd, at least
  N − 1 of N folds sharing the sign, |mean| ≥ 0.01) with its direction; the worst fold; the mean without the fold
  holding the largest group; the capture of defaults and tuned over folds; and the median of the best values (an
  integer rounded, a categorical the most frequent). When the set holds (seed 42, outer fold 0), the figures again
  without that pair;
- the model the inner values choose;
- each task's peak memory, and the `--workers` it allows. Memory is in GB of 10^9 bytes; the machine's is also given
  in GiB.

It prints no path.

### Diagnostics after the search — read-only scripts

Three scripts read a run and a tuning set and print counts, shares and figures only; they write nothing.

- **`scripts/protocols.py`**: the sample rows only, at the current defaults. ROC and PR AUC, accuracy and macro-F1
  at 0.5 and 0.4, and the ROC AUC of all positives against each kind of negative, under three protocols: a random
  75/25 split of the rows (groups ignored), the block cross-validation (a seeded repeat set's
  `oof_predictions.parquet` when its columns fit, else refitted as the repeat fits), and the tuning set's held-out
  region folds. The counts of each negative kind come first.
- **`scripts/transfer_gap.py`**: each stored outer cell sample scored twice (`heldout_refit.py`), by the seed's
  block-CV fold models and by the defaults fitted on the other outer folds. The two scores rank the same cells with
  the same weights, ground and budgets. Per fold: the capture of both, their per-site view (the share of sites with a
  flagged cell, and at random), the cells left unscored, the fold's share of the hazard ground and its ground per area, its groups
  and sites, the random expectation and the highest capture attainable. The held-out score is checked against the
  study record. `--models ...,nearest_positive` scores that baseline on the same cells: under block CV by the
  records of the folds that did not hold a cell's group out, on the held-out region by the outer training records.
- **`scripts/fold_errors.py`**: one outer fold and the group with the most hazard ground. Where the group's ground
  and the fold's other ground fall in the tenths of the held-out ranking, the capture without the group, per feature
  the group's median as a percentile of the other hazard cells and the missing shares, and the shares of the records'
  categorical attributes as category indices (labels and attribute names only with `--show-labels`).
- **`scripts/category_breakdown.py`**: per categorical attribute of the records with at most `--max-categories`
  categories (default 8), per category index: its sites and share of the hazard ground (the union of its records;
  ground under records of two categories counts in both), and per model the block-CV and held-out capture of its
  ground, the share of its sites found and the share found at random. Each seed's stored outer samples are pooled
  as one area, seeds averaged; labels and attribute names only with `--show-labels`. First comes one line set for
  all sites together (`all sites`, share 1): the run's one per-site figure.
- **Sites found at random** (all three cell scripts): a random ranking flags each cell with the budget's chance
  `k / n`, a cell of weight `w` standing for `w` cells, so a site whose cells weigh `m` is found with the chance
  `1 - (1 - k / n)^m`; the line gives the mean over the sites. A repeated library warning (the imputer's all-missing
  column) is printed once per run (`safe_text.warnings_once`).
- **Category ground** (`category_breakdown.py`): each record's ground per cell is computed once
  (`heldout_refit.record_cells`) and gathered per category (`ground_by_category`): one record's area where it is the
  category's only record in the cell, the union of the pieces where there are several. With `--family-map`, the
  hazard family of each record's raw type value (`hazard_family.py`; a CSV the owner fills in, kept with the data)
  is one more attribute, named by the family; an unmapped raw value stops the run (exit 1, its count only).
- **`scripts/record_values.py`**: `states` prints, per raw status of the hazard layer (an index; the label only with
  `--show-labels`), its records' `label_state` and `label_evidence`; `family-template` writes the family map's
  template (every distinct raw type value with its records, a blank family) and prints counts only.
- **`scripts/region_capture.py`**: a run's stored out-of-fold surface (`oof_surface.parquet`; a seeded repeat
  keeps none, a legacy repeat and the run itself do) inside a study region's boundary, no refit. The region is the
  cells whose centre lies inside the boundary; per surface and model, over the region's scored cells as `oof_metrics.json`
  scores the whole run, the capture of the positive ground in the region at the four budgets, the sites found and found at
  random; over several surfaces their mean and sd. **The budgets are shares of the region's scored cells**: the
  figures are not comparable with those of the whole run. The Ranking Heatmap's notes file says the same of every map.

## Heat maps — `heatmap/`, beside `predictions.gpkg`

For each surface — `final`, the models fitted on all samples (`final_surface.parquet`, every enabled
tabular model), and `oof`, the out-of-fold surface above — and each model, two GeoTIFFs on the
prediction grid itself: one pixel per grid cell, its centre on the cell's point in
`predictions.gpkg`, in the same CRS.

| file | content | nodata |
|---|---|---|
| `<surface>_<model>_score.tif` | float32, the cell's score — relative, not a calibrated probability | `-1.0` |
| `<surface>_<model>_class.tif` | uint8, the area-budget class of that surface's own ranking: 1 = top 1 % of area, 2 = 1–2 %, 3 = 2–5 %, 4 = 5–10 %, 5 = the rest | `0` |

Nodata covers ground outside the boundary and a cell with no score; the latter are counted in the
`unscored_cells` tag. The classes are cut at the budget rows' cell counts, so class ≤ *c* is
exactly the flagged set of that budget row. Tags: `run_id`, `settings_fingerprint`, `model`,
`surface`, and on `final` a `caveat`: fitted on all samples, inside known hazards it reflects the
training labels. Each file has a `.qml` of the same name beside it, which QGIS loads as its default
style; class 5 is transparent. A class is a share of area by model rank: low rank is not cleared
ground, and no class is a survey outcome.

## Ranking Heatmap — `field/`, written by `landrelease field-map`

The Ranking Heatmap is for survey team leaders: four priority classes of one model's **final** surface, in plain
language, and a legend that says what each class held in testing. "Ranking Heatmap" is its title since
2026-12-15 (decided with CHM); the command that writes it is still `field-map`, and its options, modules and file
names keep their names. Every word comes from `src/landrelease/field/labels.csv`, which a plain-language check
holds to its rules (`field_text.py`).

- **Classes.** Rule A (`field.rule: area_share`, the default): the top 2 %, 2-5 % and 5-10 % of the assessed
  area, then the rest. Rule B (`hazard_share`): each edge is the first 0.5 % step of the coverage curve that held
  half, three quarters and nine tenths of the known hazard ground in testing, capped by `field.max_limits`; below
  `field.min_sites` known hazard sites it falls back to A. Cells with no score are class 0, "No map data", drawn
  as a hatch.
- **Numbers.** Read from `oof_metrics.json` for the model, never typed in: a class's area share is its edges'
  difference; its km² the cells at those edges times one cell's area (`flagged_area_km2 / n_flagged` of a budget
  row), shown to two significant figures; what it **held** is the difference of `curve.hazard_area_covered.targets`
  at its edges (out-of-fold, so an estimate for ground like the known hazards, not a guarantee). The legend's
  "does not mean safe" line carries the lowest class's share; when that share is exactly 0 the line carries no
  number and says that testing used known hazards only, since "none" would read as reassurance.
- **Words.** A share is never printed as a percentage on the map: it goes to the nearest word of a ladder (ties to
  the lower word, 0 is "none", 1 is "all", below 0.05 on the fine ladder "less than a tenth") chosen by the class's band, twice the sd of its share across the noise
  repeats (`noise_band.json`), or the wider of that and the site bootstrap's half-width where the file holds it. The
  legend's small print names what set the bands: the hazards on record (every class by the sites), rebuilding the
  model (every class by the seeds), or both. Without a band file the command refuses, unless `--no-noise-band` is
  given: then every class uses the coarsest ladder and the legend's small print says the spread between runs was not
  measured. Below `field.min_sites` the sentences
  carrying a number of testing are left out and the legend says too few hazards are known.
- **What travels with it.** `run_id`, the model, the rule, the label policy (`positive_label_states`) and the
  `hazard_filter` are in the lookup table, the GeoPackage metadata, each PDF's metadata and the sidecar
  `priority_<model>_notes.txt`, read from the evaluation artefact; the final surface's caveat is in the lookup. The
  face's small print keeps only the run, the date, the model and the rule line. The classes rank ground for
  non-technical survey: no class cancels or releases land.
- **Files.** `priority_<model>.tif` with `priority_<model>.qml`; `priority_<model>.gpkg` (layers
  `priority_classes`, `no_map_data`, `lookup`) with `priority_classes.qml`, `no_map_data.qml` and `boundary.qml`;
  `priority_<model>_classes.geojson`, the class polygons in EPSG:4326, with `priority_<model>_classes.qml`, which
  QGIS loads with it by itself; `priority_<model>_lookup.csv`; `legend_<model>.pdf`, `map_<model>.pdf`; and
  `priority_<model>_notes.txt`, which names the GeoJSON. The GeoJSON is always written: the class polygons
  reprojected, repaired, snapped to 1e-6 degrees (about 0.1 m), repaired again, written with 6 decimals, then
  read back and checked before any other file is written.
- **Valid layers.** The class polygons are unions of grid cells: rings that touch at a cell corner are invalid in
  the run's CRS, and corners that lie on a neighbour's edge only to the last bit cross once reprojected. Every
  vector layer `field-map` writes is repaired (`shapely.make_valid`, method `structure`) and checked valid as
  written. A repair may move a class area by at most 1 m² per km² of the class; beyond that the command fails
  with the class and the change, and writes no layer. The GeoJSON's snap to 1e-6 degrees moves each vertex by
  at most 0.08 m, so its area change is held to the class's perimeter times 0.08 m on top (a snap moves
  vertices and drops no polygon; every step that could drop one is a repair, held to 1 m² per km²). Areas are
  measured in the run's projected CRS, the GeoJSON's after reprojecting it back.
- **The page.** `map_<model>.pdf` shows the whole area on one A3 page in the run's projected CRS: the classes, the
  hatch, the boundary, the base layers of `field.base_layers` (roads and rivers by default) with a legend naming
  them, the largest named features of each `field.place_labels` layer (names read from its `name_field` at run
  time, ranked by `size_field` largest first, or smallest first with `size_order: smallest_first`, or by area or
  length; `count` per layer; a name overlapping one already drawn is left out), a scale bar, a north arrow to grid
  north on the map, and latitude and longitude ticks along the frame. Rivers are drawn thin above the classes,
  roads above them; base lines outside the boundary are faint and cut at the frame; `field.base_filter` keeps only
  named classes of a column of a base layer (off by default). Under the title it says "Latest hazard data:
  {date}. Later changes are not shown." and the area's name: no run records the cut-off of the hazard records
  (the hazard layer carries a date per record, not the date of the export), so `field-map` requires
  `--records-up-to YYYY-MM-DD`, which the notes file calls the date the records were last received, the export
  date at source to be confirmed; it takes `--area-name`; without a name the face leaves a blank.
  `field.sources` (`face`, one line; `notes`, a list of lines) puts a sources line at the page's foot and a
  sources block into the notes file; `--hazard-source` (one line) adds one hazard line to both. The face puts
  "Sources:" before the configured `face` text itself, so that text does not start with the word. No line names
  who made the map.
  Roads are drawn thin and light, below the three priority classes and above the lower-priority fill and the
  rivers, so no cell of classes 1 to 3 is covered by a line. Every place of a label layer inside the map's frame
  (the boundary's bounding box with its margin) is a candidate, also one outside the boundary. A place name goes
  on the first side of its dot that keeps it inside the map frame and off the north arrow; a name with no such
  side, or overlapping a name already drawn, is left out, and `field-map` logs how many names it drew and left out.
  `--boundary-source` (one line) names the boundary's source and its attribution requirement in the notes file
  only; without it the notes say "(not given)".
- **Options, each off by default** (`field_overlays.py`). With every option off, every file is as without them.
  An option never changes a class, the class raster, the class polygons, the lookup or a number of the legend:
  the classes and every number come first, and the overlays are drawn above the classes and written as layers of
  their own.
  - `--later-test SET`, the folder of one `time-split` set: one line under the "does not mean safe" line. It
    names the set's cut year and gives the share of the later hazard ground in the lowest class. The shares per
    class come from the forest's mean capture over the set's seeds at the map's class edges. Class 1 is the
    capture at the first edge, the middle classes are differences, and the last is one minus the capture at the
    last edge.
    - The share is worded by the legend's rule. The band is the half-width of the set's own bootstrap interval of
      the capture at the last edge; without one, the coarsest ladder is used.
    - The notes file gives the set, cut year, seeds, negatives, the four shares, the interval and that the class
      sentences are from the first test.
    - A set is refused when it measures another model, has no budget at a class edge, has more ranked cells than
      the run assesses, or has another label policy. A set records its count of ranked cells, not its grid. Its
      budgets are shares of those cells, which leave out the ground under records known at the cut, so its shares
      are near the map's classes, not equal to them.
  - `--hazard-on-record`: every cell whose square overlaps the target ground (every record but released land, as
    the legend's numbers count it) is drawn over the classes in a colour of its own. Its legend row gives no area: the
    cells are whole cells that touch a record, so they cover several times the recorded ground. The notes file
    gives the cells per class, says they are whole cells that touch a record, and says that the class areas
    include this ground.
  - `--distant-km KM`: every cell whose centre lies more than `KM` from the target ground (zero inside a record)
    is drawn as sparse small dark-grey dots, which leave the class colour, the lines and the names readable where
    most of the sheet carries them. Its legend row says
    the map has not been tested there. The notes give its cells per class and its share of the area, and say that
    the zones of the test by time measure to the records known at a cut year, the map to every record. A distance
    below half a cell's diagonal is refused, since a cell over target ground could then be in both overlays.
  - Each overlay is a layer of `priority_<model>.gpkg` (`hazard_on_record`, `distant_ground`) and a GeoJSON
    `priority_<model>_<layer>.geojson` in EPSG:4326, with `<layer>.qml` and `priority_<model>_<layer>.qml`.
  - Every fixed line of the legend, the later test's line among them, is wrapped to a measured width in its own
    weight (bold for the "does not mean safe" line), so each row fills before it wraps. A single word is never
    left on a last row while the row above can give it its last word and keep three. The class sentences and the
    small print keep their own wraps.
  - With an option on and no cell without data, the legend leaves out the "No map data" row; the lookup keeps it.
  - With an option on, the legend is drawn at both page sizes before anything is written. Options whose rows
    would run into the small print are refused; an overlap is never drawn.
  - `--out-dir` writes into a new folder instead of `paths.field_map` and refuses one that exists, so a map is
    never written over another. `--summary-only` adds the options' counts.

## The upper bound

**Both false-alarm figures — `far_rate` and `far_per_km2` — are an upper bound.**

Negative labels are not ground truth. Ground outside a recorded hazard polygon may be uncharted
contamination rather than clear land, so a counted false alarm may be a true detection nobody has
surveyed yet. Any comparison between two runs has to be read with this in mind.

For the same reason there is **no confidence interval on `far_per_km2`**. The interval a
detector-trial reader would expect is a Poisson one, which assumes independent discrete alarms in
a test lane. Contiguous cells of a smooth probability surface are not independent events —
neighbouring cells share features and are spatially correlated, which is why the cross-validation
is spatially blocked in the first place. A Poisson interval over them would look precise and be
wrong. PoD does get an interval: it is a binomial count over targets, which is what the method
assumes.

## Feature rankings

Both rankings are **ordered lists** of `{"feature", "value"}`, not objects — the order is part of
the statement, and a JSON object's key order is not guaranteed by anything. A value that could not
be computed is `null` with a `non_finite` note beside it: an infinite VIF means a column is
perfectly collinear with the others, which is a finding, not a missing number.

The permutation block records how it was produced, because an importance number without its
scorer invites the reader to assume the wrong one:

| field | meaning |
|---|---|
| `scorer` | the metric that was watched while a column was shuffled, e.g. `roc_auc`. |
| `threshold_free` / `threshold` | whether that scorer depends on the operating point. ROC-AUC does not, and records `threshold: null` rather than claiming one. |
| `n_repeats`, `seed` | shuffles per column, and the random seed. |
| `computed_on` | which rows, in words — the held-out half of each cross-validation fold, or a single blocked holdout. Importances measured on training rows would measure memorisation instead. |
| `units` | what the value is: the mean drop in the scorer when the column is shuffled. |

**Labels of the layers a config adds.** A column the code knows has its plain-language label in
`explain.LABELS`. A layer declared only in a config gives `dist_<name>`, labelled by the config's own section
`feature_labels: {<layer name>: <label>}` (one line, at most 200 characters), or else "distance to the nearest
feature of layer <name>"; `landrelease check` warns once about the layers without one. The section cannot relabel a
column the code knows. A label is text only: it is no part of `features`, so the feature spec, the samples, the folds,
the cell-feature cache key and every figure are the same with and without it. `scripts/importance_report.py` uses
these labels with `--config` (without it, a column the code cannot label is refused); `scripts/explain_cells.py`
always does.

## Per-cell path contributions

`scripts/explain_cells.py` explains the score `predictions.gpkg` maps, for the cells inside an area
budget, ranked as the heat maps rank them. The method is **path contributions** of the random forest.
For each tree, the positive-class share at the root is the tree's bias. Each split on a cell's decision
path credits the change in the positive share, from parent to child, to the feature the parent splits
on. The forest's values are the means over its trees, so **bias + the sum of a cell's contributions is
its score**. The script refuses unless that sum, and the recomputed score, equal the mapped `risk` to
1e-12 for every explained cell.

Contributions are summed back to the input feature: a categorical's one-hot columns to the categorical.
Two groups of correlated features are reported as groups: `group_ndvi2020` (the three NDVI 2020
percentiles) and `group_services` (the distances to education, health and financial services).

**The reference: the country average.** The bias is the training balance (about 0.5 with balanced
samples), far above most mapped scores, so against the bias most flagged cells would be explained by
features that lower their score. The script therefore draws 100,000 assessed cells at random
(`project.seed`; every assessed cell if there are fewer), explains them with the budget's cells under the
same 1e-12 check, and subtracts each feature's or group's mean contribution over that sample from every
explained cell's. A cell's re-referenced contributions sum exactly to **its score minus the sample's mean
score**, stated in every output as the reference score of "the country average". The sample's mean score
estimates the country's mean score; it is not computed over every cell.

`explanations_<config>.gpkg`, one point per explained cell:

| field | meaning |
|---|---|
| `cell_id`, `risk` | the cell and its mapped score, as in `predictions.gpkg` |
| `budget_rank` | 1 for the highest score; ties by cell id |
| `budget_class` | 1–4: inside the 1, 2, 5 or 10 % budget, equal to the heat map's class |
| `bias` | the forest's mean root share, the same for every cell |
| `reference_score` | the reference cells' mean score: the country average, the same for every cell |
| `raise1`–`raise3`, `raise1_contribution`–`raise3_contribution` | up to three features or groups with a positive contribution against the reference, largest first (ties by name); empty where fewer raise the score |
| `lower1`, `lower1_contribution` | the feature or group with the most negative contribution against the reference, named only if that contribution is at most −0.001; empty otherwise |
| `<slot>_contribution_vs_bias` | the same factor's contribution against the bias, for traceability: it equals the slot's contribution plus that feature's mean over the reference cells |
| `sentence` | the rank, the budget, the heat-map class as the legend names it ("5-10 %"), the reference score, the raising factors first, then the lowering one, or "no factor lowers it notably" |

**The lowering minimum.** A lowering factor is named only when its contribution against the reference is
at least 0.001 in size (0.1 points of score). Below that the value is noise: a feature that contributes
nothing to a cell but a little on average elsewhere gets a tiny negative value after re-referencing, and
naming it would mislead. Raising factors need only a positive contribution.

No feature value is written. The layer metadata and `explanations_<config>.json` carry the run id, the
model, the budget, the method, the reference and the limits below. The JSON also carries `reference`
(definition, score, number of cells, seed, and per feature or group the mean contribution over the
reference cells), `ranking` (per feature or group, the mean absolute contribution over the explained
cells against the reference) and `ranking_vs_bias` (the same against the bias).

**Limits.** Path contributions are not Shapley values, and they are known to over-credit features split
near the leaves. They explain the model's score, not causes on the ground. Correlated features share
credit, so they are read as groups. A missing value the model imputed is credited to its feature. The
score is a contamination probability from a model: decision support, not survey evidence. A cell outside
the budget is not cleared, and low risk is not cleared.

## References

- Cirillo, Solmaz, Peng, Bizer, Jebens (2024). *Desk-AId: Humanitarian Aid Landmine Desk
  Assessment with Geospatial Data.* arXiv:2405.09444.
- CWA 14747:2003, *Humanitarian Mine Action — Test and Evaluation — Metal Detectors*, §8.5
  (detection reliability tests); adopted by IMAS as Test and Evaluation Protocol 07.05.
- IMAS 07.11, *Land Release* — the cancelled / reduced / cleared distinction.

# Reading the check report

`landrelease check --config <run.yaml> --json report.json` writes this file. It is the
machine-readable form of what `check` prints, and it is the interface the dashboard reads: the
interface renders these findings rather than re-deriving them, so anything shown to an analyst
is something the pipeline computed and recorded.

`check` **observes**. It does not change what a run does, and no finding here alters the
outcome of `sample`, `features`, `train` or `predict`.

## The envelope

| field | meaning |
|---|---|
| `schema_version` | The shape of this file — currently `landrelease/check-report/1`. See *Versioning*, below. |
| `ok` | `true` when nothing found would stop a run. **Only an `error` makes this `false`**; warnings never do. |
| `counts` | How many findings of each level: `error`, `warn`, `info`. |
| `findings` | The findings themselves, in the order the checks ran. |

The command's **exit code follows `ok`**: 0 when ready, 1 when not. It can gate a script.

## A finding

| field | meaning |
|---|---|
| `level` | `error`, `warn` or `info`. See below. |
| `scope` | What the finding is about: a layer name (`hazards`, `roads`, `elevation`), or one of `config`, `sampling`, `evaluation`, `labels`. |
| `message` | The observation, in plain language. |
| `fix` | The action, when there is one worth naming. **Absent when there is none** — the key is omitted rather than set to `null`, so a consumer can test for the key. |

`fix` is a separate field on purpose. The action and the observation are rendered differently,
and a consumer that has to pull one out of the other with a regular expression will eventually
pull out the wrong half.

### Levels

| level | means | gates a run |
|---|---|---|
| `error` | The run will fail, or succeed on data that cannot mean what it appears to — a hazard layer that does not intersect the boundary, for instance. | **yes** |
| `warn` | The run will complete, degraded in a way worth knowing about. | no |
| `info` | A fact needed to interpret the result. | no |

**A recommendation is never an error.** Block-size advice, label-state observations and
duplicate counts are findings a person weighs; none of them stops a run.

## Two rules you need to read the findings

### Duplicate hazards: one metre

Hazard spacing is measured between polygon **centroids**, and centroids that agree to within
**one metre** are treated as the same place. Exact equality would miss a re-digitised copy
sitting a few decimetres away; a looser tolerance would merge genuine neighbours in a dense
corpus.

This matters because duplicate records sit at distance zero from each other, and enough of them
drag the spacing statistics to the floor — which would recommend a block size far smaller than
the data supports. Spacing is therefore reported over **distinct locations**, and the number of
polygons sharing a centroid is reported separately. Removing duplicates is not `check`'s job.

### The block-size recommendation is a proxy

`check` recommends an `evaluation.block_size_m` as

```
max(500, ceil(p90_nearest_neighbour_distance / 500) * 500)
```

At the 90th percentile a block holds a hazard together with its nearest neighbour for nine
records in ten, which is what keeps correlated neighbours from straddling a cross-validation
fold. The rounding is because the number goes into a config and gets defended to a partner.

**Read it as a starting point.** Nearest-neighbour distance is a proxy for label clustering, not
a measurement of spatial autocorrelation; the appropriate basis is the autocorrelation range of
the features themselves (Roberts et al. 2017). The finding says so wherever the number appears,
and anyone quoting the recommendation as an autocorrelation range is quoting it wrongly.

The finding also states how many blocks the recommendation would yield against the configured
`evaluation.n_splits`. A recommendation that leaves fewer blocks than folds is a real tension,
and it is shown rather than smoothed away.

## Versioning

`schema_version` changes **only when a consumer would have to change to keep reading the file**.
Adding a key does not change it: a reader that ignores keys it does not know keeps working.

**A consumer that does not recognise the version should refuse the file and say so**, rather
than guess at its shape. The findings are advisory, so refusing to read them is safe; misreading
them is not.

## References

- Roberts, Bahn, Ciuti, Boyce, Elith, Guillera-Arroita, Hauenstein, Lahoz-Monfort, Schröder,
  Thuiller, Warton, Wintle, Hartig, Dormann (2017). *Cross-validation strategies for data with
  temporal, spatial, hierarchical, or phylogenetic structure.* Ecography 40(8), 913–929.

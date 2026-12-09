# NE-SPEC-005: The session object as orchestrator and results store

- Status: Draft, the design note for [ADR-0010](../decisions/ADR-0010-session-object-orchestrator.md)
- Date: 2026-12-09
- Implemented by: M3-02 to M3-06 (coordinator, records, object methods, reporting, removals)

This note fixes the record schema, the staleness rule, the store, the format shared
with `validateNE` run folders, the fate of every class method, and the reporting
names. It changes no numerics: every number still comes from `embedding.*`,
`metrics.evaluate` and the `execution` scheduler.

## 1. Target: a typical run

```matlab
ne  = NeuralEmbedding(D, struct('binWidthMs', 20));        % 1  data + default options
cv  = ne.crossValidate(["PCA" "FA" "GPFA"], 1:12, ...      % 2  stores a "cv" record
        struct('foldMode', "random", 'seed', 1));
fit = ne.fit("GPFA", cv);                                  % 3  "model" + "quality" + "cvGate" records
m   = ne.metrics(["tangling" "trajectoryLength"], fit);               % 4  one "metric" record per metric
reporting.plot(ne);                                        % 5  reads records, never refits
```

`ne.Results` is a table of every stored record, with a `status` column (section 3).
An object array runs the same calls through `validateNE` and `attachRun` (section 6).

## 2. Record schema

Every result the object stores, and every result a `validateNE` job writes, is one
record: a scalar struct built by one function, `execution.record`.

| Field | Content |
|---|---|
| `schemaVersion` | 1 |
| `id` | `performance.hash` of `kind`, `inputs`, `optionsHash`, `parents`, `seed` and `source.revision`. Deterministic: rerunning the same thing on the same data gives the same id |
| `kind` | `"cv"`, `"model"`, `"quality"`, `"cvGate"`, `"metric"` |
| `animal`, `session`, `area` | identity of the population |
| `inputs` | data fingerprints: the `extract.signature` population (ordered unit, trial and group ids, `binWidthMs`, `countsHash`, `timeHash`), plus `eventsHash` and `metadataHash` for records that read events or trial metadata (metrics) |
| `selection` | the explicit sample: conditions, time window or epoch, trial ids. Never a display mask |
| `options` | the fully resolved options (`embedding.options`, its `"cv"` section, metric options) |
| `optionsHash` | hash of `options` |
| `parents` | ids of the records this one used: a model's selecting `cv` record, a metric's `model` record |
| `seed` | the seed passed to the computation |
| `source` | `sourceRevision` and the source-manifest hash (`execution.source`) |
| `environment` | MATLAB release and platform |
| `createdUTC` | creation time (excluded from `id`) |
| `origin` | `"computed"`, `"imported"` (a model given to `attachModel`) or `"run:<runId>"` (attached from a `validateNE` run) |
| `payload` | the unchanged result: the `embedding.crossValidate` output, the schema-2 model, the `embedding.fitQuality` record, the `embedding.cvGate` result or the `metrics.evaluate` result |

A record is never edited after `execution.record` returns it. There is no `status`
field inside a record.

## 3. Staleness: computed on read, never stored

Today `invalidateDerivedState` writes `status = "stale"` into stored metric and CV
entries. That edits frozen results and covers only the setters that remember to call
it (GAP-07). It is replaced by a rule evaluated when records are read:

- **current**: recomputing each `inputs` fingerprint from the object now gives the
  same value, at the record's own `binWidthMs` and `selection`, and every parent is
  current;
- **stale**: a fingerprint differs (raw counts, times, ids, area labels, events or
  metadata changed), or a parent is stale;
- **unverifiable**: the record was made under another MATLAB release or platform,
  where the hashes are not comparable (`extract.signature` hashes are
  release-specific). It is shown, not trusted, until recomputed.

Consequences:

- Every way of changing the data is covered, including public properties without
  setters, because the rule reads the data, not the setters.
- Changing display state (masks, smoothing kernels, colours, the displayed model)
  never makes a record stale, because display state never enters a fingerprint
  (ADR-0010 rule 1).
- Changing options does not make a record stale. A record states the options it was
  computed with; a call with other options makes another record. Queries filter by
  options when needed.
- Fingerprints are cached per area and bin width inside the object and dropped when
  the raw data change, so reading `Results` does not rehash the counts each time.

## 4. Store

- Private `Records_` (cell, append-only). Public dependent `Results`: a table with
  `id`, `kind`, `area`, `method`, `dimension`, `origin`, `createdUTC`, `parents` and
  `status`.
- `ne.record(id)` returns one record. `ne.records(Kind=..., Area=..., Method=...,
  Status="current")` returns a filtered cell array.
- Adding a record whose `id` is already stored does nothing, so recomputing and
  reattaching are idempotent.
- `ne.removeRecords(ids)` is the only way to drop records; it never edits one.
- Save and load: records are plain structs, saved verbatim with the object.
  `loadobj` never recomputes anything; status is evaluated on the next read.

## 5. Display

Display reads, never computes. Each area has an **active model** pointer, a record
id, set by `ne.fit` or explicitly by `ne.use(id)`. `E`, `W`, `Winv`, `VarExplained`
and the plots (`plot3`, `peth`, `animate3`, `plotEventDensity`, `plotDims`) use the
active model through frozen inference (`embedding.infer`) on the selected trials.
Masks and smoothing kernels choose what is drawn, not what is fitted, scored or
measured.

## 6. Collections and run folders

- `NE.crossValidate(...)` on an array calls `validateNE(NE, cfg, outDir)` (`outDir`
  is a required name-value argument for arrays) and then `attachRun(NE, run)`.
- A `validateNE` job writes records, not a bespoke struct: `run.results{s,a}` is a
  cell array of the records that job produced (`cv`, and `model`, `quality`,
  `cvGate` when a final fit is requested). The job artifact on disk holds the same
  records. `run.validation` (the outer-fold table) and the manifest stay.
- `attachRun` checks every record's `inputs` against its target object before
  changing any object, then appends the records with `origin = "run:<runId>"`.
  The in-class `attachValidation`/`ValidationHistory_` path disappears.
- Old run folders (schema before this change) are read by the legacy release only;
  there is no compatibility reader.

## 7. Class methods

| Today | After M3 | Why |
|---|---|---|
| constructor `NeuralEmbedding(D, opts)` | kept; `opts` also sets `Options` and `Execution` | one entry point |
| `findEmbedding(type)` | becomes `fit(method, dimOrCv, ...)`: fits through `embedding.fitWithQuality` on `extract.fromNE` values, stores `model`, `quality` and, when given a `cv` record, `cvGate`; sets the active model | rule 1: today it fits the masked, preprocessed display data |
| `validateEmbedding` | removed; replaced by `crossValidate` | duplicate route into the worker engine |
| — | new `crossValidate(methods, dims, cvOpts)`: scalar calls `embedding.crossValidate` on extracted values; arrays go through `validateNE` | section 6 |
| `fitQuality` | kept as `quality(modelId)`; stores a `quality` record | same computation, frozen result |
| `computeMetrics`, `metricInput` | become `metrics(names, modelId, selection)`; explicit selection replaces the masks `metricInput` reads today | rule 1 |
| `attachModel` | kept; stores a `model` record with `origin = "imported"` | importing an external fit is legitimate |
| `fromSessionFit` | kept; builds an object and its records from a `validateNE` session | |
| `attachValidation`, `validationFor`, `plotValidation` | removed; `attachRun`, `records`, `reporting.plot` | replaced by the store |
| `ValidationResults`, `ModelProvenance`, `MetricResults`, `Model` | removed; `Results`, `records`, `record` | replaced by the store |
| `invalidateDerivedState` | removed | section 3 |
| plotting methods | kept; read the active model | display |
| public preprocessing properties `binwidth`, `useSqrt`, `zscore`, `FRateLim`, `acceptanceRatio`, `FitOptions`, `NumPC`, `useGpu`, `useParallel` | replaced by `Options` (an `embedding.options` struct, with the `"cv"` section) and `Execution` (`execution.options`) | rule 3: one vocabulary |
| `VarExp`, `mcca_k`, `appendM`, `baseline_idx`, `signal_idx`, `M`, static `explainedVar` | removed if the M3-07 Dependency Analyzer run confirms no caller (none in the tracked code today) | legacy metrics and retired multiset paths |

The class keeps no numerics beyond display: display smoothing, frozen inference for
drawing and event-density estimation. Anything that produces a record runs outside
the class.

## 8. Reporting

- `reporting.summarize`, `reporting.plot` and `reporting.export` become the
  implementations: the bodies of `summarizeEmbeddingValidation`,
  `plotEmbeddingValidation` and `exportEmbeddingValidation` move into them and the
  long names are deleted (one rename, no aliases).
- They accept a record, a cell array of records, an object or object array (current
  records only, unless `IncludeStale=true`), a `validateNE` run struct or a run
  folder.
- `plotCVQuality`, `plotFitQuality`, `fitQualityTable` and `plotQualityCohort` take
  records too. No reporting function fits, infers or scores.

## 9. Order of work and tests

| Task | Delivers | Tests |
|---|---|---|
| M3-03 | `execution.record`; record ids; the staleness rule as an object method | id determinism; a record is unchanged after any object call; a change of counts, ids, events or metadata makes exactly the dependent records stale; parent propagation; release mismatch gives `unverifiable` |
| M3-02 | `validateNE` jobs write records; epochs and task structure as engines | `validateNE` regression identical in its numeric payloads; epoch and task-structure tests |
| M3-04 | `crossValidate`, `fit`, `quality`, `metrics`, `Options`, active model | results equal the headless calls on `extract.fromNE` values; changing masks, kernels or the active model changes no record and no new result; save and load keep every record and its status |
| M3-05 | reporting on records | the existing report and gramm export tests, fed from records |
| M3-06 | removals listed in section 7 | CHANGELOG entries; `custom/` calls listed |

`tests/regression/regressionCases.m` keeps comparing numeric payloads. Its
`validateNE` case reads them from the new record cells, so the baseline does not
change.

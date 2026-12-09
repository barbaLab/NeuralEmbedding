# ADR-0010: The session object runs the pipeline and keeps its results

- Status: Proposed (agreed in principle on 2026-12-09; acceptance follows the design note)
- Date: 2026-12-09
- Owner: repository owner
- Supersedes: on acceptance, in part [ADR-0004](ADR-0004-session-array-validation.md) (public entry points and reporting names) and [ADR-0003](ADR-0003-model-attachment-and-validation-state.md) (where CV history is kept)

## Context

After [ADR-0008](ADR-0008-one-cv-engine-one-prediction-path.md) the headless
API is small: `embedding.crossValidate`, `fit`, `infer`, `predictUnits`,
`scoreTrials`, `fitQuality`, `metrics.evaluate`, and `validateNE` for
collections. A typical run still has the user carry counts, options, CV tables,
models, quality records and reports between calls. The `NeuralEmbedding` object
already holds one session's data and interactive state, but it is a side path:
it can import a fit (`attachRun`, `fromSessionFit`) and plot, not run the
analysis.

## Proposal

The `NeuralEmbedding` object becomes the place where one session's analysis is
run and where its results are kept in the live MATLAB session. The rules:

1. **Live object state never reaches the computation.** Each run extracts value
   data through `extract.fromNE` and calls the headless functions. Display masks,
   smoothing for plots and stored fits never select the sample.
2. **Results are frozen records.** Each run adds an immutable record (CV table,
   selected model, fit quality, metrics, report tables) with provenance: data
   fingerprint, resolved options, source revision, seed and time. A record
   becomes stale when the data or the options it depends on change; it is never
   recomputed or edited in place.
3. **One options vocabulary.** The object takes the same `embedding.options`
   (and `execution.options`) structures as the headless API, with no parallel
   property set.
4. **Arrays delegate.** An array of objects calls `validateNE` and `attachRun`;
   there is no second collection workflow inside the class.
5. **No numerics in the class.** The class orchestrates, stores and reports.
   Fitting, scoring and selection stay in `+embedding`, `+metrics` and
   `+execution`.

Reporting functions (`+reporting`) read records, from an object or from a run
folder, and never refit.

## Design

The design note is [NE-SPEC-005](../specs/NE-SPEC-005.md). Its answers to the
questions this record left open:

- **Records:** one schema for every stored result (`cv`, `model`, `quality`,
  `cvGate`, `metric`), built by `execution.record`, with a deterministic id
  (hash of kind, input fingerprints, options, parents, seed and source revision).
- **Staleness:** computed when records are read, never written into them. A
  record is stale when a data fingerprint it lists (counts, times, ids, events,
  metadata) no longer matches the object, or a parent is stale. Records made
  under another MATLAB release are "unverifiable". This replaces
  `invalidateDerivedState` and closes GAP-07 for the class.
- **Store:** append-only, idempotent by id, saved verbatim; `loadobj` never
  recomputes.
- **Run folders:** `validateNE` jobs write the same records; `attachRun` appends
  them after checking their fingerprints. `attachValidation` and the in-class CV
  history are removed.
- **Class methods:** `crossValidate`, `fit`, `quality` and `metrics` replace
  `validateEmbedding`, `findEmbedding`, `fitQuality` and `computeMetrics`. Metrics
  take an explicit selection instead of reading display masks. Preprocessing
  properties are replaced by one `Options` struct.
- **Reporting:** `reporting.summarize`, `plot` and `export` become the
  implementations and the long names are deleted, once, in M3-05.

## Alternatives

- Keep the object as an optional viewer of headless results (status quo):
  results stay scattered across workspace variables.
- Move the computation into the class: rejected; it couples numerics to mutable
  handle state and to the interactive class file.

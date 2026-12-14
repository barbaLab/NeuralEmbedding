# Session-array validation contract

[Architecture](../architecture/session-arrays.md) · [Examples](../../examples/ne_array_workflow.m) · [Decision](../decisions/ADR-0004-session-array-validation.md)

Source help and [`execution.config`](../../+execution/config.m) own exact defaults
and option validation. The default backend supports PCA, FA and GPFA; the
coordinator's extension boundary is a named worker callback.

| Entry point | Inputs, outputs and effects |
|---|---|
| `extract.fromNE(NE, options)` | Scalar/array of handles or cells of scalar handles. Returns a column struct array in linear input order. Reads all raw units/trials unless explicitly filtered by `animals`/`conditions`. `binWidthMs=[]` retains raw sampling; `window=[]` keeps full trials. Does not read display masks, stored models or display caches. |
| `validateNE(NE, cfg, outDir)` | Handles or normalized session structs. Resolves configuration, records selection, plans and executes jobs. Returns the normal `run` with full records and execution manifest. Does not modify the source objects. |
| `attachRun(NE, run)` | Explicitly appends compatible CV history to a handle array. Returns the same array and an attachment audit. Checks every available CV record before modifying any object; duplicate attachment is idempotent. Does not attach a descriptive model. |
| `reporting.summarize(input, ...)` | Concise alias of `summarizeEmbeddingValidation`; reads a run, complete CV, object array or report. |
| `reporting.plot(report, ...)` | Concise alias of `plotEmbeddingValidation`; requires gramm. |
| `reporting.export(report, figures, folder, ...)` | Concise alias of `exportEmbeddingValidation`; saves source tables, metadata and requested graphics into a new/empty folder. |

## Data and selection

Counts are cells of units × bins nonnegative integer matrices. Time is seconds;
bin width is milliseconds. Session structs carry `animal`, `session`, `phase`,
`counts`, `time`, `binWidthMs`, ordered `unitIds`, per-unit `area`, `trialIds`,
`groupIds`, and optional `conditions`. The generic validator accepts arbitrary
phase/area labels; interpreting session names as phases belongs to a study adapter.

`extract.fromNE` sums adjacent raw samples. Window selection is `[start,end)` on
their stored timestamps; output timestamps are within-bin sample means, matching
the stored object timestamps. Full trials can differ in length. Trailing
incomplete output bins are discarded and counted; an explicit window must contain
whole output bins. Raw times must be uniform and consistent across a session.

Normalized struct inputs already carry their selected time grid: set
`cfg.window=[]`. No second crop/rebin is performed. Existing group/trial/unit labels
retain order. Generated row IDs and reader flags remain labelled provenance;
neither establishes physical trial identity, chronology or tracking.

`conditions`, `matchUnits`, `matchTrialCounts` and `maxTrials` explicitly determine
selection. The generic defaults do not match units or trials. Sampling uses a local
seeded stream, preserves original order and writes original/selected identities
to `selectionAudit`. Do not interpret an equal trial count as equal outcome mix.

## Splits and provenance

Set `foldMode='random'` or `'blocked'`, or supply a split record for every selected
session. `cfg.splits` is a struct array keyed by `animal` and `session`. Optional
`trialIds` maps `trialKeys` and/or `outerFoldId` into the selected source order.
Absent `trialIds` means those arrays already use the selected session order.
Duplicate/unmatched keys and dependent groups crossing explicit outer folds fail.

An existing `splitRegistry` is verified by `embedding.internal.registryFolds`, including
its hash, exact selected key population and animal/session identity. Sampling
never edits/rebuilds it. If sampling changes its population, construct and audit a
new registry for that population explicitly. The registry's analysis group labels
are retained in `cv.options.groupIds`; source labels stay in population identity.

`provenancePolicy='verified'` requires a registry with `status='validated'` for each
session. The default `'provisional'` permits explicit unverified fold policies
and reports that limitation. Even validated neural CV is not animal-level
behavioural prediction. The existing registry generator has its own Pre/Post
manifest schema; the generic coordinator itself does not impose that schema.

## Output and attachment

`run.results{sessionIndex,areaIndex}` is the cell of `execution.record` structs
the job wrote: one `"cv"` record (the complete CV, with its `population`
signature), one `"model"` record per final fit (its parent is the cv record) and,
with diagnostics, one `"metric"` record for participation ratio and parallel
analysis. `run.jobs` lists every job with its identity, status and error.
`validation.csv` is a flat convenience export; the nested records remain necessary
for candidate failures and tuning coverage. Failed diagnostics do not erase CV.
`run.execution` distinguishes complete, partial, failed and unavailable work.

`population` binds animal/session/area, ordered unit/trial/source-group labels,
bin width, count hash and time hash. Hashes use MATLAB serialization and are
release-specific. Bin-width comparison allows arithmetic roundoff; counts and
time hashes must match. New final models also retain training trial/group IDs
and population identity. Older imported models lacking these hashes retain their
original weaker verification contract.

`attachRun` checks populations against fresh extraction of the object's full
binned data, including data hidden by display masks, then stores every record on
its object (`ne.Results`, `ne.records`). A subset/cropped run must be
reconstructed from saved `inputs.mat` sessions. It cannot be labelled as the
full-session object's validation. A CV record describes its own preprocessing and
fold fits; attaching it does not certify the object's descriptive fit.

## Projection extension

Set `cfg.engine` to a named MATLAB function on every worker's path. Use
`cfg.engineOptions` and backend-owned `cfg.fitOptions` for method-specific settings.
Anonymous/captured handles are rejected. The default callback is
[`execution.countModels`](../../+execution/countModels.m).

```matlab
result = myProjection(counts, cfg, context);
```

`context` provides the job seed, bin width, ordered unit/trial/source-group IDs,
population signature, conditions when available, and per-session CV assignments.
The callback must obey the execution mode, use only training data within folds,
return values without file/graphics side effects, and restore any global RNG state
it changes. Configuration contains no learned object state.

Required `result` fields are scalar structs `validation` and `models`. Validation
retains `methods`, `outerFoldId`, `summary`, `folds`, `scoreSpace` and
`scoreDefinition`. Summary columns are `method`, `fold`, `dimension`, `mse`,
`r2Constant`, `r2Event`, `nUnits`, `converged`, `error`. Full fold records identify
method/fold and preserve candidate losses/errors and their dimensions. A final-fit
record uses `selection`, `model`, `inference`, `role`, `error`; the reporting model
envelope identifies `method`, `options.dimension` and `fitDiagnostics.converged`.
Declare unsupported scores/diagnostics explicitly; never substitute zeros for
failed fits or unsupported quantities. The existing reporting validity policy
requires all three scores to be finite for a fully valid fold.

The default RAM estimate models the existing count/latent workload; it is not a
measured bound for arbitrary future algorithms. Qualify a new backend's memory
demand before process execution and extend the estimator where required.

The repository and selected external callback are hashed for planning and worker
verification. List additional external dependencies in `engineFiles`; callbacks'
transitive dependencies and third-party environments are not discovered
automatically. A new projection must qualify its numerical, masked-prediction,
preprocessing, model/inference and scientific contracts before biological use.
Interactive import for a new model schema needs a corresponding class adapter;
changing the callback alone does not provide that capability.

## Persistence and compatibility

The existing scheduler keeps one parallel layer, process worker limits, memory
estimates, immutable per-job artifacts and source/config/input locks. Resume uses
the same selections, source and configuration with `execution.Resume=true`.
Keep output directories outside the checkout, including copies of study source.
Pre-refactor runs have different source identities and require a new namespace.

The scalar `ne.validateEmbedding` and longer reporting names remain callable.
`run.config` contains generic resolved options; a study adapter may add its own
configuration to the run (for example `run.studyConfig`). Native extraction
retains stored trial/group IDs instead of replacing them with sequential numbers.
Update consumers that assumed numeric row IDs. The shared fitting/CV numerical
files are unchanged; runtime equivalence still needs MATLAB verification.

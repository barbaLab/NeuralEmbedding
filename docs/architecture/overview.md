# Architecture overview

[Documentation home](../index.md) · [Component inventory](components.md) · [Data flow](data-flow.md)

The supported runtime is MATLAB package functions plus a mutable `NeuralEmbedding` handle wrapper. The functional model records are the quantitative fitting/inference boundary. There is no package-manager build step for the MATLAB implementation. Study-specific adapters live in ignored `custom/`; the reusable core does not require them.

The collection API is now a session object array passed to `validateNE`.
`extract.fromNE` extracts raw value data; the existing scheduler calls a named
projection backend. The diagram below covers computational responsibilities;
the [session-array diagram](session-arrays.md) records the current coordinator,
worker, checkpoint and optional-attachment boundaries. [ADR-0004](../decisions/ADR-0004-session-array-validation.md)
supersedes the earlier recommendation for separate public workflows.

```mermaid
flowchart TD
    R[Researcher and study configuration] --> D[Count trials and explicit identities]
    D --> A[datareader validation and manifests]
    A --> E[embedding PCA FA GPFA and nested CV]
    A --> T[Observation-space taskReliability]
    E --> M[Versioned metrics]
    T --> O[Tables MAT JSON and run artifacts]
    M --> O
    E --> N[NeuralEmbedding object and displays]
    O --> S[Study analysis and reports]
    X[MATLAB toolboxes and vendored GPFA] --> E
```

This is a synchronous local pipeline except where explicit parallel options dispatch independent jobs. Sources: [reader](../../+datareader/read.m), [fit](../../+embedding/fit.m), [CV](../../+embedding/crossValidate.m), [taskReliability](../../+metrics/taskReliability.m), [dispatcher](../../+metrics/evaluate.m), [export](../../+metrics/export.m), [class](../../@NeuralEmbedding/NeuralEmbedding.m). Study inference/reporting is outside the core boundary.

## Ownership and dependency direction

Readers validate counts/metadata without silently filtering, sorting or transforming observations. `embedding` owns fitted preprocessing and model parameters; inference consumes those frozen values. `metrics` owns measurement definitions, scope, weighting, support, hashes and export. `diagnostics` supplies PR algebra and trial-preserving parallel analysis. `execution` coordinates frozen session/area jobs, and `performance` supplies numerical options, instrumentation and comparisons.

The packages are not completely independent: embedding uses performance instrumentation; metrics adapts and refits embedding models, uses diagnostics PR, and hashes source; execution invokes analyses and performance helpers. The [inventory](components.md) records these real cross-package dependencies. The diagrams are responsibility maps, not a claim of an acyclic code graph.

## Environment and boundary

MATLAB R2024b on Windows is the documented development/CI target. Statistics and Machine Learning Toolbox is used by percentile/event-density paths; Parallel Computing Toolbox is required for requested process parallelism. Optional `gramm` is used by `plotEventDensity`; it is required for `reporting.plotEmbeddingValidation` figures. The core fit/metric path has no established GPU execution contract. A GPU option in a display smoothing helper does not make GPFA GPU accelerated.

The count-model implementation vendors Yu and colleagues' GPFA MATLAB routines. Some Toeplitz binaries are platform-specific; explicit `qualifiedMex` must resolve and load the correct binary. Pure MATLAB reference dispatch remains available. See [configuration](../reference/configuration.md) and [performance](../performance/complexity.md).

## History and current authority

Commit `595c3f2` explicitly records canonical readers/fit options, archived unsupported paths, and separation of custom study configuration. Commit `1e37b8e` adds revised examples. Later scheduling, optimization and task-structure files are present in the audited working tree; their historical rationale cannot be inferred from commit history alone. Existing decision notes and implementation artifacts are indexed in [decisions](../decisions/index.md). The present audit adds documentation, not retrospective approval of those algorithm choices.

## Supported analysis framework

The runtime separates data, computation, state and execution. Study-specific paths and cohort choices
remain in the ignored `custom/` folder. Historical implementations are archived
under `deprecated/` and are not added to the MATLAB path by setup.

| Package | Responsibility | Public configuration |
|---|---|---|
| `datareader` | Validate counts, trial boundaries, time grids and identity | `datareader.options(overrides)` |
| `extract` | Read raw count populations from session objects without mutation | `extract.fromNE(NE,options)` |
| `embedding` | Fit complete PCA/FA/GPFA models, infer with frozen parameters, validate held-out prediction | `embedding.options(overrides)`, sections `"cv"` and `"gpfaBackend"` |
| `diagnostics` | Low-level participation ratio and trial-preserving parallel analysis | `diagnostics.options(name,overrides)` |
| `metrics` | Versioned scientific estimands, metadata, weighting, resampling and export | Metric-specific options validated by `metrics.evaluate` |
| `execution` | Explicit selection, pluggable headless backend, existing scheduler and artifacts | `execution.config(overrides)`, `execution.options(overrides)`, sections `"epoch"` and `"gpfa"` |
| `reporting` | Frozen tables, gramm figures and source-data export | `reporting.summarize/plot/export` |

The standard collection is an array of `NeuralEmbedding` handles, one per session.
`validateNE` extracts value structs and dispatches area jobs without modifying
those handles. Numerical methods live in the headless backend; optional
`attachRun` verifies source identity before appending validation. See the
[current component flow](session-arrays.md) and
[ADR-0004](../decisions/ADR-0004-session-array-validation.md).

`+diagnostics` is still useful. Parallel analysis compares observed spectra with
explicit surrogate models; it is not interchangeable with the versioned
effective-dimensionality metric. Participation ratio supplies shared numerical
algebra. The metric computes its scientifically specified covariance first,
then calls that algebra. The low-level diagnostic weights all bins equally;
the versioned metric retains its declared trial/time weighting and target.
Neither estimates animal-level uncertainty merely by counting time bins.

### One input convention

`datareader.trials` accepts neurons × time count matrices, neurons × time × trial
arrays, or a vector of trial matrices. It rejects higher-dimensional inputs,
inconsistent unit counts, fewer than two bins, nonfinite data, negative counts
and fractional counts. Continuous signed observations are accepted only with
the explicit second argument `'continuous'`, used by diagnostics. No reader
smooths, transforms, filters units, sorts identifiers or bins the supplied data.

`datareader.read(input,options)` adds metadata. A struct input uses exactly one
of `counts` or `data`; other interpreted fields have the names returned by
`datareader.options`. A struct array represents individual trials. A scalar
record can contain trial cells or a numeric 3-D array. Per-trial unit IDs and area
labels must agree in order. Conflicting embedded and explicit metadata are
errors; ambiguous historical field aliases are not guessed.

Times are seconds, provided as one common vector or one vector per trial.
Explicit time grids determine `fs` when it is omitted. A supplied `fs` must agree
with every time grid. When both are absent, the documented fallback is 1000 Hz,
with the first sample at zero for every input format. Generated row identifiers,
default sampling information and absent labels are recorded in `provenance`.
Missing area/condition labels become `unspecified`. Default group IDs treat each
trial separately; they do not establish independence or validated unit matching.
Supply acquisition-derived groups before inference involving dependent windows.

Reader and fitting arrays use neurons × time. The versioned metric input
continues to use time × latent dimension; `metrics.fromEmbedding` is the explicit
conversion boundary. Diagnostics now use neurons × time for numeric observations
as well as trial cells. Covariance input is explicitly selected with `input`.

### Explicit options

The per-method `loadParams` hierarchy and reflective class parameter loaders
are retired. `embedding.options` is the single fit-option authority; defaults,
unknown-field rejection and validation apply to both functional fitting and the
class constructor. Cross-validation options are its `"cv"` section,
`embedding.options(overrides, "cv")`, with their own validator. Flat
cross-validation (dimension selection on all trials) accepts omitted/partial
options and numeric trial arrays. Its scores remain tuning scores, not
unbiased held-out performance.

```matlab
setupNeuralEmbedding;
data = datareader.read(counts,struct('fs',50,'unitIds',matchedUnitIds));
p = embedding.options(struct('dimension',3,'binWidthMs',data.sampleWidthMs));
p.unitIds = data.unitIds;
[model,z] = embedding.fit(data.counts,'PCA',p);
ne = NeuralEmbedding.fromSessionFit(data, struct('model',model), 'Area',"AllNeurons");
```

The class constructor's former `pars` argument is replaced by `fitOptions`.
These settings use `embedding.options` names and milliseconds, not raw sample
counts. If `binWidthMs` is omitted from constructor options, the reader's sample
width is preserved. An explicit wider bin must be an integer number of samples.
The functional `embedding.fit` expects already binned counts; it does not bin.

After construction, `NumPC`, `BinWidth`, `PreKern`, `useSqrt`, `zscore`,
`FRateLim` and `acceptanceRatio` control the corresponding class settings.
`FitOptions` holds solver settings such as seed, convergence and restarts.
Putting a second copy of dimension/preprocessing settings in `FitOptions` is an
error instead of silently overriding them. Trial/group IDs are retained by the
object and propagated to model training records and metric inputs. This does
not infer matching or independence from generated IDs.

Run `examples/embedding_workflow.m` for a complete synthetic example. Existing
metric examples continue to use the versioned API. `tests/run_all` exercises the
supported core without the ignored custom folder; R03 tests live under
`custom/tests`. No test result here constitutes biological validation of R03.

To run the complete synthetic workflow from the repository root:

```matlab
paths = setupNeuralEmbedding();
addpath(fullfile(paths.root,'examples'));
result = embedding_workflow();
```

See [the harmonization validation report](../harmonization/README.md) for the
measured test and example results.

## Framework and archive

Use `datareader.read` for count trials with validated metadata and `datareader.trials` for count-only normalization. `embedding.options` and its `"cv"` section replace reflective parameter loading. See [Supported analysis framework](#supported-analysis-framework). Unsupported helpers, the old reader dispatch and multiset paths are in [deprecated/](../../deprecated/README.md), outside the runtime path.

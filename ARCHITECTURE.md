# Supported analysis framework

The runtime separates data, computation, state and execution. Study-specific paths and cohort choices
remain in the ignored `custom/` folder. Historical implementations are archived
under `deprecated/` and are not added to the MATLAB path by setup.

| Package | Responsibility | Public configuration |
|---|---|---|
| `datareader` | Validate counts, trial boundaries, time grids and identity | `datareader.options(overrides)` |
| `extract` | Read raw count populations from session objects without mutation | `extract.fromNE(NE,options)` |
| `embedding` | Fit complete PCA/FA/GPFA models, infer with frozen parameters, validate held-out prediction | `embedding.options(overrides)`, `embedding.cvOptions(overrides)` |
| `diagnostics` | Low-level participation ratio and trial-preserving parallel analysis | `diagnostics.options(name,overrides)` |
| `metrics` | Versioned scientific estimands, metadata, weighting, resampling and export | Metric-specific options validated by `metrics.evaluate` |
| `execution` | Explicit selection, pluggable headless backend, existing scheduler and artifacts | `execution.config(overrides)`, `execution.options(overrides)` |
| `reporting` | Frozen tables, gramm figures and source-data export | `reporting.summarize/plot/export` |

The standard collection is an array of `NeuralEmbedding` handles, one per session.
`validateNE` extracts value structs and dispatches area jobs without modifying
those handles. Numerical methods live in the headless backend; optional
`attachRun` verifies source identity before appending validation. See the
[current component flow](docs/architecture/session-arrays.md) and
[ADR-0004](docs/decisions/ADR-0004-session-array-validation.md).

`+diagnostics` is still useful. Parallel analysis compares observed spectra with
explicit surrogate models; it is not interchangeable with the versioned
effective-dimensionality metric. Participation ratio supplies shared numerical
algebra. The metric computes its scientifically specified covariance first,
then calls that algebra. The low-level diagnostic weights all bins equally;
the versioned metric retains its declared trial/time weighting and target.
Neither estimates animal-level uncertainty merely by counting time bins.

## One input convention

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

## Explicit options

The per-method `loadParams` hierarchy and reflective class parameter loaders
are retired. `embedding.options` is the single fit-option authority; defaults,
unknown-field rejection and validation apply to both functional fitting and the
class constructor. CV and dimension selection share `embedding.cvOptions`.
Dimension selection accepts omitted/partial options and numeric trial arrays.
Its scores remain tuning scores, not unbiased held-out performance.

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

See [the harmonization validation report](docs/harmonization/README.md) for the
measured test and example results.

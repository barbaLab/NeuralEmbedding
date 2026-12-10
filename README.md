# NeuralEmbedding

Count-based PCA, FA and GPFA fitting, conditional inference and whole-trial nested validation.

Install/check dependencies with `installNeuralEmbedding` (MATLAB R2024a–R2026b).
See [installation options and Python compatibility](INSTALLATION.md).

Requires [DataHash](https://github.com/stefanopradella/DataHash) 1.9.0 or later
for Java-free hashing. On MATLAB R2026b or later, run `mpminstall("datahash")`.
For earlier releases, see [setup instructions](INSTALLATION.md#setup-and-tests).

Optional trajectory methods: `GPFA_BLOCKINV` (Python classical GPFA),
`GPFA_MGPLVM` (Python Bayesian GPFA, optional CUDA), and `GPFA_FREQUENCY`
(native approximate Bayesian GPFA). They use the normal
`embedding.fit` / `NE.findEmbedding` API. See [setup and examples](docs/how-to/gpfa-backends.md),
[method differences and inference limits](docs/methods/gpfa-backends.md), and
[validation workflow](docs/validation/gpfa-backends.md). One cross-validation engine,
`embedding.crossValidate`, serves every method (PCA, FA and the whole GPFA family) with a
nested or a flat design. Each fold is scored by masked prediction of held-out units from
the others (`embedding.predictUnits`) or by the held-out trial likelihood
(`embedding.scoreTrials`; PCA is scored as probabilistic PCA), or returns held-out latents
without a score.

One `NeuralEmbedding` object represents one recording session. Validate a scalar
or a session array through the same headless worker pipeline:

```matlab
setupNeuralEmbedding;
cfg = execution.config(struct('methods', "PCA", 'foldMode', 'random'));
run = validateNE(NE, cfg, fullfile(tempdir, 'ne_validation_001'));
report = reporting.summarize(run);
figures = reporting.plot(report); % Requires gramm.
```

`extract.fromNE` reads raw counts and explicit metadata; existing fits and display
masks do not choose the validation population. `attachRun(NE,run)` is an explicit
optional step. Future projections can supply a named backend without changing the
coordinator/scheduler. See the [session-array workflow](docs/how-to/validation-workflow.md),
[API contract](docs/reference/ne-pipeline.md) and
[current verification limits](docs/validation/ne-pipeline-2026-11-05/README.md).

See [setup and tests](INSTALLATION.md#setup-and-tests), the [count-model contract](docs/methods/count-models.md), [held-out validation](docs/methods/held-out-validation.md) and [interpretation](docs/explanation/scientific-concepts.md). Workstation qualification and study workflows are in the [workstation guide](docs/how-to/workstation.md).

Run `setupNeuralEmbedding` to add the library and the optional ignored `custom/`
folder, where study adapters live; they delegate to
`validateNE`. Legacy fits unsupported by the current model contract require an
explicit refit. See the [customization guide](docs/how-to/customization.md) for adapter ownership.

A saved full-data fit can be restored into an interactive object without refitting, and stored nested-CV records can be reported with [gramm](https://github.com/piermorel/gramm) (installed separately, figures only). See [docs/how-to/validation-workflow.md](docs/how-to/validation-workflow.md) and `examples/validation_report_workflow.m`.
# Versioned dynamics metrics

The revised metric API is documented in [docs/metrics/README.md](docs/metrics/README.md).
Use `metrics.evaluate(input,name,options)` or `NE.computeMetrics(name,options)`
for the versioned P0/P1 metrics. `examples/metrics_synthetic.m` demonstrates all
ten metrics; scientific choices (windows, counts, dimensions, task labels) stay explicit in your own study configuration.
Legacy helpers are archived in `deprecated/` and are excluded from active dispatch. See the implementation report for measured
validation, optional-backend status and limitations.

CCA/MCCA are archived outside the supported count-model API. See the [multiset status](docs/methods/multiset-status.md) for the deliberate boundary and the required multiset validation work.

See the [architecture overview](docs/architecture/overview.md#supported-analysis-framework) for the unified readers, explicit option factories and retained diagnostics. `examples/embedding_workflow.m` demonstrates the supported workflow. See [deprecated/README.md](deprecated/README.md) for API replacements.

## Fit quality and CV gating

`embedding.fitAcceptance` certifies optimizer convergence only. A separate,
versioned fit-quality layer (`embedding.fitQuality`, `embedding.fitQualityPolicy`)
flags identification pathologies such as sub-bin GP timescales, white-noise
latents, single-unit loadings and private variances at the floor.
`embedding.fitWithQuality` refits on a fixed, prespecified schedule;
`embedding.crossValidate` judges every fold of every method and by default selects
only ranks whose folds all pass; `embedding.cvGate` decides whether a full-data fit may be
analysed given its own CV; `metrics.evaluate` refuses models whose stored quality
is flagged or whose CV gate failed. Plots: `reporting.plotFitQuality`,
`reporting.plotCVQuality`, `reporting.plotQualityCohort`, and
`NE.plotDims` for pairwise latent dimensions. Added 2026-12-01 and **not yet
executed**; thresholds are provisional. See the [method](docs/methods/fit-quality.md),
[how-to](docs/how-to/fit-quality.md) and [ADR-0006](docs/decisions/ADR-0006-fit-quality-and-cv-gating.md).
`quality.policy = "none"` reproduces earlier CV behaviour.

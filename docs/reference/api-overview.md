# Public API map

[Documentation home](../index.md) · [Data formats](data-formats.md) · [Configuration](configuration.md)

Source help is the authoritative signature/default reference. Use MATLAB `help embedding.fit`, `help metrics.evaluate`, and the links below; this map deliberately avoids duplicating every parameter list.

`[model,result] = embedding.fit(D,method,p)` is the single fitting entry point for every method; the latent trajectories are `result.latent`. The former `embedding.PCA/FA/GPFA` wrappers, which returned `[E,model,result]`, were removed: replace `[E,model,result] = embedding.GPFA(D,p)` with `[model,result] = embedding.fit(D,'GPFA',p); E = result.latent;`.

| Task | Entry points | Return / important constraint |
|---|---|---|
| Setup | [setupNeuralEmbedding](../../setupNeuralEmbedding.m) | Paths struct; optional ignored custom directory; no downloads or permanent path write |
| GPFA backend setup | [installation.configurePython](../../+installation/configurePython.m), [checkGPFAEnvironment](../../+installation/checkGPFAEnvironment.m), [setupFrequencyGPFA](../../+installation/setupFrequencyGPFA.m) | Python and CUDA report; pinned frequency-GPFA sources, optional upstream MEX |
| Read counts | [datareader.read](../../+datareader/read.m), [trials](../../+datareader/trials.m) | Canonical metadata record or trial cells; units × bins |
| Extract session objects | [extract.fromNE](../../+extract/fromNE.m) | Raw counts, time and identities; explicit bin/window selection; no handle mutation |
| Validate a session collection | [validateNE](../../validateNE.m), [execution.config](../../+execution/config.m) | Scalar/array input; value-only workers, explicit selection, complete records and resume |
| Attach cohort validation | [attachRun](../../attachRun.m) | Explicit collection preflight, source count/time identity and CV history only |
| Bin spikes | [datareader.binSpikes](../../+datareader/binSpikes.m) | Count cells and time; physical seconds plus bin width in milliseconds |
| Fit | [embedding.fit](../../+embedding/fit.m) | Complete schema-2 model; optional inference on training data |
| Infer | [infer](../../+embedding/infer.m), [inferCausal](../../+embedding/inferCausal.m) | Latent and prediction records; full-trial or prefix boundary |
| Predict hidden units | [predictUnits](../../+embedding/predictUnits.m), [predictiveLogDensity](../../+embedding/predictiveLogDensity.m) | Target masking for every method, baseline errors and, where defined, predictive density |
| Score held-out trials | [scoreTrials](../../+embedding/scoreTrials.m) | Held-out log likelihood per observation (PPCA for PCA, exact for FA/GPFA, a bound or plug-in for some GPFA_* backends) |
| Tune/evaluate | [crossValidate](../../+embedding/crossValidate.m) | One engine for every method: flat tuning record (`design "flat"`) versus nested outer-fold performance |
| Fit quality (added 2026-12-01, not yet executed) | [fitQualityPolicy](../../+embedding/fitQualityPolicy.m), [fitQuality](../../+embedding/fitQuality.m), [fitWithQuality](../../+embedding/fitWithQuality.m), [loadingAgreement](../../+embedding/loadingAgreement.m) | Versioned policy; blind diagnostics Q1-Q5, Q8; prespecified refit schedule; principal-angle agreement. Separate from `fitAcceptance` |
| CV gating (added 2026-12-01) | [crossValidate](../../+embedding/crossValidate.m) option `quality`, [cvGate](../../+embedding/cvGate.m), [qualityGate](../../+embedding/qualityGate.m) | Per-fold quality and quality-gated selection; full-data fit vs its own CV (Q9); enforced by `metrics.evaluate` |
| Quality reports (added 2026-12-01) | [plotFitQuality](../../+reporting/plotFitQuality.m), [plotCVQuality](../../+reporting/plotCVQuality.m), [fitQualityTable](../../+reporting/fitQualityTable.m), [plotQualityCohort](../../+reporting/plotQualityCohort.m), object [fitQuality](../../@NeuralEmbedding/fitQuality.m) | Native graphics from stored records; no refitting |
| Shared fold plan | [splitRegistry](../../+embedding/splitRegistry.m); pass it as `crossValidate` option `splitRegistry` or to [taskReliability](../../+metrics/taskReliability.m) | Keyed, validated group membership; explicit provenance status; integrity checked on every use |
| Attach a frozen fit | [attachModel](../../@NeuralEmbedding/attachModel.m), [fromSessionFit](../../@NeuralEmbedding/fromSessionFit.m) | Original count session + full schema-2 model; no refitting; source checksums not inferred |
| Validate within an object | [validateEmbedding](../../@NeuralEmbedding/validateEmbedding.m), [attachValidation](../../@NeuralEmbedding/attachValidation.m), [validationFor](../../@NeuralEmbedding/validationFor.m) | Independent explicit nested CV / historical raw CV record |
| Report validation | [summarizeEmbeddingValidation](../../+reporting/summarizeEmbeddingValidation.m), [plotEmbeddingValidation](../../+reporting/plotEmbeddingValidation.m), [exportEmbeddingValidation](../../+reporting/exportEmbeddingValidation.m) | Frozen tables and gramm figures; optional gramm dependency, no fitting |
| Concise report API | [summarize](../../+reporting/summarize.m), [plot](../../+reporting/plot.m), [export](../../+reporting/export.m) | Same existing implementation and options; longer names remain supported |
| Work with an object | [NeuralEmbedding](../../@NeuralEmbedding/NeuralEmbedding.m), [findEmbedding](../../@NeuralEmbedding/findEmbedding.m) | Handle state; selectors, complete area models and cached states |
| Build metric input | [input](../../+metrics/input.m), [fromEmbedding](../../+metrics/fromEmbedding.m), [metricInput](../../@NeuralEmbedding/metricInput.m) | Time × dimension, identities, coordinates and preprocessing |
| Evaluate/export | [registry](../../+metrics/registry.m), [evaluate](../../+metrics/evaluate.m), [computeMetrics](../../@NeuralEmbedding/computeMetrics.m), [export](../../+metrics/export.m) | Versioned full result, status, tables and hashes |
| Observation-space analysis | [fromEnsemble](../../+metrics/fromEnsemble.m), [taskReliability](../../+metrics/taskReliability.m), [ensembleControl](../../+metrics/ensembleControl.m) | Audited count views and shared registry; no latent fit required |
| Sensitivity/controls | [matchedSampling](../../+metrics/matchedSampling.m), [subspaceStability](../../+metrics/subspaceStability.m), [eventShift](../../+metrics/eventShift.m), [shiftTaskEpochs](../../+metrics/shiftTaskEpochs.m) | Saved draw/identity/fold/control records; no automatic animal-level P value |
| Diagnostics | [ParticipationRatio](../../+diagnostics/ParticipationRatio.m), [ParallelAnalysis](../../+diagnostics/ParallelAnalysis.m) | Explicit covariance target or trial-preserving surrogate spectrum |
| Cohort jobs | [planJobs](../../+execution/planJobs.m), [runJobs](../../+execution/runJobs.m), [verifyRun](../../+execution/verifyRun.m), [fitGPFABatch](../../+execution/fitGPFABatch.m) (concurrent GPFA-family fits) | Immutable job plans, per-job artifacts, resume and integrity |
| Profiling/benchmarking | [performance.benchmark](../../+performance/benchmark.m), [environment](../../+performance/environment.m), [compareResults](../../+performance/compareResults.m) | Matched workload/timing/environment and numerical parity records |

`+internal` helpers and vendored GPFA routines are implementation boundaries, not promised stable user interfaces. Class display methods include `plot3`, `plotDims` (pairwise dimensions, added 2026-12-01), `peth`, `animate3`, event conversion/density and event plotting; their continued presence does not establish current validation for every data shape. Retired APIs are listed in [deprecated/README](../../deprecated/README.md).

Epoch workflow: [configuration and invocation](../how-to/epoch-models.md) for `validateNE` with the `"epochs"` engine, population views, timing masks and sensitivity plans.

# Component and interface inventory

[Architecture](overview.md) · [API map](../reference/api-overview.md)

Status below describes code inspection; consult [verification evidence](../history/documentation-status.md) for the exact freshly executed subset. Major computational code is MATLAB (`.m`), with vendored optional native Toeplitz source/binaries and YAML CI configuration. Examples and tests are MATLAB scripts/functions, not a notebook-driven pipeline.

| Subsystem and source | Responsibility / state ownership | Main interactions and audit status |
|---|---|---|
| [datareader.read](../../+datareader/read.m), [trials](../../+datareader/trials.m), [options](../../+datareader/options.m) | Canonical counts, physical time, ordered IDs, provenance of defaults | Count input to class/fitting; strict reader behavior covered by selected framework tests |
| [trialManifest](../../+datareader/trialManifest.m), [unitManifest](../../+datareader/unitManifest.m), [auditProvenance](../../+datareader/auditProvenance.m) | Source rows, exclusions, evidence and analysis eligibility | [Task contract](../task_structure.md); selected NeuralDynamics tests exercise these |
| [ensembleViews](../../+datareader/ensembleViews.m), [areaView](../../+datareader/areaView.m), [sessionAreas](../../+datareader/sessionAreas.m), [areaKeyColumn](../../+datareader/areaKeyColumn.m), [legacySession](../../+datareader/legacySession.m) | Native-area extraction and keyed common populations; adapter preserves uncertainty | Feeds joint/single-area task scoring; real acquisition provenance is external |
| [embedding.fit](../../+embedding/fit.m), [prepareFold](../../+embedding/+internal/prepareFold.m), [fitPrepared](../../+embedding/+internal/fitPrepared.m) | Training-only filtering/transform/centering/scaling, PCA SVD or FA/GPFA restarts | Calls vendored GPFA/FA and performance helpers; emits schema-2 model structs |
| [infer](../../+embedding/infer.m), [inferCausal](../../+embedding/inferCausal.m), [predictUnits](../../+embedding/predictUnits.m), [scoreTrials](../../+embedding/scoreTrials.m) | Frozen-model posterior states, masked predictions or held-out trial likelihoods; no fitting | Full-trial smoother versus prefix information boundary; `infer` does not itself prohibit unconverged models |
| [crossValidate](../../+embedding/crossValidate.m), [cvTask](../../+embedding/+internal/cvTask.m), [cvScores](../../+embedding/+internal/cvScores.m), [cvSelect](../../+embedding/+internal/cvSelect.m), [splitRegistry](../../+embedding/splitRegistry.m) | One engine for every method: whole-group splits, nested or flat rank tuning, one fold record schema, one score table and one selection rule | Trial-group generalization; no animal-level behavioural estimator |
| [NeuralEmbedding](../../@NeuralEmbedding/NeuralEmbedding.m), [findEmbedding](../../@NeuralEmbedding/findEmbedding.m) | Mutable raw/binned/display/latent caches, selections, per-area models, events | Delegates quantitative fitting; plotting/event helpers retained but not broadly rerun |
| [attachModel](../../@NeuralEmbedding/attachModel.m), [fromSessionFit](../../@NeuralEmbedding/fromSessionFit.m), [attachValidation](../../@NeuralEmbedding/attachValidation.m), [validateEmbedding](../../@NeuralEmbedding/validateEmbedding.m), [validationFor](../../@NeuralEmbedding/validationFor.m) | Frozen full-data fit adoption, model provenance and CV history per area | `attachModel` re-infers, never fits; `validateEmbedding` is the only member that fits (inside `embedding.crossValidate`); [ADR-0003](../decisions/ADR-0003-model-attachment-and-validation-state.md) |
| [summarizeEmbeddingValidation](../../+reporting/summarizeEmbeddingValidation.m), [plotEmbeddingValidation](../../+reporting/plotEmbeddingValidation.m), [exportEmbeddingValidation](../../+reporting/exportEmbeddingValidation.m), [plotValidation](../../@NeuralEmbedding/plotValidation.m) | Normalized report tables, gramm panels and archived source data | Read-only on fitted records; gramm is required only for figures; [method](../methods/validation-reports.md) |
| [metrics.input](../../+metrics/input.m), [fromEmbedding](../../+metrics/fromEmbedding.m), [fromEnsemble](../../+metrics/fromEnsemble.m) | Explicit conversion to metric coordinates, metadata and raw-count attachments | Time × dimension boundary; retains supplied fit identity |
| [registry](../../+metrics/registry.m), [evaluate](../../+metrics/evaluate.m), [compute package](../../+metrics/+compute) | Versioned estimands, typed insufficiency/failure, per-level tables | Model adapters, support selection, geometry, prediction and task scoring; 3 disabled backends |
| [matchedSampling](../../+metrics/matchedSampling.m), [subspaceStability](../../+metrics/subspaceStability.m), [checkpointStore](../../+metrics/+internal/checkpointStore.m) | Controlled resampling/refitting, draw identities, incremental/legacy checkpoints | Sampling sensitivity does not add biological replication; not rerun in full here |
| [taskReliability](../../+metrics/taskReliability.m), [ensembleControl](../../+metrics/ensembleControl.m), [eventShift](../../+metrics/eventShift.m) | Cross-fitted event templates, count/scale controls and dependence-group event shifts | Audited view + shared registry; independent of latent fits |
| [ParticipationRatio](../../+diagnostics/ParticipationRatio.m), [ParallelAnalysis](../../+diagnostics/ParallelAnalysis.m) | Covariance algebra and trial-respecting surrogate spectra | Model/observed/latent covariance targets remain distinct |
| [planJobs](../../+execution/planJobs.m), [runJobs](../../+execution/runJobs.m), [runOne](../../+execution/runOne.m), [assembleRun](../../+execution/assembleRun.m) | Immutable plans, bounded processes, isolated atomic artifacts, deterministic assembly | Uses hash/integrity checks; records failures, partial runs and missing areas |
| [engine](../../+execution/+internal/engine.m), [epochJob](../../+execution/+internal/epochJob.m), [taskStructureJob](../../+execution/+internal/taskStructureJob.m) | What a `validateNE` job is: count callbacks per area, epoch models per population and fitting epoch, task structure per session | One scheduler, one record format and one resume path for every engine; epoch and NeuralDynamics tests include resume and input locks |
| [performance package](../../+performance), [benchmarks](../../benchmarks) | Backend selection, environment/timing records, memory estimates, parity and scaling protocols | Explicit reference/optimized paths; estimates are not measured peaks |
| [examples](../../examples), [tests](../../tests), [CI](../../.github/workflows) | Guided synthetic workflows and MATLAB verification | CI targets R2024b Windows; remote run status not checked by this audit |
| [deprecated](../../deprecated/README.md) | Archived readers, object API, metrics, diagnostics, CCA/MCCA | Excluded from active setup; do not recursively add to MATLAB path |

## Extending the implementation

The current coordinator/worker boundary is described in
[session arrays](session-arrays.md). `validateNE` uses `extract.fromNE`,
`execution.selectSessions`, `splitSessions`, `planJobs` and `runJobs`.
`analyzeSessionArea` invokes `cfg.engine`; `execution.countModels` owns the default
PCA/FA/GPFA workflow. `attachRun` and concise `reporting.summarize/plot/export`
provide optional state attachment and the existing frozen report implementation.
These new interfaces await [MATLAB verification](../validation/ne-pipeline-2026-11-05/README.md).

For a new metric, add a concrete method contract, registry entry/options, compute function and typed validity behavior. Reuse canonical input/result/export helpers; supply analytic and negative controls appropriate to its intended quantity. An adapter must declare capabilities honestly; PCA loadings cannot supply FA private noise covariance. Start at [registry](../../+metrics/registry.m), [result](../../+metrics/evaluate.m) and [finish](../../+metrics/+internal/finish.m).

A new projection can supply a backend through the [pipeline contract](../reference/ne-pipeline.md)
without changing generic extraction or scheduling. It still needs a complete
frozen model/inference contract, preprocessing/coordinate specifications, masked
prediction/scoring if claimed, and leakage/convergence tests. Interactive import
and metrics require their own compatible adapters. A new name or callback alone
does not establish a supported scientific method.

Study-specific readers and cohort decisions belong to `custom/` or an independently maintained study repository. Add dataset provenance adapters without inventing identities or automatic scientific inclusion rules. See [maintenance guide](../project/documentation-maintenance.md).

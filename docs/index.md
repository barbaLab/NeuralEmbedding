# NeuralEmbedding documentation

NeuralEmbedding is a MATLAB library for count-based PCA, FA and GPFA, held-out neural prediction, and explicitly defined population/trajectory measurements. Start with the [verified synthetic tutorial](tutorials/first-embedding.md). Biological validity depends on the data, sampling and scientific question; a successful computation does not establish it.

## Entry points

| Task | Call | Documentation |
|---|---|---|
| Install dependencies, then set the path each session | `installNeuralEmbedding`, `setupNeuralEmbedding` | [Installation](../INSTALLATION.md), [setup and tests](../INSTALLATION.md#setup-and-tests) |
| Run a first analysis | `embedding.fit` on synthetic counts | [First embedding](tutorials/first-embedding.md) |
| Fit and infer PCA, FA or GPFA | `[model,result] = embedding.fit(D,method,p)`, `embedding.infer`, `embedding.inferCausal` | [Working with embeddings](how-to/working-with-embeddings.md), [count-model contract](methods/count-models.md), [API map](reference/api-overview.md) |
| Held-out prediction and dimension choice for PCA, FA and classical GPFA | `embedding.crossValidate` | [Held-out contract](methods/held-out-validation.md) |
| Held-out evaluation for the GPFA family (GPFA, GPFA_BLOCKINV, GPFA_MGPLVM, GPFA_FREQUENCY) | `embedding.crossValidateGPFA` | [GPFA backends how-to](how-to/gpfa-backends.md#held-out-inference-scores-prediction-and-cv), [method differences](methods/gpfa-backends.md), [concurrent fitting](how-to/gpfa-concurrent-fitting.md) |
| Validate one session or a session array | `validateNE` with `extract.fromNE` and `execution.config` | [Session-array workflow](how-to/validation-workflow.md), [pipeline contract](reference/ne-pipeline.md), [architecture](architecture/session-arrays.md), [verification gate](validation/ne-pipeline-2026-11-05/README.md) |
| Restore a full fit and draw validation reports | `reporting.summarize`, `reporting.plot`, `reporting.export` | [Frozen-fit and gramm workflow](how-to/validation-workflow.md), [report method](methods/validation-reports.md) |
| Compute versioned metrics | `metrics.evaluate`, `NE.computeMetrics` | [Metric contracts](metrics/README.md), [method inventory](methods/index.md), [task-structure contract](task_structure.md) |
| Check fit quality, refit and gate fits on CV | `embedding.fitQuality`, `embedding.fitWithQuality`, `embedding.cvGate` | [Fit quality method](methods/fit-quality.md), [how-to](how-to/fit-quality.md), [ADR-0006](decisions/ADR-0006-fit-quality-and-cv-gating.md) (added 2026-12-01, not yet executed) |
| Fit epoch-conditioned populations | see the usage guide | [Usage](how-to/epoch-models.md), [method](methods/epoch-models.md), [run schema](reference/epoch-runs.md) |
| Plot latent dimensions pairwise | `NE.plotDims` | [Working with embeddings](how-to/working-with-embeddings.md#plot-latent-dimensions) |
| Save and restore objects/models | `save`, `load` of models and objects | [Saving and loading](how-to/saving-and-loading.md) |
| Qualify GPFA backends on the workstation | `qualification/run_workstation_gpfa_validation.m` | [Workstation guide](how-to/r03-workstation.md), [GPFA validation workflow](validation/gpfa-backends.md) |
| Keep study code out of the library | `custom/` | [Customization guide](how-to/customization.md) |

## Reference and background

| Need | Start here |
|---|---|
| Find interfaces, formats or options | [API map](reference/api-overview.md), [data contracts](reference/data-formats.md), [configuration](reference/configuration.md) |
| Understand what the measurements mean | [Scientific concepts](explanation/scientific-concepts.md), [method inventory](methods/index.md), [multiset boundary](methods/multiset-status.md) |
| Understand the implementation | [Architecture](architecture/overview.md), [components](architecture/components.md), [data flow](architecture/data-flow.md), [object lifecycle](architecture/object-lifecycle.md) |
| Evaluate evidence and limitations | [Verification strategy](validation/test-strategy.md), [scientific validation](validation/scientific-validation.md) |
| Investigate speed or memory | [Complexity](performance/complexity.md), [benchmarking](performance/benchmarking.md) |
| Write or review code and documentation | [Coding and comment style](specs/MATLAB_STYLE_SPEC.md), [documentation and reproducibility specification](specs/SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md), workflow specifications [NE-SPEC-003](specs/NE-SPEC-003.md) and [NE-SPEC-004](specs/NE-SPEC-004.md) |
| Plan or maintain development | [Vision](science/vision.md), [questions](science/questions.md), [roadmap](project/roadmap.md), [maintenance](project/documentation-maintenance.md), [decisions](decisions/index.md), [changelog](../CHANGELOG.md) |

## Evidence vocabulary

- **Verified in this audit:** named synthetic examples/assertions or selected tests actually executed against the recorded snapshot. The evidence and exclusions are in the [audit record](history/documentation-status.md).
- **Implemented, not rerun here:** inspected source and, where available, older test records; no fresh blanket validation claim.
- **Documented, unverified:** a previous statement that needs source/runtime confirmation.
- **Proposed:** future work or an audit recommendation, not an implemented capability or approved research endpoint.
- **Archived/disabled:** historical code under `deprecated/`, or a registry entry returning `notImplemented`.

The current registry contains **15 names: 12 implemented and 3 disabled**. `taskReliability` bypasses latent fitting; CCA/MCCA are archived. Older references to “ten metrics” describe an earlier increment. The [inventory](methods/index.md) is the current navigation authority; numerical defaults remain in source.

## Audits and dated records

These records keep their original date, scope and provenance; they are not current verification claims.

- The [initial documentation audit](history/documentation-status.md) records the local working tree inspected on 2026-10-27, including then-untracked implementation files. That work is now committed in the series ending at `0bf307451354ce40c9a645eb3a8287c26b7c7a20`. Its [inspection scope](validation/audit-2026-10-27/inspection.md) lists what was read.
- The [MATLAB style refactor and verification](validation/style-2026-10-28/README.md) records source identities, syntax checks and 110 passing core tests before and after the refactor.
- The [workflow integration verification](validation/workflow-2026-10-29/README.md) records the MATLAB R2024b checks of the frozen-fit, validation-history and gramm-report additions; the [epoch extension verification](validation/epochs-2026-10-29/README.md) and the [session-array verification gate](validation/ne-pipeline-2026-11-05/README.md) follow.
- The [harmonization report](harmonization/README.md) holds measured test and example results for the unified readers and options.
- The [validation status history](validation/status-history.md) keeps the dated status entries from the former root `VALIDATION.md`.
- Development history: the [GPFA backends work log](history/GPFA_BACKENDS_WORK_LOG.md), the [workflow patch verification status](history/WORKFLOW_PATCH_VERIFICATION_STATUS.md), the GPFA [concurrency](development/gpfa-concurrency-checkpoints.md), [fit-acceptance](development/gpfa-fit-acceptance-checkpoints.md) and [convergence](development/gpfa-convergence-investigation.md) notes, and the [2026-12-02 rationalization plan](history/rationalization-plan-2026-12-02.md).
- The [implementation map](history/neuraldynamics_implementation_map.md) is a historical development snapshot: its early `r03_full` proposal is not a supported profile. The current task-structure contract explicitly excludes it.

This is portable Markdown for GitHub; it is not a GitHub Wiki or a deployed documentation site. Level C adoption is gradual and incomplete. [Policy and ownership](project/documentation-maintenance.md) explain how the repository and Obsidian workspace stay consistent.

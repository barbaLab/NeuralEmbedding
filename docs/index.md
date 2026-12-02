# NeuralEmbedding documentation

NeuralEmbedding is a MATLAB library for count-based PCA, FA and GPFA, held-out neural prediction, and explicitly defined population/trajectory measurements. Start with the [verified synthetic tutorial](tutorials/first-embedding.md). Biological validity depends on the data, sampling and scientific question; a successful computation does not establish it.

The [initial documentation audit](history/documentation-status.md) records the local working tree inspected on 2026-10-27, including then-untracked implementation files. That work is now committed in the series ending at `0bf307451354ce40c9a645eb3a8287c26b7c7a20`. The subsequent [MATLAB style refactor and verification](validation/style-2026-10-28/README.md) records source identities, syntax checks and 110 passing core tests before and after the refactor. Dated audit records retain their original scope and provenance. The [workflow integration verification](validation/workflow-2026-10-29/README.md) records the MATLAB R2024b checks of the frozen-fit, validation-history and gramm-report additions.

## Find what you need

The current collection entry point is `validateNE` with `extract.fromNE` and
`execution.config`. See the [session-array workflow](how-to/validation-workflow.md),
[architecture](architecture/session-arrays.md), [API](reference/ne-pipeline.md)
and [new verification gate](validation/ne-pipeline-2026-11-05/README.md).
Earlier MATLAB records below retain their historical scope; the new pipeline
interfaces have not been executed in this delivery environment.

| Need | Start here |
|---|---|
| Validate one session or a session array | [Session-array workflow](how-to/validation-workflow.md), [pipeline contract](reference/ne-pipeline.md) |
| Write or review MATLAB code | [Coding and comment style](specs/MATLAB_STYLE_SPEC.md) |
| Install and run a first analysis | [First embedding](tutorials/first-embedding.md) |
| Select data, fit, infer and compute metrics | [Working with embeddings](how-to/working-with-embeddings.md) |
| Check fit quality, refit and gate fits on CV | [Fit quality method](methods/fit-quality.md), [how-to](how-to/fit-quality.md), [ADR-0006](decisions/ADR-0006-fit-quality-and-cv-gating.md) (added 2026-12-01, not yet executed) |
| Plot latent dimensions pairwise | `NE.plotDims` in [working with embeddings](how-to/working-with-embeddings.md#plot-latent-dimensions) |
| Restore a full fit and draw validation reports | [Frozen-fit and gramm workflow](how-to/validation-workflow.md), [report method](methods/validation-reports.md) |
| Save and restore objects/models | [Saving and loading](how-to/saving-and-loading.md) |
| Find interfaces, formats or options | [API map](reference/api-overview.md), [data contracts](reference/data-formats.md), [configuration](reference/configuration.md) |
| Understand what the measurements mean | [Scientific concepts](explanation/scientific-concepts.md), [method inventory](methods/index.md) |
| Understand the implementation | [Architecture](architecture/overview.md), [components](architecture/components.md), [data flow](architecture/data-flow.md), [object lifecycle](architecture/object-lifecycle.md) |
| Evaluate evidence and limitations | [Verification strategy](validation/test-strategy.md), [scientific validation](validation/scientific-validation.md) |
| Investigate speed or memory | [Complexity](performance/complexity.md), [benchmarking](performance/benchmarking.md) |
| Plan or maintain development | [Vision](science/vision.md), [questions](science/questions.md), [roadmap](project/roadmap.md), [maintenance](project/documentation-maintenance.md), [decisions](decisions/index.md) |

## Evidence vocabulary

- **Verified in this audit:** named synthetic examples/assertions or selected tests actually executed against the recorded snapshot. The evidence and exclusions are in the [audit record](history/documentation-status.md).
- **Implemented, not rerun here:** inspected source and, where available, older test records; no fresh blanket validation claim.
- **Documented, unverified:** a previous statement that needs source/runtime confirmation.
- **Proposed:** future work or an audit recommendation, not an implemented capability or approved research endpoint.
- **Archived/disabled:** historical code under `deprecated/`, or a registry entry returning `notImplemented`.

The current registry contains **15 names: 12 implemented and 3 disabled**. `taskReliability` bypasses latent fitting; CCA/MCCA are archived. Older references to “ten metrics” describe an earlier increment. The [inventory](methods/index.md) is the current navigation authority; numerical defaults remain in source.

## Existing detailed documentation

The [metric contracts](metrics/README.md), [task-structure contract](task_structure.md), [multiset boundary](methods/multiset-status.md), [customization guide](how-to/customization.md), and [count-model contract](methods/count-models.md) remain useful. The [implementation map](history/neuraldynamics_implementation_map.md) is a historical development snapshot: its early `r03_full` proposal is not a supported profile. The current task-structure contract explicitly excludes it.

This is portable Markdown for GitHub; it is not a GitHub Wiki or a deployed documentation site. Level C adoption is gradual and incomplete. [Policy and ownership](project/documentation-maintenance.md) explain how the repository and Obsidian workspace stay consistent.

Epoch-conditioned population fitting: [usage](how-to/epoch-models.md), [method](methods/epoch-models.md), [run schema](reference/epoch-runs.md).

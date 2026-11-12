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

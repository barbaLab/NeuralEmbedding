# Data flow and runtime interactions

[Architecture](overview.md) · [Data contracts](../reference/data-formats.md)

## Count model to metric

```mermaid
flowchart TD
    A[Raw spike times or integer count trials] --> B[binSpikes or explicit pre-binned input]
    B --> C[datareader.read: counts time and IDs]
    C --> D[Training-only prepareFold]
    D --> E[fitPrepared: complete model]
    E --> F[infer: frozen preprocessing and posterior]
    C --> F
    F --> G[fromEmbedding: transpose to time by dimension]
    E --> G
    G --> H[evaluate: support scope metric and status]
    H --> I[export: MAT CSV JSON in new directory]
```

Sources: [binSpikes](../../+datareader/binSpikes.m), [reader](../../+datareader/read.m), [prepareFold](../../+embedding/+internal/prepareFold.m), [fitPrepared](../../+embedding/+internal/fitPrepared.m), [infer](../../+embedding/infer.m), [adapter](../../+metrics/fromEmbedding.m), [dispatcher](../../+metrics/evaluate.m), [export](../../+metrics/export.m). The functional fitter assumes already binned counts; the class can sum raw samples into wider bins. There is no hidden interpolation, model refit on metric adaptation, or automatic behavioural inference.

## Nested validation

```mermaid
sequenceDiagram
    participant U as Caller
    participant C as crossValidate
    participant T as cvTask (one fold, any method)
    participant S as cvScores (predictUnits / scoreTrials)
    U->>C: Counts, methods, ranks, group or registry keys
    C->>C: Freeze outer trial-group membership
    loop Wave 1: each outer fold, inner split, method and candidate rank
        C->>T: Inner training indices only
        T->>T: Fit, fitAcceptance, fitQuality (optional quality-gated refits)
        T->>S: Model and separate validation trials
        S-->>T: Score or failure
        T-->>C: One record with the shared schema
    end
    C->>C: cvSelect: best mean score among eligible ranks; ties to the smaller rank
    loop Wave 2: each outer fold and method
        C->>T: All outer training trials at the selected rank
        T->>S: Outer held-out trials
        S-->>T: Score, baseline sums, per-trial information
        T-->>C: Outer record
    end
    C-->>U: Fold records, summary, byDimension, selection and failures
```

Sources: [crossValidate](../../+embedding/crossValidate.m), [registryFolds](../../+embedding/+internal/registryFolds.m), [cvTask](../../+embedding/+internal/cvTask.m), [cvSelect](../../+embedding/+internal/cvSelect.m). A rank is eligible only if every one of its folds was fitted, accepted, scored and, when gated, passed fit quality; an outer fold with no eligible rank is recorded as failed. A rejected fit is never scored: filter by explicit status, not finite value alone. The flat design is the inner loop alone, run on all trials.

## Cohort execution and persistence

The public entry point is `validateNE(NE,cfg,outDir)` for a scalar or array.
`extract.fromNE` provides raw values without copying handles or using display
masks; explicit selections and keyed splits precede planning. Each area worker
calls the configured backend. See [session-array ownership](session-arrays.md).

`planJobs` is called after study selection and sampling. A session-major/area-minor plan binds input/config/source/audit hashes and seeds. `runJobs` verifies that plan, dispatches one area to each process in cohort mode, disables nested parallelism, bounds estimated memory, and gives each job one output directory. The coordinator alone assembles ordered results and the run manifest. Completed artifacts are checked through `readJob`/`verifyRun`; recovery preserves invalid artifacts. Resume requires the same plan; changed inputs or code require a new namespace.

The task-structure path instead starts from trial/unit manifests, forms keyed common area views and a shared split registry, then computes observation-space estimates and controls. See [task structure](../task_structure.md), the `"taskStructure"` engine of `validateNE` ([taskStructureJob](../../+execution/+internal/taskStructureJob.m)) and [object lifecycle](object-lifecycle.md). Both run on the `validateNE` scheduler and write records; their jobs and numerics differ.

## Result lineage boundary

Preserve original data separately. Link each output to source data identity, exclusions, code/config/environment, split membership, models, diagnostics and method version. Library exports prevent casual overwrite but do not automatically freeze an entire publication package or turn `status=ok` into scientific approval. Manuscript graphics should consume locked numerical outputs. Publication locking and cross-animal statistics belong to the study pipeline.

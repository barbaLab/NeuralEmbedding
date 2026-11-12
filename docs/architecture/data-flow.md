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

Sources: [binSpikes](../../+embedding/binSpikes.m), [reader](../../+datareader/read.m), [prepareFold](../../+embedding/+internal/prepareFold.m), [fitPrepared](../../+embedding/+internal/fitPrepared.m), [infer](../../+embedding/infer.m), [adapter](../../+metrics/fromEmbedding.m), [dispatcher](../../+metrics/evaluate.m), [export](../../+metrics/export.m). The functional fitter assumes already binned counts; the class can sum raw samples into wider bins. There is no hidden interpolation, model refit on metric adaptation, or automatic behavioural inference.

## Nested validation

```mermaid
sequenceDiagram
    participant U as Caller
    participant C as crossValidate
    participant F as Training fold fit
    participant P as predictionScore
    U->>C: Counts, methods, ranks, group or registry keys
    C->>C: Freeze outer trial-group membership
    loop Each outer fold and method
        loop Inner split and candidate rank
            C->>F: Inner training counts only
            F-->>C: Model plus convergence diagnostics
            C->>P: Model and separate validation counts
            P-->>C: Masked-neuron loss or failure
        end
        C->>C: Select smallest rank on exact loss tie
        C->>F: Refit all outer training trials
        C->>P: Predict outer held-out targets
        P-->>C: Errors, baseline sums, per-trial information
    end
    C-->>U: Fold records, models, summary and failures
```

Sources: [crossValidate](../../+embedding/crossValidate.m), [registryFolds](../../+embedding/registryFolds.m), [predictionScore](../../+embedding/predictionScore.m). Failed inner candidates have infinite loss; no candidate finite in every split produces a failed fold. An unconverged outer refit can retain a diagnostic score with an error: filter by explicit status, not finite value alone.

## Cohort execution and persistence

The public entry point is `validateNE(NE,cfg,outDir)` for a scalar or array.
`extract.fromNE` provides raw values without copying handles or using display
masks; explicit selections and keyed splits precede planning. Each area worker
calls the configured backend. See [session-array ownership](session-arrays.md).

`planJobs` is called after study selection and sampling. A session-major/area-minor plan binds input/config/source/audit hashes and seeds. `runJobs` verifies that plan, dispatches one area to each process in cohort mode, disables nested parallelism, bounds estimated memory, and gives each job one output directory. The coordinator alone assembles ordered results and the run manifest. Completed artifacts are checked through `readJob`/`verifyRun`; recovery preserves invalid artifacts. Resume requires the same plan; changed inputs or code require a new namespace.

The task-structure path instead starts from trial/unit manifests, forms keyed common area views and a shared split registry, then computes observation-space estimates and controls. See [task structure](../task_structure.md), [runTaskStructure](../../+execution/runTaskStructure.m) and [object lifecycle](object-lifecycle.md). These paths share principles but are not the same runner.

## Result lineage boundary

Preserve original data separately. Link each output to source data identity, exclusions, code/config/environment, split membership, models, diagnostics and method version. Library exports prevent casual overwrite but do not automatically freeze an entire publication package or turn `status=ok` into scientific approval. Manuscript graphics should consume locked numerical outputs. Publication locking and cross-animal statistics belong to the study pipeline.

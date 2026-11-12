# Session arrays and validation workers

[Decision](../decisions/ADR-0004-session-array-validation.md) · [API contract](../reference/ne-pipeline.md) · [Workflow](../how-to/validation-workflow.md)

One `NeuralEmbedding` object represents one session. An array represents a session
collection; its shape is a researcher convenience, while linear order determines
stable job order. The workers receive structs, count cells, identities and options.

```mermaid
flowchart TD
    A["Session object array"] --> B["Coordinator: extract, select, plan"]
    B --> C["Area workers: headless backend"]
    B --> D["Immutable plan and checkpoints"]
    C --> D
    D --> E["Ordered run with errors and provenance"]
    E --> F["Frozen reports and gramm figures"]
    E --> G["Explicit compatible validation attachment"]
    G --> A
```

| Boundary | Ownership and contract |
|---|---|
| `extract.fromNE` | Reads raw `D`, `RawTime` and stored labels; bins counts without transforms; records row/time selection, placeholders and discarded samples. No fitting or handle mutation. |
| `validateNE` | Resolves `execution.config`, explicit matching/condition/trial selections and keyed splits, discovers areas when omitted, and invokes the existing plan/scheduler. |
| `execution.analyzeSessionArea` | Adds count/time population identity and calls `cfg.engine(counts,cfg,context)`. Does not select a numerical method itself. |
| `execution.countModels` | Existing count-model CV and optional final fits/diagnostics. Method-specific numerical dispatch stays inside this backend and `embedding.*`. |
| `execution.runJobs` | Existing process/serial scheduling, bounded concurrency/RAM, deterministic seeds, checksummed artifacts and resume. Only the coordinator assembles the run. |
| `attachRun` | Checks every available CV population before appending any history. Does not replace descriptive models. |
| `reporting.*` | Reads complete numerical records; draws figures on the coordinator. No fitting, worker graphics or biological inference. |

Objects are deliberately absent from worker payloads. Source metadata are selected
explicitly rather than copying arbitrary `Meta` contents, which could include
mutable handles. A recursive value check guards the generic boundary.

The scalar legacy `ne.validateEmbedding` calls the same area worker/backend and
preserves its explicit seed. It still uses the selected area and requires all
trials and the full time window. `validateNE` uses explicit configuration instead
of object masks and preserves the scheduler's `seed + sessionIndex` policy.

The generic coordinator does not infer lesion phase, equalize outcomes or assume
longitudinal unit tracking. Optional matching is within each animal, uses stable
unit IDs and checks area labels. Matching is a selection control, not proof of
tracking or additional biological replication.

The existing task-structure and epoch runners remain separate because they target
different scientific quantities. A future shared reader does not justify silently
substituting embedding CV for those analyses.

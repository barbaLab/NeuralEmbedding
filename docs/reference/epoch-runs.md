# Epoch run schema 1

Entry points: `execution.options` section `"epoch"`, `execution.runEpochs`, `execution.epochSensitivityConfigs`, `datareader.populationView`, `datareader.epochMask`. See the [recipe](../how-to/epoch-models.md).

The output directory must not exist. `inputs.mat` stores supplied sessions and resolved configuration. `record_NNNN.mat` is an immutable combination artifact; `run.mat` is an atomically replaced progress/summary record. No earlier run is reused or overwritten. Interrupted runs retain completed combination artifacts; automatic continuation of unfinished runs is not yet implemented.

Run fields include schema/status, configuration and its hash, input hash, source revision, exact source-file manifest, MATLAB version and all combination records. Source hashes identify uncommitted changes as well as committed code; a Git commit alone is insufficient. These outputs are exploratory, never automatically publication locked.

Combination fields identify animal/session/population/fitting epoch; exact unit manifest and per-area unit counts (`unitCounts`: area, n); trial manifest, exclusions, event annotations and actual fitting intervals; registry and nested CV; held-out records and availability/errors. The registry stores roles at outer, inner and full-training-selection levels plus physical-trial outcome counts/proportions and support reasons. Each held-out record contains the frozen model with fitting context/IDs, evaluation trial IDs, original time/events, inference context, method-specific uncertainty where available, metrics and numerical diagnostics. Optional count controls retain selected/excluded membership and seeds. `saveTrajectories=false` omits inference arrays but retains models, times and results.

Geometry results retain the registered metric schema, versions, definitions, normalization and provenance. `epochSummary` adds explicit interval records and reconstruction/capture definitions. Unsupported metrics and failed fits remain in the archive. `computed` means execution completed, not all metrics are available or scientifically validated; inspect per-metric statuses. `partial` marks failed outer inference/fits. Biological n is not the number of folds, bins or trajectories.

Model schema remains 2; optional `fittingContext` and `restartParameters` fields are additive. Existing `fit`, `infer`, `crossValidate`, old split modes and historical custom profiles remain available. Source hashes change, so old checkpoints retain their matching source version. Existing outputs are not migrated or relabelled.

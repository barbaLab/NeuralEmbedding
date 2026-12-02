# User configuration and study code

The entire root `custom/` directory is ignored by Git. It holds user-owned
presets, paths, cohort decisions, data readers and study orchestration. The
reusable embedding/metrics implementation, public templates and core tests stay
tracked. Core use does not require a custom directory.

```matlab
addpath('C:/Users/fedba/Documents/MATLAB/NeuralEmbedding');
paths = setupNeuralEmbedding();
% Main NE_ workflow: open custom/run_R03_NE_workflow_latest.m and edit its settings.
% Audit/task structure: run_R03_neuraldynamics(newOutputDirectory,cfg,input).
% Epoch-specific PCA: run_R03_PCA_epochs(sessions,newOutputDirectory,cfg).
```

`setupNeuralEmbedding` locates itself, adds the library root and adds `custom/`
only when it exists. It works from any current directory, performs no downloads,
does not call savepath, and does not recursively add test/template directories.
Call it once per MATLAB session (or from your own startup file). Use
`installNeuralEmbedding` for dependency installation; see [installation](../../INSTALLATION.md).
Use unique names or your own package under
custom; avoid shadowing library functions with local files.

## R03 migration

Current entry points and the 24 November 2026 launcher cleanup are documented
in [the R03 workstation guide](r03-workstation.md). The old installed
validation launcher, `run_R03_embedding_validation.m` and the interactive
`run_R03_PCA_timing_masks.m` wrapper were archived outside this checkout. Keep
the callable adapters/runners below: they serve distinct workflows.

New projects can call `validateNE(NE,execution.config(...),outDir)` directly.
`extract.fromNE` is the generic object adapter. R03's `r03FromNE` now adds only
study phase/row checks; the revised builder delegates selection and execution to
the generic validator. `run.config` is the resolved generic configuration and
`run.studyConfig` retains R03 settings. Existing R03 entry-point signatures remain.
Keep result directories outside the source checkout. See the
[pipeline contract](../reference/ne-pipeline.md) for projection backends,
external dependency hashing and keyed splits.

| Previous location/call | Local replacement |
|---|---|
| `embedding.r03Config()` | `custom/r03Config.m`, called as `r03Config()` |
| `embedding.r03FromNE(...)` | `custom/r03FromNE.m`, called as `r03FromNE(...)` |
| `embedding.r03FromTank(...)` | `custom/r03FromTank.m`, called as `r03FromTank(...)` |
| Root `buildNEobject_R03LesionStudy_revised.m` | Same function name in `custom/` |
| `run_R03_embedding_validation.m` | Retired wrapper; use the main NE_ workflow or explicit builder API |
| `examples/r03_metrics_config.m` | Same function name in `custom/` |
| R03-specific tests in `tests/testEmbedding.m` | `custom/tests/testR03Study.m` |

All local copies retain the current settings/adapters; internal calls and current
usage documentation are updated. The generic synthetic metric example stays in
`examples/metrics_synthetic.m`. The two R03 integration tests now travel with the
local study code; the core test suite runs without it.

For a new project, copy `templates/custom/analysisConfig.m` into your own
`custom/analysisConfig.m`, then edit that local copy. Only the generic public
template is tracked. Private files are not recreated from templates automatically.

## Reproducibility and ownership

Ignoring a file does not back it up. Keep the custom folder in your own backup or
private configuration repository outside this checkout. The supplied local R03
runner saves resolved cfg, its source manifest and snapshots of its top-level
custom MATLAB scripts in each new analysis output directory. If you introduce
additional local dependencies in subfolders or external files, include them in
the run archive as well. Analysis outputs should use a separate, new directory.

These moves remove the old locations from future repository snapshots when the
changes are committed. They do not rewrite earlier Git history. Do not force-add
custom files if the intention is to keep them private. No change was committed
automatically.

Local study code has been migrated to `datareader.trials` and `diagnostics.options`. For new objects, replace constructor `pars` with canonical `fitOptions` (millisecond units); see the [architecture overview](../architecture/overview.md#supported-analysis-framework).

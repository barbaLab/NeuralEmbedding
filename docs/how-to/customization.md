# User configuration and study code

The entire root `custom/` directory is ignored by Git. It holds user-owned
presets, paths, cohort decisions, data readers and study orchestration. The
reusable embedding/metrics implementation, public templates and core tests stay
tracked. Core use does not require a custom directory.

```matlab
addpath('path/to/NeuralEmbedding');
paths = setupNeuralEmbedding();
% Study drivers in custom/ are now on the path.
```

`setupNeuralEmbedding` locates itself, adds the library root and adds `custom/`
only when it exists. It works from any current directory, performs no downloads,
does not call savepath, and does not recursively add test/template directories.
Call it once per MATLAB session (or from your own startup file). Use
`installNeuralEmbedding` for dependency installation; see [installation](../../INSTALLATION.md).
Use unique names or your own package under
custom; avoid shadowing library functions with local files.

## Writing a study adapter

Call `validateNE(sessions, execution.config(...), outDir)` for cohort runs.
`extract.fromNE` is the generic object adapter; a study adapter adds only what
is specific to the study, such as interpreting session names as phases or
checking unit identity across sessions, and delegates selection and execution to
the generic validator. Keep study settings in your own configuration and save
them with each run. Keep result directories outside the source checkout. See the
[pipeline contract](../reference/ne-pipeline.md) for projection backends,
external dependency hashing and keyed splits, and the
[workstation guide](workstation.md) for the order of a study workflow.

For a new project, copy `templates/custom/analysisConfig.m` into your own
`custom/analysisConfig.m`, then edit that local copy. Only the generic public
template is tracked. Private files are not recreated from templates automatically.

## Reproducibility and ownership

Ignoring a file does not back it up. Keep the custom folder in your own backup or
private configuration repository outside this checkout. Save the resolved
configuration, its source manifest and snapshots of your study scripts in each
new analysis output directory. If you introduce additional local dependencies in
subfolders or external files, include them in the run archive as well. Analysis
outputs should use a separate, new directory. Do not force-add custom files if
the intention is to keep them private.

For new objects, use canonical `fitOptions` (millisecond units) in the constructor; see the [architecture overview](../architecture/overview.md#supported-analysis-framework).

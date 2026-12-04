# Framework harmonization — validated 10 October 2026

The supported path is now reader → fitted model → frozen inference → versioned
metric. See [ARCHITECTURE.md](../architecture/overview.md) for the API contracts and
[deprecated/README.md](../../deprecated/README.md) for the migration map.

## Implemented

- One reader contract for numeric, cell and canonical struct input, with strict
  count/time validation and preserved unit, trial and dependence-group identity.
- `embedding.options` and `embedding.cvOptions` replace per-method parameter
  loading. The class constructor takes `fitOptions` rather than arbitrary `pars`.
- Participation ratio and parallel analysis remain in `+diagnostics`, with one
  options factory and neurons × time input. The versioned dimensionality metric
  shares the PR algebra while retaining its own covariance target and weighting.
- Superseded readers, loaders, legacy metric/diagnostic helpers, unsupported
  CCA/MCCA paths and the optional UMAP installer/bundle are archived off the
  runtime path. Vendored GPFA fitting and inference dependencies remain active.
- R03 code stays in the ignored custom folder. Study calls and all four public
  examples follow the revised APIs.

Integration checks also caught and repaired a FA/GPFA orthogonal-transform
overwrite, invalid character-array substitutions in density checks/examples/
local configuration, and a duplicated local runner tail. The user's later
change making the object properties publicly settable was preserved.

## Measured validation

MATLAB 24.2.0.2923080 (R2024b) Update 6: **66 core tests and 2 local R03 tests passed;
0 failed and 0 incomplete/skipped**. The core ran without custom on its path.
Actual two-worker checks covered parallel analysis, dimension-selection parity
and metric resampling. The local tests verified import and a complete synthetic
run, including saved copies of the local scripts.

All four examples completed: `embedding_workflow`, `metrics_synthetic`
(10 valid metric results), `benchmark_metrics` (6 parity-checked rows), and
`characterize_metrics` (72 noise-characterization rows, plus velocity and
contraction controls). These are numerical/synthetic validations; no new
biological R03 analysis or multiset validation was performed.

Portable results: [summary](validation_summary.json) and
[individual tests](test_results.csv). Full logs, source hashes, backups,
example exports and characterization outputs are retained under the chat
workspace's `outputs/harmonization/` directory.

Validated metric/backend source fingerprint:
`a2f225d5126ad32110d13035457ae4f6147e35e818eee7b359657094f779ffef`.

The final source manifest was checked against files on disk after MATLAB
finished. No commit was created.

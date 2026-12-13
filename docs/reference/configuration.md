# Configuration and environment

[API map](api-overview.md) · [Working with embeddings](../how-to/working-with-embeddings.md)

## Authorities

| Configuration | Single source | Important choices |
|---|---|---|
| Reader metadata | [datareader.options](../../+datareader/options.m) | Physical time/fs, unit/trial/group IDs, area, condition, animal/session |
| Fitting | [embedding.options](../../+embedding/options.m) | Dimension 3; bin width 20 ms; sqrt transform; no standardization/presmoothing; seed 1; one start; explicit convergence budgets |
| GPFA backends | [embedding.options](../../+embedding/options.m) fit option `gpfaBackend` (section `"gpfaBackend"`) | Device auto; float64; bGPFA learning-rate, MC-sample and burn-in budgets; test-time inference budgets; fit-acceptance window; no timescale floor |
| Cross-validation | [embedding.options](../../+embedding/options.m) section `"cv"` | Nested design; folds 5 / inner 3; blocked folds; seed 1; group IDs; optional keyed split registry; score `prediction` with every unit a target; quality policy default-v1 with gating; reference backend defaults |
| Metrics | [metrics.registry](../../+metrics/registry.m) and [option validation](../../+metrics/evaluate.m) | Case-sensitive option field names, method-specific scope/normalization, explicit windows/dimensions |
| Diagnostics | [diagnostics.options](../../+diagnostics/options.m) | Covariance target, surrogate model and count, seed and parallel flag |
| Numerical backend | [performance.backends](../../+performance/backends.m) | Reference default; explicit optimized prediction, bulk density, prepared folds, Cholesky, qualified MEX |
| Execution | [execution.options](../../+execution/options.m) | Serial default; cohort or inner parallelism; worker/in-flight/RAM limits, resume/error policy |
| Epoch runs | [execution.options](../../+execution/options.m) section `"epoch"` | Populations `"auto"` (each area, then all areas pooled); PCA; full-trial, movement and pre-reach windows; stratified outcome-group CV; presmoothing must be zero |
| GPFA-family tasks | [execution.options](../../+execution/options.m) section `"gpfa"` | Serial default; worker/in-flight/RAM limits; GPU ordinals and fits per GPU; checkpoint, resume and error policy |
| Session validation | [execution.config](../../+execution/config.m) | Explicit fold policy, raw extraction, selection, named backend and provenance gate; [contract](ne-pipeline.md) |
| Study choices | [Customization policy](../how-to/customization.md), [generic template](../../templates/custom/analysisConfig.m) | Private paths, cohorts, endpoints and dataset adapters; not portable core defaults |

Retrieve complete current values from these factories instead of copying static parameter tables into notebooks. Unknown fields generally fail explicitly. `cvPrediction` has its own metric defaults (3 outer folds), distinct from functional CV. A default is a development choice, not scientific endorsement for a dataset.

The class constructor consumes canonical `fitOptions`; omitted bin width preserves the input sample width rather than forcing the functional 20 ms default. After construction, public `NumPC`, `BinWidth`, `PreKern`, `useSqrt`, `zscore`, `FRateLim` and `acceptanceRatio` control corresponding settings. `FitOptions` stores solver controls only; duplicate dimension/preprocessing fields there are rejected. Use millisecond-facing properties rather than internal sample-count properties.

## Supported versus merely available environments

The source and local CI definition target MATLAB R2024b on Windows. The [audit environment](../validation/audit-2026-10-27/environment.json) records installed products. Other MATLAB releases and operating systems were not tested here; do not claim a supported version range or Octave compatibility. No locked environment file or release package was found.

Statistics and Machine Learning Toolbox is used for `prctile` and `ksdensity` paths. Parallel Computing Toolbox is optional for serial analysis but required for requested process pools and parallel tests. `gramm` is an optional plotting dependency used by `plotEventDensity`; setup does not install it. The vendored GPFA implementation has MATLAB reference and optional platform-native Toeplitz paths; availability must be probed rather than assumed from a binary filename.

No full CPU/GPU parity claim is established. A `useGpu` display helper flag is not a GPU fitting API. See [performance boundaries](../performance/complexity.md).

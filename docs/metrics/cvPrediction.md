# Held-out neural prediction

Canonical name `cvPrediction`; metricVersion **1.0.0**, result schema **1**; method status **adapted**.

Predict transformed count observations hidden from inference in complete held-out trials. Nested whole-trial folds tune dimension inside each outer training split. A target neuron is hidden throughout the inference interval. Training normalization, unit selection, model fitting and baselines use training trials only. OriginalTrialID and GroupID jointly constrain folds.

MSE = sum squared errors / evaluated observations. R2 = 1 - pooled SSE / pooled training-constant baseline SSE. Negative values are retained; zero baseline error makes R2 undefined. The training task template is an additional baseline, available only on matching time grids. FA/GPFA additionally expose a sum across target neurons of conditional joint-within-trial Gaussian log densities. This composite is not a joint density across targets, not a sum of GPFA time-marginal densities, and not Poisson bits/spike.

PCA, FA and RBF GPFA are supported; other backends return unsupported. FA/GPFA use unsmoothed count observations. Fitted affine scaling is undone in prediction and density; sqrt-count density remains in sqrt-count space. Comparing different nonlinear transforms requires a separate probability-space justification.

Defaults: nested mode, PCA, dimensions 1:3, 3 outer/3 inner blocked folds, seed 1. `selectionOnly` returns the inner tuning score and is explicitly not unbiased post-selection performance. Infeasible/nonconverged candidates and folds remain in the result. The primary needs full fold coverage by default. Target IDs, selected times, selected dimensions, inner/outer manifests, error sums and counts are saved. Different models must have matching comparisonMaskHash and scoring support before comparison.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'cvPrediction','Method','GPFA','DimensionGrid',1:5,'InnerFolds',3);
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('cvPrediction')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testNestedPrediction, testPredictiveDensity, testMaskedPrediction, testFoldOriginalIdentity`. References: R1, R2; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

# Prespecified task-epoch information

Canonical name `taskPhaseDecoding`; metricVersion **1.0.0**, result schema **1**; method status **adapted**.

Predict explicit TaskEpoch labels from instantaneous state coordinates, never from time index. ClassNames is mandatory and fixed before cross-validation. The implemented classifier is named ridgeLeastSquares: multivariate one-hot least squares with argmax classification, training feature scaling and unpenalized intercept. This is an explicitly documented alternative linear classifier, not logistic regression.

Whole-trial outer folds evaluate predictions; inner folds choose ridge strength from the default [0 .01 1] grid by balanced accuracy. Original/dependence IDs constrain both layers. The primary is mean per-class recall from the pooled out-of-fold confusion matrix, weighted so each trial has equal total weight. Return weighted and raw-count confusion matrices, class support/recall, predictions, fitted coefficients, folds and failures. An outer training fold missing any declared class is invalid; an absent pooled test class makes the primary undefined.

Default scope is conditionalOnSuppliedEmbedding. fullyCrossValidated requires raw counts and refits the neural representation inside all splits at a fixed prespecified dimension. Supervised embeddings are labelled; decoding a training label is not independent corroboration of that label. No unconditional invariance is claimed for a fitted, regularized classifier.

shiftTaskEpochs generates explicit trialwise circular shifts, retaining class counts and observations; vacuous constant-label shifts are rejected. This is a descriptive control, not an automatically valid biological permutation P value. Multi-seed feature-independent fixtures test chance behavior. Cost is ordinary ridge fitting O(N*d^2+d^3) per penalty/fold, plus optional representation refits.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'taskPhaseDecoding','ClassNames',["early","late"],'InnerFolds',2);
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('taskPhaseDecoding')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testDecodingAndMissingClass, testDecoderChance, testVacuousNullAndPreservation`. References: R2 principle; specification 6.2; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

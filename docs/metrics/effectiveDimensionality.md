# Participation ratio with explicit covariance target

Canonical name `effectiveDimensionality`; metricVersion **1.0.0**, result schema **1**; method status **established**.

PR = (sum eigenvalues)^2 / sum(eigenvalues^2). Evaluate using eigenvalues divided by their maximum for stable ratios. Return covariance, eigenvalues, trace, squared-eigenvalue sum, numerical rank and retained dimension. Zero covariance is undefined; materially indefinite covariance is numericalFailure.

Target='latentOccupancy' (default) measures covariance of supplied posterior mean states, with within-trial duration weights normalized before equal-trial averaging. Target='observedPopulation' requires explicit time-by-neuron transformed observations on the same rows and masks. Target='sharedObservation' uses the fitted C K0 C' covariance, with no posterior-occupancy substitution; this requires FA/GPFA or an explicit compatible linear observation model. The covariance target and scale must accompany every reported value.

Centred covariance PR is translation, orthogonal-rotation and uniform-gain invariant; arbitrary nonorthogonal transforms can change it. Changing time occupancy can change it. Posterior occupancy can be affected by inference shrinkage and is not interchangeable with model rank or population shared PR. Native GPFA axes are not automatically Euclidean observation coordinates.

No bias correction is applied. The separately registered biasCorrectedPR backend is disabled until theory, finite-sampling assumptions and pinned reference parity are established. Unit/trial curves use matchedSampling with full observation-model refits for unit changes. Cost is O(N*d^2+d^3), covariance memory O(d^2); no inference or fitting occurs in this kernel.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'effectiveDimensionality','Target','sharedObservation');
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('effectiveDimensionality')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testPRTargets, testMatchedSamplingAndResume`. References: R6 for finite-sampling cautions; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

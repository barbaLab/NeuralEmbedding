# Fitted shared/private covariance

Canonical name `sharedVariance`; metricVersion **1.0.0**, result schema **1**; method status **established**.

Use native, compatible observation-model parameters: Sigma_shared = C K0 C' and Sigma_private = R. The population fraction is trace(Sigma_shared) / trace(Sigma_shared + R). Per-neuron fractions and both traces are retained. This is a model covariance decomposition, not variance of posterior mean trajectories.

FA has K0=I. The fitted RBF GPFA kernel has native marginal K0=I. Custom linear models must declare compatible parameter/covariance coordinates. An invertible latent change C_new=C A^-1, K_new=A K A' preserves the answer; replacing K0 after a coordinate change does not. PCA has no fitted residual covariance decomposition and returns unsupported.

Default ObservationScale='analysis'. `commonTransformed` restores the training affine neuronal scales in both covariance terms. Per-unit fractions are unchanged by matching positive unit scaling; the population fraction generally is not. A sqrt observation transform is never inverted into a raw-rate variance claim. Shared and private covariance must be positive semidefinite within relative 1e-10 tolerance; material indefiniteness is numericalFailure. Zero total variance is insufficientData. No smoothing, window-based covariance re-estimation or refit occurs. Required memory is O(Nunits^2); SVD/eigensystem operations are cubic in matrix size.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'sharedVariance','ObservationScale','commonTransformed');
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('sharedVariance')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testSharedCovariance, testMigrationAndNumericalFailure`. References: R1; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

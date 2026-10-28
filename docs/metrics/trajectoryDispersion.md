# Duplicate-aware leave-one-trial-out dispersion

Canonical name `trajectoryDispersion`; metricVersion **1.0.0**, result schema **1**; method status **proposed**.

For each original trial and time bin, form the mean template from the other original trials, excluding every copy of that original trial. At least two distinct other originals must contribute. Delta_r(t) is the Euclidean distance from that template. At each time, take the equal-trial inverse-ECDF median of Delta, then the duration-weighted mean across the requested window. This is deliberately different from the median of per-trial mean distances.

At least three original trials and a common sampled grid are required. Complete population support is required at each retained time; missing rows remain visible. Templates keep bootstrap multiplicities as sampling weights while excluding all copies of the target identity. Per-trial curves and support counts are saved.

Default Normalize='sessionRadius': divide by S, the square root of the equal-trial, duration-weighted population second moment of state positions in the selected window. Raw curves and raw means are always retained. Normalize='none' retains geometry units; referenceRadius uses an explicitly supplied frozen S with reference IDs/window. Zero radius makes normalized dispersion undefined while retaining raw dispersion.

Translation and orthogonal rotation leave distances unchanged; raw distance scales by abs(a), session-normalized distance is gain invariant. A coordinate change cannot establish biological preservation. Default MinCoverage=1 rejects incomplete requested support; partial-support estimates are diagnostic only. No model fitting occurs. Cost is O(trials^2 * bins * dimensions), with a trials-by-bins distance array.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'trajectoryDispersion','Normalize','sessionRadius');
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('trajectoryDispersion')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testDispersionAlgebra, testOriginalIdentity, testGeometryInvariance`. References: Specification 5.3; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

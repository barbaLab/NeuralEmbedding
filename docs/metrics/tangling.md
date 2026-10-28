# Cross-trial trajectory tangling

Canonical name `tangling`; metricVersion **1.0.0**, result schema **1**; method status **adapted**.

The versioned r03CrossTrialV1 statistic is Q_i = max_j ||v_i-v_j||^2 / (||z_i-z_j||^2 + epsilon). Default candidates have different OriginalTrialID within the declared population. CandidatePairs='all' still excludes self pairs and optionally excludes nearby times of the same original trial; copies never become distinct originals. Velocities use central differences in seconds, unavailable endpoints and no gap crossing. AdditionalSmoothingSeconds=0 by default; an explicit positive value smooths valid segments separately and also determines the state/radius geometry.

epsilon = Alpha * 2*S^2, default Alpha=.1; S uses the documented radius weights. An explicit positive AbsoluteEpsilon produces a warning because it changes amplitude invariance. Degenerate S is undefined under the scaled-epsilon convention. There is no quiet epsilon floor.

Compute each trial's duration-weighted p90, then the equal-trial median of those p90s. Also retain point Q, candidate counts, maximizer IDs, per-trial median/p90 and pooled-point p90. Units are s^-2. Translation/orthogonal rotation are invariant; uniform amplitude gain is invariant with scaled epsilon. Time dilation by b scales Q by b^-2. Higher Q is not a universal adverse biological direction.

Exact block computation uses O(B*N) pair memory and O(N^2*d) work, with deterministic ID tie order. There is no approximate-neighbor mode. This adapts Russo et al.; no parity with that paper's specific code is claimed. The old Tangling.m tangent-angle script remains a separate legacy routine.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'tangling','ChunkSize',128,'Alpha',.1);
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('tangling')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testTanglingBruteForce, testGeometryInvariance, testOriginalIdentity, testOrderFoldsAndMasks`. References: R3; specification 5.4; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

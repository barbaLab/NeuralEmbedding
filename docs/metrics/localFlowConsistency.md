# Cross-trial local velocity-direction agreement

Canonical name `localFlowConsistency`; metricVersion **1.0.0**, result schema **1**; method status **proposed**.

At each valid state query, find exact nearest states from other OriginalTrialIDs within the same declared population. Default NeighborUnit='distinctTrial' selects one closest representative per other original trial, then K=5 representatives. NeighborUnit='point' instead permits several points from another trial. Stable point IDs break distance ties. Self/original copies are excluded; K is never silently reduced.

For each query, take the inverse-ECDF median of cosine similarities between its velocity and those neighbors. Take each trial's duration-weighted median, then the equal-trial median. The result lies in [-1,1]. Save neighbor IDs/distances, candidate counts, low-speed exclusions, unsupported-query fractions and per-point/trial values. Central physical-time derivatives have unavailable endpoints and cannot cross missing segments. No extra smoothing by default.

Numerically zero speeds use a relative 64*eps tolerance. A positive scientific SpeedThreshold requires explicit frozen-threshold provenance; MaxRadius is an optional declared distance cutoff. Neither is chosen from pre/post effects. Incomplete requested coverage is rejected by default. At least one trial without K eligible neighbors is insufficientData.

Common translation/orthogonal rotation are invariant. Gain and positive time dilation preserve direction if thresholds/support are co-transformed. This does not establish a vector field or intrinsic dynamical stability. A state-fixed velocity-label shuffle is a kernel diagnostic, not generally a realizable trajectory; examples keep it separate from trajectory controls. Exact block distances use O(B*N) memory and O(N^2*d) distance work plus per-query sorting.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'localFlowConsistency','K',5,'NeighborUnit','distinctTrial');
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('localFlowConsistency')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testLocalExactReference, testFlowNeighbors, characterize_metrics velocity control`. References: Specification 6.4; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

# Corrected sampled trajectory length

Canonical name `trajectoryLength`; metricVersion **1.0.0**, result schema **1**; method status **established**.

Sum Euclidean distances between adjacent valid trajectory samples within the selected window. There is no extra dt multiplier. Trial boundaries and missing segments are never connected. Return raw/normalized length, supported duration and mean speed per trial, with equal-trial inverse-ECDF median length as primary. Speed is length divided by supported physical duration and is a separate quantity.

Default Normalize='none' gives geometry units. sessionRadius and an explicit frozen referenceRadius use the common radius contract. Zero radius under normalization or no supported segments is insufficientData. Default full-coverage policy prevents gaps from masquerading as full-window lengths. Raw length is translation/rotation invariant and scales with abs(a); session-radius-normalized length is gain invariant. Resampling the path can change the polygonal approximation, so binning must be reported.

This canonical metric is version 1.0.0 and is separate from legacy Arclength calls and saved M structures. Existing outputs are never silently relabelled. No model fit occurs. Complexity is O(points*dimensions) with no pairwise allocation.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'trajectoryLength','Normalize','sessionRadius');
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('trajectoryLength')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testGapsAndLength`. References: Sampled polygonal arc length; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

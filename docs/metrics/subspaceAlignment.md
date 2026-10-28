# Matched-feature loading-subspace geometry

Canonical name `subspaceAlignment`; metricVersion **1.0.0**, result schema **1**; method status **established**.

Compare column spans of C1 and C2 after matching verified neuronal features, within one animal. Equal numeric row indices across animals never establish matching. Supply UnitMapping with UnitID1/UnitID2 or validated matching metadata and the same retained unit IDs. Observation transforms must agree. Default ObservationScale='commonTransformed' undoes fitted positive neuronal affine scales; analysis scale requires identical feature scaling.

Let U,V be SVD orthonormal bases. Principal angles are acos(svd(U'V)). At equal rank d, overlap=||U'V||F^2/d, chordalDistanceSquared=d-||U'V||F^2 and normalizedChordalDistance=sqrt(chordalDistanceSquared/d). No variance weighting is introduced. Default RankPolicy='equalRank'; unequal ranks require explicit 'unequalRank', returning directional overlaps and projector distance sqrt((d1+d2-2||U'V||F^2)/2). A proper subset therefore has positive distance.

Offsets, latent basis changes that preserve the span and a common ambient rotation do not affect span geometry. Nonuniform neuronal scaling generally does. Numerical zero rank is insufficientData; cosine clipping is limited to 1e-10 error. A sharedLoadingConstraintID flags imposed equality instead of presenting it as empirical stability.

Use metrics.subspaceStability(pre,post,options) for reliability context: preA/preB, postA/postB and preA/postA all refit with the same matched unit count, trial count per half and fixed dimension. Halves are disjoint in originals and dependence groups. These distributions are technical reliability measures, not animal-level lesion tests. Loading geometry is not latent-trajectory alignment. Complexity is dominated by thin SVD, O(Nunits*d^2).

## API and reproducibility

```matlab
result = metrics.evaluate(in,'subspaceAlignment','Comparison',post,'RankPolicy','equalRank');
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('subspaceAlignment')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testSubspaces, testSubspaceReliability`. References: R4, R5; distinct from covariance-weighted alignment index; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.

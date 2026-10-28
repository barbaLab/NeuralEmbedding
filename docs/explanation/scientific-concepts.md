# What “dynamics” and “validation” mean here

[Methods](../methods/index.md) · [Scientific questions](../science/questions.md)

“Dynamics” must name the measured property. Trajectory length describes extent along a sampled path; dispersion describes trial consistency around an event-aligned template; tangling compares local velocities at nearby states; effective dimensionality describes covariance participation; task decoding measures epoch information; shared variance describes a model covariance decomposition. They are complementary measurements, not independent proofs of one mechanism.

## Coordinates, scale and temporal structure

Distances and path lengths are translation/orthogonal-rotation invariant but scale with uniform gain. Session-radius normalization can remove global amplitude information; an invariant normalized score does not show preserved raw activity. A nonorthogonal transform can change geometry and PR. Fix or explicitly compare latent dimension, unit count, count transform, time window and alignment.

The common radius S is the square root of an equal-trial, duration-weighted centered population second moment, computed by [radius](../../+metrics/+internal/radius.m). Tangling's default epsilon is 0.1 × 2S²; under time dilation by b its velocity-based ratio scales by b^-2. Path length sums sampled segment lengths without an extra time-step factor; mean speed divides by duration. Derivatives use physical seconds, central differences and unavailable endpoints.

PR is trace(C)² / trace(C²). Empirical observed-population covariance, covariance of a truncated posterior trajectory, and fitted shared covariance C K0 Cᵀ are distinct targets. Standardizing neurons changes covariance to a correlation-like target. A small PR is not inherently impaired or healthy, and finite correlated samples do not supply automatic unbiased intrinsic dimension.

## Conditional description versus prediction

A metric of a full-data embedding is conditional on that fitted representation. Whole-trial split testing of a downstream decoder does not remove information already used to fit the embedding. Fully cross-validated representation learning must be inside each training split. Full-trial GPFA trajectories are smoothed and use future samples; prefix inference is required for the documented causal-forecast information boundary.

Observation-space task templates are useful comparators for latent measurements. A better joint RFA/S1 template score can reflect shared task timing, count or scale differences; it does not establish coupling. Biological causal interpretation requires a separate evidential argument beyond descriptive geometry or prediction.

## Null models answer different questions

[ParallelAnalysis](../../+diagnostics/ParallelAnalysis.m) compares ordered covariance eigenvalues to rank-specific surrogate percentiles and retains consecutive leading exceedances. Independent within-trial circular neuron shifts preserve each waveform under periodic boundaries while altering relative timing; neuronwise trial shuffles within condition/length preserve task-locked response distributions but alter trial correspondence; independent-bin shuffles destroy temporal structure. None is universally the correct null or an animal-level significance test.

[eventShift](../../+metrics/eventShift.m) applies a common offset to all units within a dependence group, preserving population simultaneity while disturbing event locking. [shiftTaskEpochs](../../+metrics/shiftTaskEpochs.m) changes labels rather than observations. Controls must match the explanation being tested and preserve relevant dependencies.

## Evidence ladder

Software verification checks implementation contracts. Synthetic scientific controls test measurement meaning under specified generators. Real-data provenance, sampling and robustness establish whether the intended estimand is defensible in an application. Association, out-of-sample prediction and causation are distinct inferential roles. A P value for one metric and a nonsignificant comparator do not demonstrate superior explanatory value; use direct, justified comparisons and animal-level uncertainty where appropriate.

The [scientific validation matrix](../validation/scientific-validation.md) records what remains required, including negative and discordant results.

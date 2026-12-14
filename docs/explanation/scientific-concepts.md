# What “dynamics” and “validation” mean here

[Methods](../methods/index.md) · [Scientific questions](../science/questions.md)

“Dynamics” must name the measured property. Trajectory length describes extent along a sampled path; dispersion describes trial consistency around an event-aligned template; tangling compares local velocities at nearby states; effective dimensionality describes covariance participation; task decoding measures epoch information; shared variance describes a model covariance decomposition. They are complementary measurements, not independent proofs of one mechanism.

## Coordinates, scale and temporal structure

Distances and path lengths are translation/orthogonal-rotation invariant but scale with uniform gain. Session-radius normalization can remove global amplitude information; an invariant normalized score does not show preserved raw activity. A nonorthogonal transform can change geometry and PR. Fix or explicitly compare latent dimension, unit count, count transform, time window and alignment.

The common radius S is the square root of an equal-trial, duration-weighted centered population second moment, computed by [radius](../../+metrics/+internal/radius.m). Tangling's default epsilon is 0.1 × 2S²; under time dilation by b its velocity-based ratio scales by b^-2. Path length sums sampled segment lengths without an extra time-step factor; mean speed divides by duration. Derivatives use physical seconds, central differences and unavailable endpoints.

PR is trace(C)² / trace(C²). Empirical observed-population covariance, covariance of a truncated posterior trajectory, and fitted shared covariance C K0 Cᵀ are distinct targets. Standardizing neurons changes covariance to a correlation-like target. A small PR is not inherently impaired or healthy, and finite correlated samples do not supply automatic unbiased intrinsic dimension.

## Conditional description versus prediction

A metric of a full-data embedding is conditional on that fitted representation. Whole-trial split testing of a downstream decoder does not remove information already used to fit the embedding. Fully cross-validated representation learning must be inside each training split. Full-trial GPFA trajectories are smoothed and use future samples; prefix inference is required for the documented causal-forecast information boundary.

Observation-space task templates are useful comparators for latent measurements. A better joint (pooled-area) template score can reflect shared task timing, count or scale differences; it does not establish coupling. Biological causal interpretation requires a separate evidential argument beyond descriptive geometry or prediction.

## Null models answer different questions

[ParallelAnalysis](../../+diagnostics/ParallelAnalysis.m) compares ordered covariance eigenvalues to rank-specific surrogate percentiles and retains consecutive leading exceedances. Independent within-trial circular neuron shifts preserve each waveform under periodic boundaries while altering relative timing; neuronwise trial shuffles within condition/length preserve task-locked response distributions but alter trial correspondence; independent-bin shuffles destroy temporal structure. None is universally the correct null or an animal-level significance test.

[eventShift](../../+metrics/eventShift.m) applies a common offset to all units within a dependence group, preserving population simultaneity while disturbing event locking. [shiftTaskEpochs](../../+metrics/shiftTaskEpochs.m) changes labels rather than observations. Controls must match the explanation being tested and preserve relevant dependencies.

## Evidence ladder

Software verification checks implementation contracts. Synthetic scientific controls test measurement meaning under specified generators. Real-data provenance, sampling and robustness establish whether the intended estimand is defensible in an application. Association, out-of-sample prediction and causation are distinct inferential roles. A P value for one metric and a nonsignificant comparator do not demonstrate superior explanatory value; use direct, justified comparisons and animal-level uncertainty where appropriate.

The [scientific validation matrix](../validation/scientific-validation.md) records what remains required, including negative and discordant results.

## Participation ratio and parallel analysis

```matlab
X = cellfun(@sqrt,D,'UniformOutput',false);
[pr, info] = diagnostics.ParticipationRatio(X);
sharedPR = diagnostics.ParticipationRatio(model.loadings*model.loadings', ...
    struct('input','covariance'));
pa = diagnostics.options('parallelAnalysis');
pa.nShuffle = 500;
pa.null = 'circularShift';
pa.useParallel = true;
out = diagnostics.ParallelAnalysis(X,pa);
```

Diagnostics accept cells of neurons × bins, or a numeric **neurons × bins** matrix; transpose historical observations × neurons input explicitly. PR uses `trace(C)^2 / sum(C.^2,'all')` with scale protection, no eigenvalue floor, and an undefined result for zero variance. Invalid covariance matrices are rejected. Observed-population PR, model-shared PR and PR of truncated trajectories are different estimands. Standardization changes the target from covariance to correlation structure. PR remains a finite-sample descriptive estimator; no automatic correction treats autocorrelated bins as independent samples.

Parallel analysis keeps trial boundaries. Its nulls answer different questions:

- `circularShift`: shifts each neuron independently within each trial, preserving its waveform under a periodic-boundary assumption while disrupting relative timing. Nonstationarity and wrap boundaries can matter.
- `trialShuffle`: reassigns whole trials independently per neuron within condition and trial length. Supply `pa.conditions`. It preserves event-locked response distributions and tests excess trial correspondence; task-locked low-dimensional means remain in the null.
- `independentBins`: permutes each neuron's bins within each trial. This reference destroys temporal structure and is not sufficient as a temporal null.

Rank is the number of **leading consecutive** eigenvalues above their rank-specific null percentile, 95th by default. It is not a universal intrinsic dimension or animal-level significance test. Observed/null spectra and deterministic replicate substreams permit serial/parallel reproduction. Parallel execution is across CV jobs or surrogate replicates, with no nested pools. Small jobs may be faster serially.

## Before biological interpretation

After numerical tests, validate one real matched-unit animal across phases, then freeze cohort choices. Examine convergence/timescales, noise floors, latent stability, residual structure, sampling curves, rate/gain and noise controls, task composition and preprocessing. For complementary transfer, use `embedding.infer(preModel,postCounts,[],unitIds)` with original preprocessing and a separately held-out pre-session reference. Transfer and independent refits answer different questions.

Behavioural claims require animal-level effects, uncertainty, influence checks and animal-wise prediction where feasible. A significant neural change and nonsignificant local-activity change do not establish greater explanatory value for dynamics.

References: [GPFA](https://users.ece.cmu.edu/~byronyu/papers/YuJNP2009.pdf), [Neural Latents Benchmark](https://arxiv.org/abs/2109.04463), [few-shot validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC12779162/), [structured surrogates](https://www.nature.com/articles/nn.4617), [finite-sample dimensionality bias](https://arxiv.org/abs/2509.26560).

# Metrics implementation report

Baseline: repository commit `d54f05f` on `feat/diagnostic_improved`.
Implementation follows the supplied `NeuralEmbeddings_metrics_implementation_spec.md`
and extends the current framework. Metric version 1.0.0; input/result schema 1;
fitted-model schema 2 is retained. No real R03 data were fitted or analyzed for
this implementation, and no lesion effect or biological inference is reported.

## Delivered scope

| Priority / capability | Status and boundary |
|---|---|
| P0 cvPrediction | Implemented: nested whole-trial PCA/FA/GPFA hidden-neuron prediction, pooled SSE R², separate selection-only mode; FA/GPFA conditional joint-trial density. PCA density unsupported |
| P0 sharedVariance | Implemented for FA/GPFA and explicit compatible linear models; PCA covariance decomposition unsupported |
| P0 trajectoryDispersion | Implemented: duplicate-aware LOTO, trial-median then duration-mean, explicit radius and complete support |
| P0 tangling | Implemented: exact blocked r03CrossTrialV1, documented epsilon, physical derivatives, candidate provenance |
| P0 effectiveDimensionality | Implemented: latent occupancy, observed-population and model-shared covariance targets; ordinary PR only |
| P0 subspaceAlignment | Implemented: verified matched features, common observation metric, equal/unequal-rank geometry and matched-size refit reliability |
| P0 shared infrastructure | Implemented: input/model adapters, registry, result statuses, masks/weights/derivatives, folds, matched sampling, checkpoints, hashes, CSV/JSON/MAT exports and object integration |
| P1 flowPredictability | Implemented: direct-horizon nested ridge with mean/persistence/task-template baselines; retrospective and prefix-causal modes kept distinct |
| P1 taskPhaseDecoding | Implemented: explicitly named ridgeLeastSquares linear classifier, nested penalties, pooled balanced accuracy, explicit classes and label-shift controls |
| P1 eventConvergence | Implemented: fixed-window raw-dispersion log contrast, undefined zero dispersion, optional justified floor; automatic event-jitter pipeline deferred |
| P1 localFlowConsistency | Implemented: exact cross-original kNN, point/distinct-trial modes, speed/support diagnostics and separate velocity-label control |
| Additional trajectoryLength | Implemented as a new versioned metric; sampled path length, speed and normalization are distinct |
| P2 neighborhoodPreservation | Deferred; typed notImplemented |
| P2 biasCorrectedPR | Disabled pending compatible sampling design and pinned reference parity; typed notImplemented |
| P2 dynamicalSimilarity | Disabled pending pinned DSA backend and parity; typed notImplemented |

## Public API

```matlab
entries = metrics.registry();
in = metrics.input(Z,timeSeconds,metadata);
in = metrics.fromEmbedding(model,inference,counts,timeSeconds,metadata);
in = NE.metricInput(metadata);
adapter = metrics.modelAdapter(model);
result = metrics.evaluate(in,name,options);          % or name/value pairs
[result,valid] = NE.computeMetrics(name,options);    % new names
sampling = metrics.matchedSampling({pre,post},names,options);
reliability = metrics.subspaceStability(pre,post,options);
[shifted,manifest] = metrics.shiftTaskEpochs(in,seed);
manifest = metrics.export(results,newDirectory);
states = embedding.inferCausal(model,counts,unitIDs);
density = embedding.predictiveLogDensity(model,counts,observedUnitMask);
```

The complete inventory, `CHANGED_FILES.md`, was never committed. Core additions
are in `+metrics`, with narrow extensions to `+embedding/crossValidate.m`,
`predictionScore.m`, the `NeuralEmbedding` methods and the existing test runner.
The count backend's character-vector method conversion was corrected so 'PCA'
does not become three separate method characters. Full model parameters and
pre-existing preprocessing repairs are preserved. [DECISIONS.md](DECISIONS.md)
records contract choices and conflicts.

## Validation and reproducibility

MATLAB **24.2.0.2923080 (R2024b) Update 6**, PCWIN64, Windows 11 build 26200;
Intel Core Ultra 9 185H, 16 cores / 22 logical processors, approximately 32 GiB
installed RAM. Parallel tests use two process workers. No new external estimator
dependency was installed. Published GPFA backend notices remain intact.

The acceptance suite contains **58 tests**, including all 18 existing embedding
regression tests. The final installed-repository results and source fingerprint
are retained alongside the installation record. A prior false skip in the
parallel test was fixed by converting MATLAB's numeric licence flag to logical;
the actual serial/parallel calculation was then tested. Intermediate failures
and logs remain in the staging workspace; final counts refer only to the final
source and installed-repository run.

From the repository root, in MATLAB:

```matlab
addpath(pwd); addpath(fullfile(pwd,'tests')); addpath(fullfile(pwd,'examples'));
r = run_all('a_new_validation_directory');
assert(all([r.Passed]));
metrics_synthetic('a_new_synthetic_export_directory');
characterize_metrics('a_new_characterization_directory');
benchmark_metrics('a_new_benchmark.mat');
```

Actual invocation uses MATLAB `-batch` with this sequence and a log file. CSV/MAT
test results preserve names, durations, passed/failed/incomplete flags. Synthetic
exports preserve full models, inputs' identity hashes, resolved configurations
and result/status tables. Core exact identities use absolute tolerances from
1e-12 to 1e-8 depending on conditioning and matrix inversion. Fitted pipelines
use deterministic seeds; serial/parallel comparisons use 1e-10 tolerance and
exact draw-ID/manifest equality. Monte Carlo checks use multiple fixed seeds and
broad effect-size bounds, not per-seed P-value requirements.

### Test mapping and interpretation

| Contract | Tests / evidence |
|---|---|
| CV-01–06 | Existing masked-prediction test; testNestedPrediction, testFoldOriginalIdentity, testNegativePrediction, FA/GPFA analytic conditional Gaussian density and exact posterior tests; unsupported CCA check |
| SV-01–05 | testSharedCovariance and testSharedBoundariesAndWeights: 0.25 fixture, zero/one limits, compatible latent reparameterization, coordinate guard, trace vs per-neuron weighting |
| TD-01–06 | testDispersionAlgebra, testGeometryInvariance, testOriginalIdentity; centered templates avoid fake positive dispersion from identical-trial summation roundoff |
| TG-01–08 | Double-loop reference, chunk parity, coordinate/time scaling, duplicate masks, constant velocity, absent-candidate tests; positive-epsilon behavior follows the explicit reference fixture |
| PR-01–06 | Existing PR algebra plus testPRTargets and testDimensionAndAnisotropy: zero/indefinite covariance, rank changes and covariance target metadata |
| SS-01–07 | testSubspaces, testAnglesMatchingAndConstraints and testSubspaceReliability: analytic angles, subset distance, feature permutation, imposed equality and all split IDs/counts |
| FP-01–07 | Future corruption through PCA/FA/GPFA adapters and complete causal metric; noiseless linear recovery, six-seed independent noise vs training-mean baseline, boundary/gap guards; rollout mode explicitly unsupported |
| TP-01–06 | Separable/chance fixtures, missing classes, full-pipeline training-boundary and ordering checks, and vacuous-label-shift rejection |
| EC-01–04 | Analytic contraction/stationarity/expansion, coordinate invariance and zero-dispersion tests |
| EC-05–06 | Automatic event-jitter/refit surrogate workflows are deferred, so no parity or test-pass claim is made for them |
| LF-01–08 | Parallel/opposite velocity fixtures, independent brute-force neighbors/cosines, deterministic cross-original representatives, insufficient/zero-speed support, and eight-seed velocity-label characterization |
| SYS-01–12 | Serial/parallel sampling, ordering/folds, block parity, changed masks/options, export round-trip/nulls, typed capability failures, causal corruption, row IDs, RNG, indefiniteness, trial gaps and migration tests |
| P2 NP/BC/DSA | No enabled estimator; reference/parity tests intentionally deferred rather than passed using a proxy |

These are implementation and simulation checks. They are not published-code
parity for the exact Russo analysis, corrected PR, NLB competition scoring,
trustworthiness or DSA. FA/GPFA conditional predictions/densities are compared
with independently assembled Gaussian matrix formulas, including temporal
covariance for GPFA. Tangling and local flow are compared with small explicit
reference loops. Bibliography is in [REFERENCES.md](REFERENCES.md).

## Synthetic characterization and performance

The documented synthetic export evaluates all ten P0/P1 metrics successfully.
The contraction fixtures yield -0.9875, 0 and +0.9875 for rates -1, 0 and +1
under their sampled windows, with numerical error near machine precision.
On the circular-flow fixture, local agreement is approximately 0.9990; the eight
state-fixed velocity shuffles span approximately -0.111 to +0.067. This control
does not represent a realizable alternative trajectory. Eight-seed noise
characterization curves are exported without imposing a universal monotonic
noise claim. No synthetic statistic is promoted to a biological conclusion.

The exact benchmark uses 12 trials x 128 samples x 4 dimensions (1,536 samples;
1,512 central-derivative queries), warmed code, and block sizes 16, 128 and 256.
Observed wall times in the staging acceptance run were approximately 0.09–0.13 s
for tangling and 0.75–0.81 s for local flow. Values agreed across block sizes.
The final installed-source benchmark is exported separately with its measured
times; these timings are hardware/run dependent.

Memory is measured with Windows `System.Diagnostics.Process.PeakWorkingSet64`:
the **process-lifetime working-set high-water mark**, including MATLAB startup
and earlier calls, approximately 2.28 GB during that benchmark. This is not an
isolated kernel allocation estimate. The algorithmic bound is O(blockSize x
nPoints) per pair matrix, with no nPoints x nPoints x nDimensions tensor. Exact
local-neighbor sorting remains quadratic or worse in total work; repeated exact
GPFA prefix inference is costly for long trials. No approximation is enabled.

## Boundaries and migration

Read the metric-specific pages for formulas, units, defaults, support policies,
invariances, complexity and interpretation. Missing count bins, irregular grids,
unverified matches, unsupported nonlinear models and non-RBF GPFA capabilities
are not silently approximated. P1 representation dimension is fixed externally;
ridge selection is nested. Across-animal prediction and animal-level confidence
intervals remain downstream tasks. Event-jitter inference requires separately
defined anchors/support and is not automatically supplied. Optional P2 backends
have no pinned revision because none is adopted.

Existing Arclength/Alignment/DPrime calls and legacy M values are preserved.
Canonical results live in MetricResults with new names/version/hash keys.
Loading-only historical models fail with a refit migration message; raw counts
and validated stable row identities can still be reused. JSON nonfinite values
are standard null with status, and MAT retains NaN. Existing exports are never
overwritten. Checkpoint resume rejects changed input/configuration/source;
failed draws are preserved without an automatic retry. Recompute derived
results for the new metric version rather than relabelling legacy outputs.

The unfilled R03 configuration template identifies the remaining scientific
decisions. Those choices and any biological run are outside this implementation
request. No private neural data were uploaded, published or transmitted.

## Final installed-repository verification

**58 passed, 0 failed, 0 skipped**, including actual two-worker parallel
resampling. All 82 initially installed files were checked against the installation
SHA-256 manifest before this documentation-only finalization. The tested dispatcher
was `C:\Users\fedba\Documents\MATLAB\NeuralEmbedding\+metrics\evaluate.m`. Tested source fingerprint:
`6d531966a666a292e19f6671736c5aac8495bd6a6b99878910575ca12593dc7d`.

The installed benchmark measured tangling at 0.097–0.117 s and local flow at
0.752–0.906 s for the documented 1,536-point fixture. Process-lifetime peak working
set reached approximately 2.255 GB; the measurement includes MATLAB and earlier
calls and is not an isolated kernel allocation. All three block sizes gave the
same values within the declared 1e-10 tolerance.

Portable verification records are included here:

- [Test results](validation/test_results.csv)
- [MATLAB environment and source revision](validation/environment.json)
- [Hardware](validation/hardware.json)
- [Benchmark measurements](validation/benchmark.csv)
- [All ten synthetic metric results](validation/synthetic_summary.csv)
- [Synthetic export manifest](validation/synthetic_manifest.json)
- [Noise characterization](validation/noise_characterization.csv)
- [Velocity-label control](validation/velocity_control.csv)
- [Analytic contraction checks](validation/contraction.csv)
- [Verification record and file hashes](validation/verification_record.json)

The complete MAT results, resolved JSON configurations, per-time/trial/unit/fold
CSVs and final MATLAB log remain at `C:\Users\fedba\.codex\.chatgpt-projects\g-p-6a9ac1cf7b6c81a48e15d4c4048a0820\outputs\metrics_implementation\installed_validation` (log in its parent).
Only synthetic fixtures were used. Documentation packaging after verification
does not alter the tested MATLAB source.

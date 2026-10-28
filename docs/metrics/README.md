# Versioned neural dynamics metrics

This layer implements the supplied metrics specification inside the existing
`+metrics` package and the `NeuralEmbedding` object. It uses the revised
`embedding.fit` / `embedding.infer` backends. It does not create an alternative
embedding framework or conduct animal-level lesion inference.

## Start here

```matlab
addpath('C:\Users\fedba\Documents\MATLAB\NeuralEmbedding');
NE.aMask = "RFA";                    % one fitted area at a time
input = NE.metricInput(metadata);    % explicit phase/IDs/epochs as needed
result = metrics.evaluate(input,'tangling','Window',[-1 1]);
[result,valid] = NE.computeMetrics('effectiveDimensionality');
% Canonical results are also retained in NE.MetricResults.
metrics.export({result},'a_new_output_directory');
```

Run `examples/metrics_synthetic.m` for an end-to-end example with all ten P0/P1
metrics. `custom/r03_metrics_config.m` is an unfilled scientific configuration
template in the ignored local folder; run `setupNeuralEmbedding` to enable it. Its counts, windows, dimensions and task labels must be prespecified.
No real R03 analysis is run by either file.

## Contracts

`metrics.input(Z,timeSeconds,metadata)` accepts **time x dimension** trial cells.
The count backend still uses **neuron x time** count cells. The explicit
`metrics.fromEmbedding(model,inference,counts,timeSeconds,metadata)` adapter
handles this transpose and records the saved orthonormal observation geometry.
Metadata requires AnimalID, SessionID, Phase, Area, ConditionID, TrialID,
coordinates and preprocessing. OriginalTrialID and GroupID default visibly to
TrialID. Supply them explicitly for copies, overlapping windows or repeated
acquisition groups. Bootstrap TrialID copies remain unique while preserving
OriginalTrialID. Unit IDs are scoped to the animal; comparisons require validated
matching rather than merely equal integers. TaskEpoch labels and event metadata
are explicit inputs, never guessed from outcomes or time indices.

`NE.metricInput` applies the saved schema-2 model to the current selected counts;
it never refits. Phase is `unspecified` unless supplied through metadata or
`NE.Meta.MetricMetadata`. Original row IDs are named `row1`, `row2`, etc. in this
object adapter; override them with acquisition IDs where available. Existing raw
objects can remain data sources, but old loading-only fits must be refitted.
Changing preprocessing/binning after fitting requires a matching model.

Geometry requires one animal/session and one condition unless PoolConditions is
explicit. Common-grid metrics do not interpolate. Other trajectory calculations
can use ragged regular trial grids. Derivatives use physical seconds, central
differences, unavailable endpoints and separate valid segments. Additional
smoothing is explicit and supported only in tangling/local-flow calculations;
it is zero by default. No derivative, smoothing or forecast pair joins trials.

Within each trial, rectangular-bin duration weights sum to one before equal-trial
averaging. Quantiles use the **inverse weighted ECDF**: the smallest ordered
value whose cumulative weight reaches p (8*eps cumulative tolerance). In
particular, the median of an even equally weighted sample is the lower central
observation, not MATLAB's midpoint convention. This convention is shared by
dispersion, tangling and local flow.

The radius is a population second moment: S²=sum_i w_i ||z_i-mu_w||². It is not
an unbiased sample variance. Raw and normalized quantities stay separate.
referenceRadius requires a frozen positive S, referenceIDs and referenceWindow.
No arbitrary epsilon rescues a zero denominator. Tangling's default epsilon is
0.1*2*S²; it is not a general numerical floor.

## Results, validity and provenance

Every result has name/version/schema/category/methodStatus, status/valid/value,
estimates, optional byTrial/byTime/byUnit/byFold/byResample tables, counts,
resolved parameters, coordinates, normalization, selection, evaluationScope,
fitProvenance, randomness, diagnostics, warnings and references. Status is one
of ok, partial, insufficientData, unsupported, numericalFailure or notImplemented.
Only a defined requested primary gets valid=true. Default MinCoverage=1 rejects
incomplete support; its finite partial estimate remains labelled in estimates.
Exclusions, requested/valid rows and failed folds/draws remain visible. Numerical
validity does not validate a biological interpretation.

SHA-256 fingerprints include MATLAB serialization of input, model, resolved
options, version, source-code content revision, masks/identities, coordinate
policy, seeds and split information. MATLAB version is recorded because binary
serialization is not a cross-version interchange hash. File timestamps only
accelerate detection of code changes; code content determines the revision.
The object replaces a saved entry with the same key and appends distinct keys;
it never reuses an old legacy M value as a canonical result. Two recently used
point maps/derivative arrays are cached; pairwise distance matrices are not.

`metrics.export` writes the complete MAT results, a long-form summary CSV,
separate time/trial/unit/fold/resample CSVs, resolved configuration JSON and a
run manifest. JSON uses standard null for nonfinite values with status/reason;
MAT retains NaN. Empty optional tables are legitimate. Existing nonempty export
directories are locked against overwrite. Plots should consume these outputs.

## Prediction and sampling

cvPrediction always refits training preprocessing and uses hidden-target neural
inference. flowPredictability and taskPhaseDecoding default to
conditionalOnSuppliedEmbedding; fullyCrossValidated refits inside every split.
Causal forecasting additionally requires observation-prefix inference. Complete
animals must be held out for across-animal prediction, which this within-session
library does not implement. A fixed supplied embedding cannot be relabelled as
fully cross-validated geometry.

```matlab
options = struct('TargetUnitCounts',[20 40], 'TargetTrialCounts',[20 40], ...
    'Dimension',3,'Method','GPFA','NResamples',100,'Seed',1, ...
    'CheckpointFile','sampling_checkpoint.mat');
sampling = metrics.matchedSampling({pre,post}, ...
    ["effectiveDimensionality","tangling"],options);
reliability = metrics.subspaceStability(pre,post,options);
```

Each input to sampling is a single selected condition/session. The same matched
unit identities are used within a paired draw. Unit changes always require
refitting the observation model; deleting latent coordinates is prohibited.
Conditional scope allows trial resampling only. `OutcomeQuotas` explicitly names
an alternative matched-composition analysis; empty quotas retain the natural
mixture. A quota table has Outcome and NTrials columns summing to TargetTrialCounts.
For subspaceStability, trial count means **per half**. Training unit filtering
that removes a requested matched feature or dependence-group overlap between
halves invalidates that draw rather than changing the comparison silently.

Threefry local substreams are indexed by draw ID. Global RNG state is preserved.
Optional parfor batches contain eight draws; only the client writes checkpoints.
Resume checks input/configuration identity and schedules only unfinished draws.
Failures remain saved and are **not automatically retried**. Set a new output
checkpoint for a changed configuration. Draw distributions/paired contrasts are
technical sensitivity, not animal-population confidence intervals. No lesion
P values, biological endpoint selection or multiplicity adjustment is performed.

## Compatibility, limits and reference status

Existing Arclength, Alignment and DPrime calls retain their legacy return values
and M storage. New trajectoryLength and subspaceAlignment names have separate
definitions/versioned results. The legacy Tangling.m script measures a tangent
angle quantity and is not called by the new tangling dispatcher. Legacy saved
results are not converted or relabelled. Model schema remains 2; canonical input
and result schema are 1. The optional P2 neighborhoodPreservation, biasCorrectedPR
and dynamicalSimilarity entries return notImplemented; no proxy or dependency
download occurs.

There are exact algebraic/brute-force checks and synthetic characterizations,
not published-code parity for Russo tangling, corrected PR, masked
trustworthiness or DSA. Supported covariance/inference backends are PCA, FA and
RBF GPFA, with PCA covariance/density limitations stated in its result. Irregular
grids, missing count observations, unverified cross-animal matching, general
online GP kernels, nonlinear embeddings and automated event-jitter inference
are not silently approximated. Technical restrictions and measured test status
are in [IMPLEMENTATION.md](IMPLEMENTATION.md).

Metric pages: [cvPrediction](cvPrediction.md), [sharedVariance](sharedVariance.md),
[trajectoryDispersion](trajectoryDispersion.md), [tangling](tangling.md),
[effectiveDimensionality](effectiveDimensionality.md),
[subspaceAlignment](subspaceAlignment.md), [flowPredictability](flowPredictability.md),
[taskPhaseDecoding](taskPhaseDecoding.md), [eventConvergence](eventConvergence.md),
[localFlowConsistency](localFlowConsistency.md), [trajectoryLength](trajectoryLength.md).

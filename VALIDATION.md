# PCA / FA / GPFA: revised analysis contract

For the current session-array entry point, use
[validateNE and extract.fromNE](docs/how-to/validation-workflow.md).
R03 adapters retain their signatures and delegate to that generic coordinator.
Its [new implementation](docs/project/NE_PIPELINE.md) is awaiting MATLAB runtime
verification; historical results in this document keep their original scope.

Regenerate old fits and downstream metrics. A saved loading matrix cannot be upgraded into a GPFA model. The new R03 entry point returns explicit model records and validation outputs, rather than legacy `NeuralEmbedding` handles.

The primary R03 analysis fits each animal × session × area independently, with matched units and balanced trial counts. Refitting gives each session an opportunity to learn its own representation. A reproducible deficit after refitting supports reduced neural predictability, subject to controls for rates, noise, task composition, sampling and scale. Dimensionality and trajectory extent do not have an intrinsically healthy direction.

## Setup and tests

Use `installNeuralEmbedding` for dependency installation on MATLAB R2024a–R2026b;
see [installation and compatible Python versions](INSTALLATION.md).

MATLAB R2024b is the development environment. Statistics and Machine Learning Toolbox supplies percentile calculations. Parallel Computing Toolbox is optional for analysis and required by the serial/parallel equivalence test. The vendored Yu et al. GPFA implementation supplies exact inference and EM, with repaired integration, likelihood checks and covariance accumulation.

Hashing requires [DataHash](https://github.com/stefanopradella/DataHash) 1.9.0
or later, which runs without Java. On R2026b or later, run
`mpminstall("datahash")`. On R2024b, install `DataHash.mltbx` from the DataHash
release or add its standalone `DataHash.m` to the MATLAB path. Its MEX accelerator
is optional. `setupNeuralEmbedding` does not download dependencies. File hashes
remain SHA-256 of raw bytes; data hashes retain MATLAB serialization and remain
release-specific. The package also records processor counts without Java.

```matlab
root = 'C:\Users\fedba\Documents\MATLAB\NeuralEmbedding';
addpath(root);                 % do not recursively add package directories
addpath(fullfile(root,'tests'));
results = run_all(fullfile(tempdir,'NeuralEmbedding_tests'));
```

## Fitting and inference

`D` is a column cell array of trials. Each trial contains **neurons × time bins of nonnegative integer spike counts**. Row identity and order must agree across trials. Unequal trial lengths are supported. Numeric neurons × bins or neurons × bins × trials arrays are also accepted. Do not pass rates, smoothed data, z-scores or already square-root-transformed observations.

```matlab
p = embedding.options();
p.binWidthMs = 20;
p.dimension = 3;
p.unitIds = matchedUnitIds;
p.nStarts = 2;
[model, fit] = embedding.fit(Dtrain,'GPFA',p);
assert(model.fitDiagnostics.converged);
test = embedding.infer(model,Dtest,[],matchedUnitIds);
save('gpfa_fit.mat','model','fit','test','-v7.3');
```

Supported methods are PCA, FA and GPFA. Defaults use square-root counts without per-neuron standardization. Training alone determines centring, optional scale and unit filtering. Constant units and explicitly configured low-rate units are excluded with a recorded mask; no synthetic spikes are inserted. Changing a test batch does not change preprocessing.

`smoothWidthMs` is Gaussian standard deviation in milliseconds, applied within each trial for PCA only. FA and GPFA reject nonzero presmoothing. GPFA learns temporal covariance using whole trials without hidden segmentation. Quantitative trajectories have no post-hoc latent z-scoring or smoothing.

Models retain input/retained unit IDs, preprocessing, full parameters, native and orthogonal loadings, coordinate transform, spectra, seed, iteration histories, restart diagnostics, noise-floor indicators, GPFA timescales and MATLAB version. Converged starts are preferred by likelihood. If all valid starts reach their iteration limit, the returned model is explicitly unconverged and must not supply downstream metrics. Numerical failures are errors, never zero trajectories.

`nativeLatent` and `latent` obey `C*x = Corth*xOrth`. FA/GPFA return per-bin posterior covariance in orthogonal coordinates. `prediction` is in transformed observation units with centring/scaling undone: square-root counts by default, **not firing rate**. GPFA posterior smoothing uses observations on both sides of a time point and is not a causal forecast.

PCA `cumulativeVariance` describes its full training covariance spectrum. FA/GPFA describe cumulative model-implied shared covariance divided by total model-implied covariance, generally ending below one. These quantities are not interchangeable. GPFA posterior-mean covariance is not the model's shared covariance.

The `NeuralEmbedding` class delegates PCA/FA/GPFA to this API and serializes models and cached trajectories without recomputation on load. `Model` exposes the records. `P` supplies raw binned counts; `S` remains a separate display/legacy path. Prefer the functional API for quantitative work. Set `BinWidth` and `PreKern` in milliseconds; constructor `fitOptions` uses `embedding.options` names and milliseconds. If its bin width is omitted, the input sample width is preserved. `Reproject=true` fits a contiguous `tMask` interval and infers the full trial; `TrialTime` then covers the full inferred interval. A GPFA loading transpose is not a GPFA inference operator. CCA, old metric helpers and diagnostics outside the documented path have not been validated by this revision.

## Held-out validation

```matlab
cv = embedding.crossValidate(D,["PCA","FA","GPFA"],[1 2 3 4 6], ...
    struct('outerFolds',3,'innerFolds',3,'foldMode','blocked', ...
    'groupIds',trialGroups,'fitOptions',p,'useParallel',true));
disp(cv.summary)
```

Outer folds hold out whole trial groups. Inner folds select dimension through leave-one-neuron-out prediction on separate validation trials. Target-neuron loadings use training observations; withheld test values never enter the inference predicting them. PCA uses least-squares inference from observed loading rows; FA/GPFA use conditional posterior inference. Unfittable or unconverged candidates are ineligible. Exact ties choose the smallest rank. Candidate errors, folds and fitted outer models are saved.

Every method predicts the **same unsmoothed transformed-count target**. MSE and predictive R² are reported against a training-only constant response and, for equal-length aligned trials, a training-only event-locked mean. Negative R² is valid. Tuning averages fold MSE equally; scores also retain squared error and observation counts. Overlapping windows must share a group ID. Blocked folds follow input order, so supply trials chronologically. These scores measure within-session neural prediction, not behavioural prediction across animals.

`embedding.selectDimension` tunes a final full-data descriptive fit. Its tuning loss is not an unbiased performance estimate; use outer-fold scores. Bin width and PCA smoothing are fixed per run. Prespecify them or add a correctly nested search before comparing predictive performance; choosing them on outer-fold results reuses the test data.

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

## Revised R03 entry point

For the supplied `NE_prepost_gpfa.mat`, use:

```matlab
setupNeuralEmbedding; % enables the ignored custom/ study files
edit custom/run_R03_NE_workflow_latest.m
% Edit repository/data/output paths and the declared measurement settings.
% Run sections in order; review validation before enabling geometry/metrics.
```

The old `run_R03_embedding_validation` wrapper was archived outside the checkout.
See [current workstation entry points](docs/how-to/r03-workstation.md), including
the separate software/GPFA validation launcher. The main workflow loads `NE_`
and imports original counts and stored identities through
`extract.fromNE`; missing IDs remain labelled row placeholders. The historical
pilot object was documented as 44 sessions from 11 animals, with 96–172 units per
animal and 1-ms samples from −2 to 1.999 s. Counts are cropped and summed into the
requested bins; times are derived from the stored grid. Old fitted parameters,
display smoothing and masks are not reused.

The historical object lacks audited acquisition timing/identity. Stored or
generated labels alone do not establish independent windows or chronology, so
validation remains provisional. For an audited run, supply keyed `cfg.splits`
with the appropriate split registries and set `cfg.provenancePolicy='verified'`.
Changing a caveat string or assigning group labels alone does not pass that gate.
Stored conditions remain verbatim; outcome composition is not balanced automatically.

For a fresh extraction from the nigeLab tank, the alternative interface is:

```matlab
setupNeuralEmbedding; % enables the ignored custom/ study files
cfg = r03Config();
cfg.animals = "A37";  % illustrative; choose pilot by availability, not effect
cfg.useParallel = true;
cfg.sessionInfo = readtable('session_info.csv','TextType','string');
unitMap = readtable('validated_unit_map.csv','TextType','string');
run = buildNEobject_R03LesionStudy_revised(tankObj,unitMap, ...
    'C:\Users\fedba\Work\Projects\R03\Lesion\Results\Dynamics\EmbeddingValidation_pilot',cfg);
```

Use a new output directory. Defaults: 20-ms bins, −1 to +1 s around `GraspStarted`, RFA and S1 separately, ranks `[1 2 3 4 6 8]`, three outer and inner blocked folds, two starts and 500 circular-shift surrogates. These are starting settings, not biologically validated choices. The tank adapter keeps stereotyped trials with exactly one alignment event and a full acquisition window, and groups overlapping windows. The data location and animal/session extraction follow the original `buildNEobject_R03LesionStudy`.

The explicit `unitMap` table has `animal`, `session`, `unitId`, `channel`, `cluster`, `area`. IDs must be validated across sessions within an animal; channel/cluster identify that session's source. The session key is `block.Meta.ExpPhase`. `cfg.sessionInfo` has `animal`, `session`, `phase` (`Pre`/`Post`), `recordingStartSec`, `recordingEndSec`. Bounds use the same clock as spikes/events and must not be inferred from the first/last spike. Only explicitly listed sessions are included.

Alternatively pass normalized session structures as input and `[]` for `unitMap`. Required fields: `animal`, `session`, `phase`, `counts`, `time` (bin centres, seconds), `binWidthMs`, `unitIds`, `area`, `trialIds`, `groupIds`. Optional `conditions` has one trial-population label per trial and is required by this runner for `trialShuffle`. Supply experimental conditions explicitly; the tank adapter does not infer them.

`embedding.binSpikes` takes one timestamp vector per mapped unit, preserving silent rows and excluding the right window endpoint. `NeuralEmbedding.makeSparseTrain` requires explicit `unitOrder` as its sixth argument for the same reason.

The runner intersects matched IDs across an animal's included sessions and samples equal trial counts while preserving chronology and a selection audit. It balances total counts, not outcome composition. Review the intersection and use repeated subsampling and condition-balanced sensitivity runs before biological claims. The animal remains the biological replicate.

Outputs include locked inputs/configuration/selection audit, SHA-256 source/binary manifest, per-session/area MAT files, complete nested-CV records, final selected models/inference, observed-population PR, surrogate spectra, `validation.csv` and `run.mat`. Inspect each record's `error`, each final model record's `error`, convergence flags and `inputCaveats`. A saved file does not imply a successful fit. No length, dispersion or impairment associations are computed at this stage.

## Before biological interpretation

After numerical tests, validate one real matched-unit animal across phases, then freeze cohort choices. Examine convergence/timescales, noise floors, latent stability, residual structure, sampling curves, rate/gain and noise controls, task composition and preprocessing. For complementary transfer, use `embedding.infer(preModel,postCounts,[],unitIds)` with original preprocessing and a separately held-out pre-session reference. Transfer and independent refits answer different questions.

Behavioural claims require animal-level effects, uncertainty, influence checks and animal-wise prediction where feasible. A significant neural change and nonsignificant local-activity change do not establish greater explanatory value for dynamics.

References: [GPFA](https://users.ece.cmu.edu/~byronyu/papers/YuJNP2009.pdf), [Neural Latents Benchmark](https://arxiv.org/abs/2109.04463), [few-shot validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC12779162/), [structured surrogates](https://www.nature.com/articles/nn.4617), [finite-sample dimensionality bias](https://arxiv.org/abs/2509.26560).


### Local study files (configuration segregation)

R03 presets, adapters and orchestration now live in the ignored `custom/`
directory; see [CUSTOMIZATION.md](CUSTOMIZATION.md). Calls are `r03Config`,
`r03FromNE` and `r03FromTank`, rather than members of the library `embedding`
package. A fresh checkout does not include private study files. The core test
suite is independent of them. After `setupNeuralEmbedding`, run the moved
synthetic R03 integration checks with:

```matlab
runtests(fullfile('custom','tests','testR03Study.m'))
```

R03 runs save resolved configuration, the code manifest and top-level local
MATLAB scripts under their new output directory's `custom_source/` folder.

## Fit quality and CV gating (added 2026-12-01, not executed)

Authored without MATLAB access. Status: **implemented, not run**. Required
before use: `runtests('tests/testFitQuality.m')` and the full suite; synthetic
calibration of `default-v1` thresholds (sensitivity and false-positive rate per
backend and bin width); a workstation check that `gpfaBackend.minTimescaleMs`
fits are accepted at a useful rate. Default `crossValidateGPFA` selection now
requires quality-passing folds; `quality.policy = "none"` restores earlier
behaviour. GPFA CV checkpoint plans change. See
[docs/methods/fit-quality.md](docs/methods/fit-quality.md) and
[ADR-0006](docs/decisions/ADR-0006-fit-quality-and-cv-gating.md).

## Framework and archive

Use `datareader.read` for count trials with validated metadata and `datareader.trials` for count-only normalization. `embedding.options` and `embedding.cvOptions` replace reflective parameter loading. See [ARCHITECTURE.md](ARCHITECTURE.md). Unsupported helpers, the old reader dispatch and multiset paths are in [deprecated/](deprecated/README.md), outside the runtime path.

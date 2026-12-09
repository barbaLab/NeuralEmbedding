# Optional GPFA trajectory backends

These methods reconstruct single-trial population trajectories through
`embedding.fit`, `embedding.infer`, and `NE.findEmbedding`. They add no R03
biological conclusion and do not change existing PCA, FA or GPFA fits.

| Method | Implementation | Coordinates and model |
|---|---|---|
| `GPFA_BLOCKINV` | [BlockInverseGPFA](https://github.com/DrugowitschLab/BlockInverseGPFA), b2609df108e4a5bb2ba339ac13082813d38bc66a | Classical Gaussian GPFA, exact posterior inference with block inverse reuse; orthonormalized posterior mean |
| `GPFA_MGPLVM` | [mgplvm-pytorch](https://github.com/tachukao/mgplvm-pytorch), 497eac61b39bbb8726b61633f6d0019fb7d21a28 | Euclidean Gaussian Bayesian GPFA, circulant variational GP posterior, linear Bayesian observation mapping, ARD; native posterior mean ordered by descending prior scale |
| `GPFA_FREQUENCY` | [fast-mDLAG](https://github.com/egokcen/fast-mDLAG), 50ca037309fbf04dc8b5cd04f95bf5c82a0ba92a | Approximate frequency-domain Bayesian GPFA, one group, zero fixed delays; orthonormalized frequency posterior converted through upstream `freq2time_mdlag` |

BlockInverse attribution: Brooks M. Musangu and Jan Drugowitsch, optimized
block-inverse GPFA implementation; classical model: Yu et al. (2009).
bGPFA: Jensen, Kao, Stone and Hennequin, *Scalable Bayesian GPFA with automatic
relevance determination and discrete noise models*, NeurIPS 2021.
Frequency method: Gokcen, Jasper, Kohn, Machens and Yu, *Fast multigroup Gaussian
process factor models*, Neural Computation 37, 1709–1782 (2025).
See upstream citation files and [notices](../../THIRD_PARTY_NOTICES.md).

## Observation and trial contract

Input is the existing NE count API: raw nonnegative integer counts in
units-by-time matrices, one cell per trial, or the equivalent numeric 3-D array.
The training-only preparation applies the explicitly resolved NE options:
default square-root transform, mean subtraction, optional standardization,
and existing constant/rate-based unit filtering. Unit masks and original/retained
IDs are saved. No backend adds smoothing, binning, rate conversion, padding,
truncation or trial concatenation into a continuous GP. A joined transfer array
always travels with exact trial lengths.

BlockInverse accepts unequal lengths. bGPFA and frequency GPFA reject them.
All outputs retain the requested dimension and ordered trial-cell slices,
dimensions by bins. The object adds its explicit training trial IDs. Standalone
fits preserve cell positions and unit IDs; they cannot invent trial identities.

Backend options are nested in `p.gpfaBackend`, validated by
`embedding.options` (also alone, as section `"gpfaBackend"`). Main options (`dimension`, `binWidthMs`,
`transform`, `standardize`, `seed`, `maxIterations`) retain their meanings.
Optional backends require `nStarts=1`; independent fits can be orchestrated
explicitly. Classical numerical solver overrides do not apply.

- BlockInverse: `tolerance`, `maxIterations`, `minVarFraction`, `verbose`;
  `useCutTrials=false` by default. The pinned default RBF starts at 100 ms with
  fixed GP noise .001. Nondefault `startTauMs/gpNoise` are rejected for this
  backend, rather than silently ignored. Full observation covariance rank is
  required upstream. Inference recomputes posterior means using final fitted
  parameters, avoiding upstream's cached pre-final-M-step latents.
- bGPFA: `device='auto'` selects CUDA if available; `cpu` forces CPU and
  `cuda`/`cuda:N` require CUDA. `precision='float64'` is the default on every
  device; `float32` is explicit. `learningRate=.05`, `mcSamples=5`,
  `burnin=100`, `ard=true`; `startTauMs` sets the initial GP timescale.
  Gaussian likelihood only. EM tolerance/noise-floor options do not control
  variational optimization. A short EM-style budget can be inadequate; the
  usage example uses 500 steps. No automatic rank selection occurs.
- Frequency: native CPU double precision; RBF initialization uses
  `startTauMs/gpNoise`. `tolerance`, `maxIterations`, `minVarFraction` apply
  to variational EM. `taper='none'` follows the upstream generic demo.
  Explicit `'hamming'` calls upstream mean/variance-preserving tapering on
  training observations only and requires Signal Processing Toolbox.
  Trajectories are inferred from the original prepared observations.
  Pruning is disabled; delays remain zero.

`ardThreshold=.01` defines an **effective-dimension diagnostic**: count scales
at least that fraction of the largest scale. bGPFA uses prior scales; frequency
uses inverse square roots of ARD precisions. This threshold is descriptive and
is not a validated rank estimator or classical cross-validated GPFA dimension.

## Saved state and inference capabilities

Models remain MATLAB schema-2 value structs. No Python handle, pickle,
checkpoint path or live GPU object is required to save/load them.
BlockInverse retains numeric loading/noise/mean/kernel/rotation state.
Frequency retains the upstream value struct. bGPFA retains its numeric
generative state (`backendState`: loading-posterior mean/factor, scales,
likelihood noise, GP timescale, ARD order) plus its training trajectories and a
hash of the ordered training counts. It does not serialize an optimizer or the
per-trial training posterior as a reusable model.

### Fit, infer, score and predict

NE owns four operations with fixed semantics; the external packages own their
backend mathematics.

| Operation | Function | Meaning |
|---|---|---|
| fit | `embedding.fit` | Estimate every population parameter, preprocessing statistic and hyperparameter from training trials only. |
| infer | `embedding.infer` | Estimate only the latent posterior of new trials with the fitted model frozen. `observedUnits` excludes units from inference. |
| score | `embedding.scoreTrials` | Held-out trial score under the frozen model, with its own semantics. |
| predict | `embedding.predictUnits` | Infer from observed units only, then predict the other (target) units. |

`infer` never updates loadings, offsets, noise, GP hyperparameters, ARD or
likelihood parameters, preprocessing statistics, or dimension. Inference on
unseen trials never refits, and it never appends test trials to the training
set. For `GPFA_MGPLVM`, identical ordered training counts replay the stored
training posterior; pass `ForceInference` to optimize a test posterior anyway.

| Operation | BlockInverse | bGPFA | Frequency |
|---|---|---|---|
| Fit and plot training trajectories | Yes | Yes | Yes |
| Save/load and replay identical training data | Yes | Yes | Yes |
| Frozen inference on unseen trials | Yes, upstream `predict` | Yes: new test-latent variational posterior, generative state frozen | Yes, upstream `inferX_freq` + conversion |
| Masked-unit inference / leave-unit-out | Yes (observed rows of C, R, d) | Yes (`neuron_idxs` restricts the objective; target rows are zeroed) | Yes (observed rows of the posterior state) |
| Held-out trial score | Exact marginal log likelihood (upstream `score`) | Monte-Carlo ELBO | Plug-in exact classical-GPFA log likelihood |
| Predictive log density of targets | Exact | Not provided (NaN) | Plug-in |
| Trial-level CV (`embedding.crossValidate`) | Yes | Yes | Yes |
| Nested CV (`embedding.crossValidate`, design `"nested"`) | Yes | Yes | Yes |
| Causal prefix API | Not enabled | Not enabled | Not enabled |
| Trajectory geometry metrics | Yes | Yes, native coordinate convention recorded | Yes |
| Shared-covariance metrics | Classical C/R/K0 supported | Unsupported; loading uncertainty omitted | Unsupported; loading uncertainty omitted |

**Score semantics.** Every score is in prepared-observation space
(transformed counts, centred and scaled by the training statistics), reports its
`name`, `isExactLikelihood`, `isVariationalBound` and `backendDefinition`, and is
comparable only *within* one backend: objectives of different model families are
not on a common scale.

- BlockInverse: exact marginal log likelihood of the observed rows.
- bGPFA: Monte-Carlo ELBO of the observed rows after optimizing only the test
  latent posterior; the loading-posterior KL (a training term) is excluded.
  Test-time options `inferMaxSteps`, `inferLearningRate`, `inferBurnin`,
  `inferMcSamples`, `inferTolerance` and `scoreMcSamples` are separate from the
  training options and can be overridden per call through the `Inference`
  field without changing the fitted model.
- Frequency: exact classical-GPFA marginal likelihood evaluated at the fitted
  posterior-mean parameters. It ignores loading uncertainty and the circular-GP
  approximation, so it is not the frequency model's variational bound.

**Reconstruction versus prediction.** `infer` and `scoreTrials` use every
supplied unit of the test trials, so inferred trajectories are valid
out-of-sample latents (`inferenceType = "posterior-from-all-test-units"`) but not
a predictive neural score. Only `predictUnits` is predictive
(`isPredictiveScore=true`): target activity never enters inference, including
the bGPFA optimizer's stopping rule. Results record `observedUnitIdx`,
`targetUnitIdx`, `nObservedUnits` and `nTargetUnits`. Do not describe
reconstruction of all test units as predictive CV.

### Trial-level cross-validation

`embedding.crossValidate(counts, method, dims, opts)` is the CV engine of every
method. With `design = "flat"` it fits each candidate dimension on the training
trials of a fold (training-only preprocessing) and evaluates the held-out trials
without refitting; `design = "nested"` (default) repeats this inside each outer
training set and scores the selected rank on the outer held-out trials. Scores
(`score`):

- `prediction` (default): target units (`targets`: `"each"` or a seeded fraction)
  are predicted from the others; MSE, R2 and, where defined, predictive log
  density.
- `trialScore`: held-out trial score; select a dimension within one backend.

`evaluation = "latentInference"` returns held-out trajectories from all test
units for downstream trajectory analyses. It is not scored and selects no
dimension (flat design only).

Folds, targets and seeds are shared across candidate dimensions. Failed fits or
evaluations stay in `summary` and `byDimension`; a dimension with any failed
fold is never selected, so a failure cannot bias the choice. The selected
dimension is the best mean score, in the score's direction, among fully
successful candidates (ties: smaller dimension). Convergence is reported (`fitConverged`), not
required, because bGPFA never reports it. Trial-level embedding CV is a
different validation level from across-animal prediction of behaviour, where
complete animals must be held out and any tuning stays inside the training
animals; this function does not do the latter.

The causal-prefix API remains PCA/FA/classical GPFA. A backend that supports
new-trial inference is not automatically admitted to NE's complete likelihood or
causal-inference contract.

`orthLoadings` is the historical schema field used by plotting. For bGPFA it
contains the effective posterior-mean observation mapping, not orthonormal
columns; `orthTransform=I` and metric coordinates identify native posterior
means. Compare backends after appropriate alignment and coordinate scaling,
not by raw axes or unqualified trajectory lengths.

The Bayesian display spectrum uses posterior-mean loadings and mean observation
noise and **omits loading uncertainty**. Its definition is saved and it must
not be reported as full Bayesian explained variance. Empty posterior covariance
for Bayesian adapters means unavailable, never zero uncertainty.

## Diagnostics and scientific limits

`model.backendInfo` records exact pinned implementation, checked Python source
fingerprints and dependency versions, requested/effective dimensions, unit
mask, trial lengths, bin width, seed, resolved options/device/precision,
fit time, objective/status, warnings and native MEX status.
Run manifests and metric source revisions include the NE Python bridge,
native source and runtime locks, and exclude development checkouts. Saved
models retain the source revision; Python reports wrapper hashes separately
from upstream packages. The 71-file native snapshot is verified against its
lock before use. The pinned frequency path never invokes `invChol_mex`, so
`mexUsed=false` is definitive, regardless of binary presence.
MATLAB RNG and Python NumPy/random/PyTorch streams are restored around fitting.
CPU/CUDA and distinct BLAS stacks are not promised bitwise equivalence.

A completed call does not establish convergence:
BlockInverse records EM likelihood history and monotonicity;
frequency records all upstream flags, including lower-bound decreases;
bGPFA records fixed-budget completion and explicitly leaves
`converged=false` because no convergence criterion has been validated here.
Existing strict `attachModel` convergence gates remain in force. Ordinary
save/load and training replay work. Metric computability is an integration
check, not acceptance of an unconverged fit for final analysis.

Frequency approximations can bias GP timescales, especially for short trials.
bGPFA's variational objective, ARD scales and timescales are not the same
estimands as classical EM GPFA. Scores/objectives across these formulations
are not directly comparable. No speed superiority or numerical equivalence
claim follows from execution or a small benchmark.

[Installation and usage](../how-to/gpfa-backends.md) ·
[Decision](../decisions/ADR-0005-gpfa-backends.md) ·
[Validation workflow](../validation/gpfa-backends.md) ·
[Resume log](../history/GPFA_BACKENDS_WORK_LOG.md)


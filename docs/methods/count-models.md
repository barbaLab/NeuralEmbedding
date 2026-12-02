# METHOD-001: count-based PCA, FA and GPFA

Document contract version: 1 (2026-10-27). Implementation model schema: 2. Status: implemented; scientific validity must be established for the intended population. Related: [SQ-001/SQ-002](../science/questions.md).

## Inputs, transformation and estimand

Input trials contain units × bins of nonnegative integer counts with fixed row identities. Bin width is in milliseconds. The functional fitter expects already binned counts. It estimates on training data only: activity filters, a nonconstant-unit mask, square-root transform by default, mean and optional unit standard deviation. Units failing configured rate/activity criteria are removed with a recorded mask; no synthetic spikes are added. PCA may apply within-trial boundary-normalized Gaussian smoothing; FA/GPFA reject nonzero presmoothing.

Let y be the resulting training observation vector, with its remaining observation mean denoted d. These are Gaussian-analysis coordinates, not Poisson count likelihoods or necessarily firing rates.

## Models

PCA minimizes centered reconstruction error over an orthonormal rank-q basis U. The implementation uses an economy SVD and saves the full training covariance spectrum, not just q retained eigenvalues. Masked inference solves least squares from available loading rows. Rank deficiency or inappropriate masking can amplify errors even when outputs are finite.

FA uses y(t) = C x(t) + d + noise, with independent unit-variance Gaussian latent states and diagonal private covariance R. GPFA retains that observation model but each latent dimension has an independent RBF Gaussian-process prior. In bin coordinates its covariance is

$$K_i(t,s)=(1-\epsilon_i)\exp[-\gamma_i(t-s)^2/2]+\epsilon_i\,\mathbf{1}_{t=s}.$$

The implementation fixes GP noise and learns kernel timescales. The recorded physical timescale is binWidthMs / sqrt(gamma). Linear observations, Gaussian residuals, diagonal private noise, chosen transformation and kernel shape are assumptions, not biological facts. Whole trials are retained without hidden segmentation in the active fitter.

Sources: [prepareFold](../../+embedding/+internal/prepareFold.m), [fitPrepared](../../+embedding/+internal/fitPrepared.m), [transform](../../+embedding/transform.m), [make_K_big](../../+embedding/+GPFA/+core_gpfa/make_K_big.m). Scientific lineage: [Yu et al., 2009, original GPFA paper](https://www.gatsby.ucl.ac.uk/~maneesh/papers/yu-etal-2009-jneurophysiol.pdf). The paper motivates temporal latent inference; current wrapper choices and guarantees must be read from this implementation rather than attributed wholesale to it.

## Estimation and numerical gate

PCA uses SVD; FA uses EM; GPFA initializes from FA then alternates EM/kernel updates through the vendored routines. Defaults are [embedding.options](../../+embedding/options.m): dimension 3, seed 1, one restart, FA budget 300, GPFA budget 200, tolerance 1e-6 and minimum private variance fraction 0.01. Consult source for the complete validated option set.

Restart r uses seed + r - 1 with global RNG restored. Finite parameters, positive private variances and a likelihood monotonicity tolerance are checked. The wrapper labels convergence when the recorded likelihood history stops before the budget and satisfies monotonicity; this is an operational check, not a global-optimum guarantee. Converged starts are preferred, then likelihood. All failed starts raise an error. A numerically valid but budget-limited best fit may be returned **unconverged**; callers must not treat it as a valid final measurement.

Inspect iteration/restart histories, likelihood changes, variance-floor units, timescales, numerical rank and sensitivity to seeds/budgets. High-dimensional candidate failure can bias rank selection downward. `infer` validates schema/rows/identity but does not itself enforce the scientific convergence gate.

## Output coordinates and interpretation

Models retain native C and complete parameters plus orthogonal loadings and the transform T satisfying Cx = Corth(Tx). Inference returns dimension × time states, transformed-count predictions and FA/GPFA per-bin posterior covariance. Standard GPFA inference is a full-trial smoother using future observations. [inferCausal](../../+embedding/inferCausal.m) instead repeats prefix inference; its name denotes information availability, not causal biological identification.

PCA cumulative variance uses the full empirical training spectrum. FA/GPFA cumulative variance uses shared covariance eigenvalues divided by model-implied total trace and need not end at one. These fractions and PR of posterior mean trajectories answer different questions. Rank, normalization, binning and smoothing are part of the estimand.

## Verification and scientific limitations

The PCA tutorial and selected object/reader tests were freshly executed; [testEmbedding](../../tests/testEmbedding.m), [testGPFAFactorization](../../tests/testGPFAFactorization.m) and [testMetricValidation](../../tests/testMetricValidation.m) contain further numerical checks but were not rerun in this audit. See [audit evidence](../history/documentation-status.md).

Validation should recover known latent structure when identifiable, fail safely on insufficient rank/constant input, preserve masked-target separation, and quantify behavior under independent noise, rate-only changes, jitter, temporal nulls and unequal sampling. Successful recovery in one simulation does not establish an injury mechanism. Compare held-out baselines and alternative preprocessing, and treat animals as replicates for biological questions. Complexity is [documented separately](../performance/complexity.md).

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

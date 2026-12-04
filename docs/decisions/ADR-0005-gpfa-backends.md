# ADR-0005: Optional GPFA adapters within the count-model API

Status: implemented; validation scope in the linked record.
Date: 2026-11-12. Authority: owner's explicit implementation request and attached
GPFA backend specification. Base: 2e65b93687adaf120adfd1e6c07857d629c84ee1.

## Context and decision

NE already has count-trial preparation, strict option structs, value-only
schema-2 models, fit/infer, object projection and metric adapters.
Add ordinary method strings GPFA_BLOCKINV, GPFA_MGPLVM and GPFA_FREQUENCY.
Use one shared preparation/result boundary. Leave historical methods and
scientific preprocessing definitions intact.

Call the published BlockInverse and mgplvm Python implementations through one
NE facade instead of porting their mathematics. One temporary uncompressed
MAT input and output package per complete fit/inference avoids per-trial or
optimizer crossings, supports unequal trials with explicit lengths, and leaves
no live Python state in a saved MATLAB model. Temporary files are cleaned with
onCleanup. Python interpreter selection remains explicit and user-owned.

Keep fast-mDLAG native in an attributed pinned source subset, with no imported
datasets, figure scripts, inducing backend or precompiled binaries. Temporary
paths isolate overlapping upstream names. Only the frequency runtime directories
are exposed. The unused upstream time-domain MEX directory is excluded.

Pin upstream commits in requirements/provenance. Python source fingerprints
verify the installed implementation even for a locally built wheel; dependency
versions and actual module paths are reported. Source texts remain unmodified.

## Alternatives and consequences

A new public GPFA workflow would duplicate existing infrastructure. Direct
scattered Python calls would couple MATLAB to changing third-party APIs.
A general package manager or GPU scheduler is outside scope.

bGPFA native ARD-ordered posterior means preserve the upstream convention.
The shared field named orthLoadings is a historical container; metadata and
metric coordinates make its nonorthogonal bGPFA meaning explicit.
Bayesian shared-covariance metrics are disabled because posterior-mean loadings
omit loading uncertainty. No invented covariance or likelihood is returned.

Freeze valid new-trial inference for BlockInverse and frequency models.
bGPFA supports exact training-input replay, not unseen-data refitting.
Existing CV/causal validation is not extended without a complete tested scoring
contract. Strict attachment convergence gates are retained. bGPFA fixed-budget
completion is distinct from convergence.

## Verification and limits

Use deterministic count-compatible known-latent fixtures, negative input/device
tests, trial identity, save/load, masked-value exclusion where supported,
CPU/CUDA alignment, one small real-data workflow and existing regression tests.
This tests integration and gross numerical correctness, not reproduction of
upstream publications or new R03 endpoint validation.
Report failed recovery budgets, convergence failures and upstream flags.
See [validation workflow](../validation/gpfa-backends.md),
[method contract](../methods/gpfa-backends.md) and
[work log](../history/GPFA_BACKENDS_WORK_LOG.md).

Supersedes no earlier numerical method. Reversal removes optional dispatch and
adapters without changing classical PCA/FA/GPFA behavior.

Correction, 2026-11-13: invChol_mex is only called by the upstream time-domain
inferX, outside NE's frequency call graph. Frequency execution no longer adds
the MEX/sentinel directories and reports mexUsed=false. The compiler helper
retains one path cleanup scope. Shared source inventories now cover the Python
bridge, native dependency and locks; a checked native source lock verifies the
pin, and validation runners save source archives, checksums and resolved options.

## Amendment, 2026-11-13: fixed-model inference, scoring, prediction and CV

This supersedes the statement above that bGPFA supports training-input replay
only and that new-trial inference was frozen for BlockInverse and frequency
models alone. Following the incremental specification, all three backends now
follow one lifecycle: fit on training trials, then frozen `infer`, `score` and
`predict` on unseen data.

- NE owns the fit/infer/score/predict semantics (`embedding.infer`,
  `scoreTrials`, `predictUnits`, `crossValidateGPFA`); external packages remain
  responsible for backend-specific inference mathematics. No second generic
  GPFA algorithm was written to equalize internals.
- Test-time inference freezes the fitted population model. bGPFA persists its
  numeric generative state in the MATLAB model, rebuilds the upstream model with
  the fitted tensors, optimizes only the new trials' latent variational
  parameters, and verifies by digest that no generative tensor changed.
  Held-out units are excluded from the objective with upstream `neuron_idxs`;
  their rows are also zeroed so they cannot reach the optimizer or stopping rule.
- Frequency masked inference subsets the posterior state to observed units and
  keeps the fitted orthonormal coordinates; no fitting routine is re-entered.
- Scores state their semantics (exact, plug-in or variational bound) and are
  compared only within a backend; raw objectives of different model families are
  never compared or used to choose among backends. The frequency score is a
  plug-in exact classical-GPFA likelihood, not the model's own bound, because
  the upstream bound is not defined for new trials.
- Reconstruction and prediction are distinct. Inference from all test units is
  out-of-sample latent inference (`isPredictiveScore=false`); only leave-unit-out
  is predictive.
- Trial-level embedding CV is a different validation level from across-animal
  behavioural prediction; the latter is not implemented in NE here.
- Failed candidates stay visible, and a dimension with any failed fold cannot be
  selected, so failures cannot bias selection.

Existing nested CV and the causal-prefix API remain PCA/FA/classical GPFA.
Validation stays at integration level: frozen-parameter, leakage and
positive-control checks on small high-SNR fixtures, not a re-validation of the
published algorithms.


## Amendment, 2026-12-04: one cross-validation engine

`embedding.crossValidateGPFA` was removed. `embedding.crossValidate` now
cross-validates every method, the GPFA family included, through one fold task
(`embedding.internal.cvTask`), one score table (`embedding.internal.cvScores`:
masked prediction and held-out trial score) and one selection rule
(`embedding.internal.cvSelect`). Latent inference is an evaluation mode, not a
score. Scores are compared across methods only when their metadata says they
are on one scale (`compareAcrossMethods`, default off). `predictHeldout` and
`predictionScore` were replaced by `embedding.predictUnits`.

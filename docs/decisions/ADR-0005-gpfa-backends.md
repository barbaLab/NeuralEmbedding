# ADR-0005: Optional GPFA adapters within the count-model API

- Status: Accepted, superseded in part by [ADR-0007](ADR-0007-gpfa-fixed-model-lifecycle.md) (new-trial inference, scoring, prediction and CV for every backend)
- Date: 2026-11-12
- Authority: owner's explicit implementation request and attached GPFA backend specification
- Base: 2e65b93687adaf120adfd1e6c07857d629c84ee1
- Supersedes: none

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

# ADR-0008: One cross-validation engine and one masked-prediction path

- Status: Accepted
- Date: 2026-12-04
- Authority: maintainer decision recorded as the "R1 + R2 amendment" of the [rationalization plan](../history/rationalization-plan-2026-12-02.md)
- Supersedes: in part [ADR-0005](ADR-0005-gpfa-backends.md) and [ADR-0007](ADR-0007-gpfa-fixed-model-lifecycle.md) (`crossValidateGPFA`, `predictHeldout`, `predictionScore`); in part [ADR-0006](ADR-0006-fit-quality-and-cv-gating.md) (where fold judgement runs)

## Context

Cross-validation had two engines (`crossValidate` for PCA/FA/classical GPFA,
`crossValidateGPFA` for the GPFA family), two selection functions and two
masked-prediction routes. Their records, seeds and selection rules differed, so
the same question could get different answers depending on the method name.

## Decision

- `embedding.crossValidate` is the only CV entry point and contains no
  method-specific code. The flat grid (dimensions × folds) is the core. Nested CV
  runs the core inside each outer training set, then refits and scores the outer
  held-out trials. Selection on all trials is the core alone.
- One fold task (fit → fitAcceptance → fitQuality → optional quality-gated refit →
  score) returns one record schema for every method. One score table (masked
  prediction, trialScore), with direction and requirements per row; latent
  inference is an evaluation mode, not a score. One selection function: the best
  mean among dimensions whose folds are all accepted, scored and, when gated,
  quality-eligible; ties go to the smaller dimension. One seed schedule.
- `embedding.predictUnits` is the only masked-prediction path.
- CV options are the `"cv"` section of `embedding.options`.
- PCA gets a noise model through probabilistic PCA (Tipping & Bishop 1999), so
  PCA and FA share one static Gaussian path. Its trial score is reported as the
  PPCA likelihood of the PCA subspace and requires `smoothWidthMs = 0`.
- Scores are compared across methods only when their metadata says they are on one
  scale (`compareAcrossMethods`, default off). Method names appear only in fit,
  fitQuality and backend code.
- Bit parity with the earlier regression baseline was waived for this change; the
  baseline was regenerated after it and later steps keep bit parity against it.

## Consequences

`embedding.crossValidateGPFA` was removed. `embedding.crossValidate` now
cross-validates every method, the GPFA family included, through one fold task
(`embedding.internal.cvTask`), one score table (`embedding.internal.cvScores`:
masked prediction and held-out trial score) and one selection rule
(`embedding.internal.cvSelect`). Latent inference is an evaluation mode, not a
score. Scores are compared across methods only when their metadata says they
are on one scale (`compareAcrossMethods`, default off). `predictHeldout` and
`predictionScore` were replaced by `embedding.predictUnits`.

The fold judgement described above now lives in the single CV engine,
`embedding.crossValidate`, for every method; `embedding.crossValidateGPFA` was
removed. PCA folds record quality as `notApplicable` (no noise-model checks
apply) and count as passing for the gate.

## Validation

Property tests: test trials never reach fitting or preprocessing; inner folds stay
inside the outer training set; groups never cross folds; the same seed gives the
same result; the selection rule handles failures, quality gating and direction;
PPCA σ² and likelihood match a direct Gaussian computation; a planted-rank dataset
recovers its rank.

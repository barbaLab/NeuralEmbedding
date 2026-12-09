# ADR-0007: One fixed-model lifecycle for every GPFA backend

- Status: Accepted, superseded in part by [ADR-0008](ADR-0008-one-cv-engine-one-prediction-path.md) (`crossValidateGPFA` removed; one CV engine)
- Date: 2026-11-13
- Authority: owner's incremental GPFA backend specification
- Supersedes: in part [ADR-0005](ADR-0005-gpfa-backends.md) (new-trial inference limited to BlockInverse and frequency models; bGPFA training-input replay only)

This record was written on 2026-11-13 as an amendment and a correction inside
ADR-0005. It was moved here unchanged on 2026-12-09, when amendments inside
accepted records were stopped ([ADR-0009](ADR-0009-documentation-and-decision-log.md)).

## Decision

This supersedes the statement in ADR-0005 that bGPFA supports training-input replay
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

## Correction to the ADR-0005 implementation record

Correction, 2026-11-13: invChol_mex is only called by the upstream time-domain
inferX, outside NE's frequency call graph. Frequency execution no longer adds
the MEX/sentinel directories and reports mexUsed=false. The compiler helper
retains one path cleanup scope. Shared source inventories now cover the Python
bridge, native dependency and locks; a checked native source lock verifies the
pin, and validation runners save source archives, checksums and resolved options.

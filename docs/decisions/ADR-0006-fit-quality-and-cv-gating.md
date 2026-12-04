# ADR-0006: Fit quality separate from numerical acceptance; CV gating of analysed fits

Status: **Proposed** (2026-12-01). Owner: repository owner. Implementation authored, not executed.

## Context

Numerical acceptance (`embedding.fitAcceptance`, ADR-0005 and the GPFA convergence checkpoint) is fail-closed for optimizer failure but blind to identification pathologies. R03 frequency-GPFA fits with sub-bin timescales and single-direction "needle" latents passed acceptance and entered geometry metrics. The run's CV contained warning signs, but analysed full-data fits were never checked against CV, and `CVEligible` did not gate metrics.

## Alternatives

1. No change; rely on visual inspection. Rejected: unreproducible, invites selective refitting.
2. Tighten `fitAcceptance` with quality thresholds. Rejected: mixes optimizer certification with scientific usability; would retroactively change acceptance of stored models.
3. Separate, versioned quality layer with explicit policy, enforced in CV selection and metrics, plus a CV gate for full-data fits (chosen).

## Decision

- `embedding.fitQuality` computes blind diagnostics (Q1-Q5, Q8) under a named, versioned `embedding.fitQualityPolicy`; Q9 (full fit vs CV folds) lives in `embedding.cvGate`.
- Quality criteria must never read task events, outcomes, phases or behaviour.
- `embedding.fitWithQuality` applies a prespecified refit schedule (seeds, then a frequency-GPFA timescale floor) and selects by training objective among passing attempts only.
- `embedding.crossValidateGPFA` judges every fold and, by default, requires all folds of a rank to pass; folds may run the same refit schedule as the full fit.
- `metrics.evaluate` refuses models whose stored quality is flagged (policy `gateMetrics`) or whose stored CV gate failed. Models without records keep earlier behaviour.

## Consequences

- Default CV selection can change where folds are flagged; `policy "none"` restores earlier behaviour.
- GPFA CV checkpoint plans change.
- Studies must fix a policy in their own decision record before refitting, and refit every session under it, not only sessions that look wrong.

## Validation and reversal

Required before acceptance: `tests/testFitQuality.m` and full suite on the workstation; synthetic calibration of default thresholds (sensitivity and false-positive rate per backend and bin width); real-data smoke reporting flags by animal and phase. Reverse or revise if calibration shows unacceptable false positives on well-identified synthetic fits, or if the timescale floor is routinely rejected by the objective-decrease check.

## Update, 2026-12-04

The fold judgement described above now lives in the single CV engine,
`embedding.crossValidate`, for every method; `embedding.crossValidateGPFA` was
removed. PCA folds record quality as `notApplicable` (no noise-model checks
apply) and count as passing for the gate.

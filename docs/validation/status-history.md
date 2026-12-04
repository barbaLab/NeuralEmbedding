# Validation status history

[Documentation home](../index.md)

Status entries moved verbatim from the former root `VALIDATION.md` on 2026-12-02.
Each keeps its original date and scope; they are not current verification claims.

## PCA / FA / GPFA: revised analysis contract

For the current session-array entry point, use
[validateNE and extract.fromNE](../how-to/validation-workflow.md).
R03 adapters retain their signatures and delegate to that generic coordinator.
Its [new implementation](../specs/NE-SPEC-004.md) is awaiting MATLAB runtime
verification; historical results in this document keep their original scope.

Regenerate old fits and downstream metrics. A saved loading matrix cannot be upgraded into a GPFA model. The new R03 entry point returns explicit model records and validation outputs, rather than legacy `NeuralEmbedding` handles.

The primary R03 analysis fits each animal × session × area independently, with matched units and balanced trial counts. Refitting gives each session an opportunity to learn its own representation. A reproducible deficit after refitting supports reduced neural predictability, subject to controls for rates, noise, task composition, sampling and scale. Dimensionality and trajectory extent do not have an intrinsically healthy direction.

## Fit quality and CV gating (added 2026-12-01, not executed)

Authored without MATLAB access. Status: **implemented, not run**. Required
before use: `runtests('tests/testFitQuality.m')` and the full suite; synthetic
calibration of `default-v1` thresholds (sensitivity and false-positive rate per
backend and bin width); a workstation check that `gpfaBackend.minTimescaleMs`
fits are accepted at a useful rate. Default `crossValidateGPFA` selection now
requires quality-passing folds; `quality.policy = "none"` restores earlier
behaviour. GPFA CV checkpoint plans change. See
[docs/methods/fit-quality.md](../methods/fit-quality.md) and
[ADR-0006](../decisions/ADR-0006-fit-quality-and-cv-gating.md).

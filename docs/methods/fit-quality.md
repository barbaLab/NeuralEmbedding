# Fit quality, quality-gated refitting and CV gating

Status: implemented 2026-12-01, **not yet executed** (authored without MATLAB; run `tests/testFitQuality.m` and the workstation qualification before relying on it). Thresholds in `default-v1` are provisional until calibrated on synthetic pathology fixtures. Decision record: [ADR-0006](../decisions/ADR-0006-fit-quality-and-cv-gating.md).

## Why

`embedding.fitAcceptance` certifies that an optimizer finished correctly. It does not certify that the result describes the population usefully. In one frequency-GPFA cohort run (2026-11-26), 12 of 43 rank-4 fits of one area passed acceptance while one latent was effectively white noise (sub-bin GP timescale, needle-shaped trajectories). The run's own CV already showed warning signs (fold-to-fold score spread about six times larger, rank-4 folds rejected, rank 4 scoring below rank 1), but the analysed full-data fit is a separate optimization that CV never sees, and CV eligibility did not gate metrics.

## Layers

| Layer | Function | Question |
|---|---|---|
| Numerical acceptance | `embedding.fitAcceptance` (unchanged) | Did the optimizer converge with a valid certificate? |
| Fit quality | `embedding.fitQuality`, `embedding.fitQualityPolicy` | Is this fit identified and free of known pathologies? |
| Refit | `embedding.fitWithQuality` | If not, does a prespecified refit schedule produce one that is? |
| CV quality | `embedding.crossValidate` option `quality` | Does every fold of a rank pass quality, under the same refit procedure? |
| CV gate | `embedding.cvGate` | May this full-data fit be analysed, given its own CV? |
| Enforcement | `embedding.qualityGate` in `metrics.evaluate` | Metrics refuse stored flagged quality or failed CV gates. |

Quality criteria never read task events, outcomes, phases or behaviour. A gate that looked at loop shape or event locking would select for the hypothesis under test.

## Checks (`embedding.fitQuality`)

| ID | Check | Default-v1 rule | GP only |
|---|---|---|---|
| Q1 | `timescaleBelowFloor` | every GP timescale >= 2 bins | yes |
| Q1 | `timescaleBeyondWindow` | every GP timescale <= shortest training trial | yes |
| Q2 | `latentRoughness` | mean squared bin difference / (2 variance) of each inferred native training latent <= 0.3 (about 0 smooth, about 1 white) | yes |
| Q3 | `loadingParticipation` | participation ratio of squared native loadings >= 3 units | no |
| Q3 | `loadingTopShare` | largest single-unit share of a loading column <= 0.5 | no |
| Q4 | `privateVarianceFloor` | <= 5% of units at `minVarFraction` x training variance | no |
| Q5 | `latentShare` | shared-variance share of each native latent >= 1% | no |
| Q8 | `trialSupport`, `unitSupport` | >= 20 training trials; >= 3 retained units per latent | no |
| Q9 | full fit vs CV folds | mean squared principal-angle cosine >= 0.8 for every fold (`embedding.cvGate`) | no |

A check that cannot be evaluated is reported as not applicable, never as passed. PCA is not assessed (no noise model). The record also stores the roughness implied by each fitted timescale, whether orthonormalized latents are ordered by variance, unit-level private variances, and example native latents for plotting.

## Refit schedule (`embedding.fitWithQuality`)

Attempt 1 uses the supplied options unchanged, so a fit that passes first time is numerically identical to `embedding.fit`. Further attempts change only the seed (`seed + k*seedStride`). For `GPFA_FREQUENCY`, once a timescale or roughness check has failed, the second half of the budget adds a timescale floor (`gpfaBackend.minTimescaleMs = minTimescaleBins x binWidthMs`). The floor is a projection inside `frequencyEM.m` (upper bound on gamma, mirroring upstream's `maxTauFrac` lower bound); a projected step that lowers the variational bound is caught by the existing objective-decrease acceptance check, so constrained fits remain fail-closed.

Selection uses accepted, quality-passing attempts only; unconstrained attempts are preferred over floored ones; ties are broken by training objective. Downstream metrics never enter selection. With no passing attempt the accepted attempt with the highest objective is returned with `fitQuality.status = "flag"`, and every attempt is kept in `model.qualityRefit.attempts`.

## CV integration

`embedding.crossValidate(..., struct('quality', struct('policy', "default-v1")))` judges every accepted fold of every method; PCA folds have no applicable checks (`notApplicable`) and count as passing. With `refit.maxAttempts > 1`, each fold runs `fitWithQuality`: CV then validates the procedure that produces the analysed model. Gating is on by default: a rank is selectable only if every fold passes quality or has no applicable checks (`byDimension.nQualityEligible`). Flagged folds are still scored and reported. `policy "none"` reproduces the earlier behaviour exactly.

`embedding.cvGate(cv, fullModel)` is the gate for fixed-rank analyses. It fails when the rank was not cross-validated, any fold at that rank failed, was rejected, unscored or flagged, the full-data fit has no passing quality record, or the full-data subspace disagrees with any fold model. It flags (usable, reported) when the rank scores below the smallest candidate rank or CV selected another rank. The returned model carries `cvGate`, which `metrics.evaluate` enforces.

## Plots

- `reporting.plotFitQuality(quality)`: timescales with floor and window, empirical vs implied roughness, loading participation, private variance vs floor, example native latents.
- `reporting.plotCVQuality(cv, 'Gate', gate)`: fold scores by rank marked by quality, fold outcome counts, Q9 agreement.
- `reporting.fitQualityTable` and `reporting.plotQualityCohort(T, 'GroupBy', "Phase")`: sessions-by-checks map and the fraction of flagged fits per group, so an imbalance (for example more flagged fits after an intervention) is visible before any biological comparison.
- `NeuralEmbedding.fitQuality(...)` and `NeuralEmbedding.plotDims(...)` on objects.

## Compatibility and known limits

- Checkpoint plans change (the CV task options now include `quality`): use new checkpoint directories.
- `embedding.options` now resolves `gpfaBackend.minTimescaleMs = 0`; the Python bridges never receive it.
- The classical PCA/FA/GPFA engine (`execution.countModels`, `embedding.crossValidate`) is not yet wired to quality; use `embedding.fitQuality` and `embedding.cvGate` directly there.
- Thresholds are provisional; calibrate with synthetic fixtures (smooth GP latents, one white latent, a single-unit latent, Heywood units, too few trials, pure rotation/scaling) before locking a policy for a study.

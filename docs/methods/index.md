# Scientific methods inventory

[Documentation home](../index.md) · [Scientific validation](../validation/scientific-validation.md)

Definitions below are reconstructed from the current code, not a claim of independent scientific validation. Registry metric versions are currently `1.0.0` with result schema 1. Registry `methodStatus` values such as established/adapted/proposed describe methodological pedigree; they are **not** validation certificates. New method-document IDs below are documentation identifiers, not changes to implementation version numbers.

## Models and validation procedures

| ID | Method and purpose | Contract / implementation | Evidence boundary |
|---|---|---|---|
| METHOD-001 | PCA, FA and RBF-GPFA representations | [Count-model contract](count-models.md), [fit](../../+embedding/fit.m) | PCA tutorial verified; FA/GPFA source and existing tests inspected; no fresh full model suite here |
| METHOD-002 | Nested trial-group neural prediction and dimension tuning | [Held-out contract](held-out-validation.md), [crossValidate](../../+embedding/crossValidate.m) | PCA workflow and selected group/registry tests passed; within-session generalization only |
| METHOD-003 | Observation-space task organization | [Task structure](../task_structure.md), [taskReliability](../../+metrics/taskReliability.m) | Selected NeuralDynamics synthetic controls passed; real acquisition gates remain external |
| METHOD-004 | PR and structured parallel analysis | [Concepts](../explanation/scientific-concepts.md), [diagnostic options](../../+diagnostics/options.m), [ParallelAnalysis](../../+diagnostics/ParallelAnalysis.m) | Tutorial/framework checks passed; no universal intrinsic-dimension interpretation |
| METHOD-005 | Descriptive reports of stored nested-CV records | [Validation reports](validation-reports.md), [summarizeEmbeddingValidation](../../+reporting/summarizeEmbeddingValidation.m) | Synthetic software checks in [workflow verification](../validation/workflow-2026-10-29/README.md); no scientific validation or animal-level inference |

## Implemented registry metrics

Optional trajectory reconstruction backends are documented separately in
[GPFA backends](gpfa-backends.md), including their pinned dependencies,
coordinate conventions and inference/validation limits.

The linked existing metric pages are the detailed per-method contracts: assumptions, defaults, mathematical definitions, invalid conditions and references. Their source implementations are indexed explicitly here to avoid copying those contracts into a second authoritative directory.

| Name | Scientific quantity / main scale dependence | Definition and source |
|---|---|---|
| `cvPrediction` | Masked-neuron predictive performance on unsmoothed transformed counts; training/test design and baselines define the target | [Contract](../metrics/cvPrediction.md), [compute](../../+metrics/+compute/cvPrediction.m), [METHOD-002](held-out-validation.md) |
| `sharedVariance` | trace(C K0 Cᵀ) / trace(C K0 Cᵀ + R); fitted population covariance, not posterior-mean variance; optional undoing of training scale | [Contract](../metrics/sharedVariance.md), [compute](../../+metrics/+compute/sharedVariance.m) |
| `trajectoryDispersion` | Distance to duplicate-aware leave-one-original-out template; trial median at each time, then duration mean; session radius default | [Contract](../metrics/trajectoryDispersion.md), [compute](../../+metrics/+compute/trajectoryDispersion.m) |
| `tangling` | Maximum cross-trial squared velocity difference / regularized squared state distance; per-trial p90 then trial median | [Contract](../metrics/tangling.md), [compute](../../+metrics/+compute/tangling.m); adapted variant, no paper-code parity claim |
| `effectiveDimensionality` | trace(C)² / trace(C²) for declared latent occupancy, shared observation or observed population covariance | [Contract](../metrics/effectiveDimensionality.md), [compute](../../+metrics/+compute/effectiveDimensionality.m); finite-sample, no bias correction |
| `subspaceAlignment` | Equal-rank mean squared principal-angle cosine; unequal-rank option reports projector distance | [Contract](../metrics/subspaceAlignment.md), [compute](../../+metrics/+compute/subspaceAlignment.m); matched units and compatible feature scale required |
| `flowPredictability` | Ridge direct-horizon prediction skill relative to persistence; default retrospective states, optional fully CV prefix forecasting | [Contract](../metrics/flowPredictability.md), [compute](../../+metrics/+compute/flowPredictability.m); first prespecified horizon primary |
| `taskPhaseDecoding` | Equal-trial-weighted pooled balanced accuracy of explicit ridge least-squares epoch classifier | [Contract](../metrics/taskPhaseDecoding.md), [compute](../../+metrics/+compute/taskPhaseDecoding.m); conditional supplied embedding by default |
| `eventConvergence` | Mean log dispersion in pre-window minus event-window; zero dispersion undefined unless a justified floor is specified | [Contract](../metrics/eventConvergence.md), [compute](../../+metrics/+compute/eventConvergence.m) |
| `localFlowConsistency` | Cross-original nearest-state velocity cosine: neighbor median, time median, trial median | [Contract](../metrics/localFlowConsistency.md), [compute](../../+metrics/+compute/localFlowConsistency.m); exact neighbors, speed/support constraints |
| `trajectoryLength` | Median sum of consecutive Euclidean segment lengths; no extra dt; raw units or explicit radius normalization | [Contract](../metrics/trajectoryLength.md), [compute](../../+metrics/+compute/trajectoryLength.m); tutorial and persistence verified |
| `taskReliability` | Held-out event-template gain, independent-half centered energy, held-out temporal cosine | [Contract](../task_structure.md), [public implementation](../../+metrics/taskReliability.m), [dispatcher adapter](../../+metrics/+compute/taskReliability.m) |

Counts: **12 implemented**. Check `metrics.registry()` rather than an older hard-coded metric count. Geometric metrics describe supplied coordinates and generally do not refit them. Prediction/decoding scopes require separate attention; a label saying “cross-validated” is only justified when the representation itself is fitted within the relevant folds.

## Disabled and archived capabilities

`neighborhoodPreservation`, `biasCorrectedPR`, and `dynamicalSimilarity` are registered but return `notImplemented`. Their [contracts](../metrics/README.md) describe reference-backend, parity or sampling-assumption gates; no substitute proxy is computed. CCA/MCCA and legacy Arclength/Alignment/DPrime are archived in [deprecated](../../deprecated/README.md), with [multiset limitations](../../MULTISET_STATUS.md).

The current dispatcher/input/result system is already unified for these metrics. A broader framework spanning arbitrary embeddings, all study inference, or a new multiset contract is **proposed**, not an existing capability. Extensions must preserve explicit capabilities and method meaning; see [component extension guide](../architecture/components.md).

## Fit quality and CV gating

Fit quality is assessed separately from numerical acceptance: see [fit quality, quality-gated refitting and CV gating](fit-quality.md) (implemented 2026-12-01, not yet executed; thresholds provisional).

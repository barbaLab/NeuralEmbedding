# R03 NeuralDynamics implementation map — 2026-10-16

Scope: P0.1–P0.3, then P1.1/P1.3 of the supplied v1 specification. The repository is `C:/Users/fedba/Documents/MATLAB/NeuralEmbedding`, branch `feature/ne-perf-baseline`, with pre-existing uncommitted optimization changes. No separate NeuralDynamics repository was found under Documents/MATLAB. This map was written before implementation. Existing snapshots and results are read-only.

## Existing interfaces

| Responsibility | Actual insertion point / shape |
|---|---|
| Count object and adapters | `@NeuralEmbedding/NeuralEmbedding.m`, `+datareader/read.m`, `trials.m`; trial cells contain **units × bins**, not trials × bins × units. Numeric arrays use units × bins × trials. |
| Preprocessing / model fitting | `+embedding/fit.m`, `+embedding/+internal/`; PCA/FA/GPFA training preprocessing retained in fitted model. |
| Masked prediction | `+embedding/predictHeldout.m`, `predictionScore.m`, `conditionalCompositeDensity.m`. P0.4 regularization and rescue registry remain a later milestone. |
| Nested model validation | `+embedding/crossValidate.m`, `selectDimension.m`, `cvOptions.m`, `folds.m`. Explicit outer IDs supported, but inner folds currently regenerated; default blocked mode follows saved group order. |
| Metric dispatch | `+metrics/input.m`, `evaluate.m`, `registry.m`, `+compute/`; trajectory cells contain **bins × dimensions**. Existing metric result/export contracts retained. |
| Execution / resume | `+execution/planJobs.m`, `runJobs.m`, `runOne.m`, atomic result writes and input/config/source hashes. Existing runner left unchanged. |
| Private R03 configuration | ignored `custom/r03Config.m`, `r03FromNE.m`, `r03FromTank.m`, `run_R03_embedding_validation.m`, `buildNEobject_R03LesionStudy_revised.m`. |

## Reviewed authority and provenance blockers

Reviewed run: `//10.187.25.134/BarbaLab/R03/Results/NeuralDynRes`; local read-only review: `outputs/neuraldynres_review_20261016`. Available: `inputs.mat`, `plan.mat`, `code_manifest.csv`, `configuration.json`, six `custom_source/` snapshots, saved fold sums and `scientific_review.md`. A source-hash comparison and immutable-reference regression will be exported beside this map.

The reviewed normalized inputs contain 44 sessions from 11 animals (25 Pre, 19 Post); selected trials were reduced by legacy within-animal count matching. Stored trials are outcome sorted. `trialIds` are stored-row IDs, not independently established acquisition IDs. Synthetic one-row `groupIds` do **not** establish nonoverlap. Absolute acquisition timing is absent. Validated longitudinal row tracking was confirmed by the owner, but the available sessions do not contain a source-channel/cluster matching table. RFA/PM aliases must be canonicalized with their original labels retained. Both areas occupy units of the same saved trial matrix; this supports internal array pairing, but physical trial identity/event provenance still requires source evidence before validated simultaneous conclusions.

Full-source follow-up: the original NE MAT file contains 5,049 stored trials. K15 has 8 unassigned-area rows in preLesion1 and 2 each in postLesion1/2. The old cohort adapter rejects unequal/missing area vectors. The new adapter normalizes sessions individually and archives these native rows as `UNKNOWN`, QC-excluded with `SOURCE_AREA_UNASSIGNED`; no area is imputed from another session. This is an availability/metadata blocker, not evidence against the owner's validated row tracking. The original adapter/data remain untouched. Natural-population development inputs retain all 5,049 stored grasp-aligned rows; the legacy 3,404 selected subset is reconciled separately and is not silently used as a new inclusion rule.

No chronology, group independence, unit-quality record or physical-trial mapping will be invented. The legacy adapter will retain source row indices and mark unavailable fields unknown. Missing raw provenance blocks validated CV/joint claims; explicitly requested provisional diagnostics may run with that status. Old numerical results remain diagnostic references, not acceptance targets for new CV.

## Additive interfaces and dependency graph

1. `datareader.trialManifest`, `unitManifest`, `auditProvenance`, `legacySession`: full stored population, selected mask, three-state evidence, exact row mappings. Unknown differs from false and true. Optional supplied authoritative manifests can recover provenance without changing old objects.
2. `datareader.ensembleViews`: key-based alignment, bin/event checks, common-trial RFA/S1/JOINT and separately labelled maximal-coverage area views. Compound unit keys; no missing-trial filling. Alignment losses exported.
3. `embedding.splitRegistry`, `registryFolds`: canonical group assignment, outcome stratification without balancing/trimming, group-count based fold reduction, fully training-contained inner folds, explicit registry validation. New optional `cvOptions.splitRegistry` connects existing `crossValidate`/`selectDimension`; absent option preserves legacy behavior.
4. `metrics.taskReliability` plus `metrics.evaluate(...,'taskReliability')` adapter: observation-space training-only event/constant templates, pooled SSE ratios, independent-training-half centered cross-products, raw and normalized shape consistency, support and per-trial/time/unit contributions. No latent fit dependency.
5. `metrics.ensembleControl`: natural units, deterministic repeated equal-count-per-area subsets and training-only area block scaling. Native unit IDs and contributions retained; shared registry required.
6. Private `custom/run_R03_neuraldynamics.m` and config: `audit_only`, `validation_smoke`, `r03_full` observation-space profiles, immutable source/config/input hashes and atomic keyed session artifacts. No legacy global trial-count matching and no outcome balancing. `examples/task_reliability_workflow.m` documents generic APIs.

Dependency graph: normalized counts + authoritative/source manifest → audited population → keyed common views → shared nested registry → task reliability → count/balance controls → immutable exports. Blocked provenance propagates; diagnostics cannot promote a gate. P0.4, P1.2, transfer, residual decoding, CCA, animal-level inference and manuscript figures are outside this increment.

## Verification plan

Automated synthetic tests: imbalance/single-condition support; row-permutation invariance; repeated/overlapping windows; unknown/false provenance; chronology refusal; keyed S1 reorder; mismatched bins/events/missing areas; shared inner/outer folds and target-leakage detection; training-only transformations; reproducible signal under rate/noise/jitter changes; independent negative controls; equal-area counts and dominance; determinism and resume. Run existing tests for API regression. Real-data smoke is an audit and optional explicit provisional measurement, never a biological contrast. Reconstruct archived fold ratios from saved sums without refitting or modifying their source artifacts.

# Inspection scope

[Audit report](../../project/documentation-status.md)

Focused source/function-block reads, supplemented by source searches and executed checks. This is an architecture/documentation audit, not a line-by-line review of every file. The hash inventory is broader than the inspected set and does not imply code review.

## Substantive source inspection

- [@NeuralEmbedding/NeuralEmbedding.m](../../../@NeuralEmbedding/NeuralEmbedding.m)
- [@NeuralEmbedding/findEmbedding.m](../../../@NeuralEmbedding/findEmbedding.m)
- [@NeuralEmbedding/metricInput.m](../../../@NeuralEmbedding/metricInput.m)
- [@NeuralEmbedding/computeMetrics.m](../../../@NeuralEmbedding/computeMetrics.m)
- [+embedding/fit.m](../../../+embedding/fit.m)
- [+embedding/options.m](../../../+embedding/options.m)
- [+embedding/transform.m](../../../+embedding/transform.m)
- [+embedding/infer.m](../../../+embedding/infer.m)
- [+embedding/inferCausal.m](../../../+embedding/inferCausal.m)
- [+embedding/cvOptions.m](../../../+embedding/cvOptions.m)
- [+embedding/crossValidate.m](../../../+embedding/crossValidate.m)
- [+embedding/selectDimension.m](../../../+embedding/selectDimension.m)
- [+embedding/conditionalCompositeDensity.m](../../../+embedding/conditionalCompositeDensity.m)
- `+embedding/PCA.m` (removed on 2026-12-02; see `CHANGELOG.md`)
- [+embedding/+internal/prepareFold.m](../../../+embedding/+internal/prepareFold.m)
- [+embedding/+internal/fitPrepared.m](../../../+embedding/+internal/fitPrepared.m)
- [+embedding/+GPFA/+core_gpfa/make_K_big.m](../../../+embedding/+GPFA/+core_gpfa/make_K_big.m)
- [+embedding/+GPFA/+core_gpfa/exactInferenceWithLL.m](../../../+embedding/+GPFA/+core_gpfa/exactInferenceWithLL.m)
- [+metrics/registry.m](../../../+metrics/registry.m)
- [+metrics/input.m](../../../+metrics/input.m)
- [+metrics/fromEmbedding.m](../../../+metrics/fromEmbedding.m)
- [+metrics/evaluate.m](../../../+metrics/evaluate.m)
- [+metrics/export.m](../../../+metrics/export.m)
- [+metrics/ensembleControl.m](../../../+metrics/ensembleControl.m)
- [+metrics/taskReliability.m](../../../+metrics/taskReliability.m)
- [+metrics/+internal/options.m](../../../+metrics/+internal/options.m)
- [+metrics/+internal/radius.m](../../../+metrics/+internal/radius.m)
- [+metrics/+internal/result.m](../../../+metrics/+internal/result.m)
- [+metrics/+internal/finish.m](../../../+metrics/+internal/finish.m)
- [+metrics/+compute/trajectoryLength.m](../../../+metrics/+compute/trajectoryLength.m)
- [+metrics/+compute/trajectoryDispersion.m](../../../+metrics/+compute/trajectoryDispersion.m)
- [+metrics/+compute/tangling.m](../../../+metrics/+compute/tangling.m)
- [+metrics/+compute/effectiveDimensionality.m](../../../+metrics/+compute/effectiveDimensionality.m)
- [+metrics/+compute/sharedVariance.m](../../../+metrics/+compute/sharedVariance.m)
- [+metrics/+compute/subspaceAlignment.m](../../../+metrics/+compute/subspaceAlignment.m)
- [+metrics/+compute/eventConvergence.m](../../../+metrics/+compute/eventConvergence.m)
- [+metrics/+compute/flowPredictability.m](../../../+metrics/+compute/flowPredictability.m)
- [+metrics/+compute/taskPhaseDecoding.m](../../../+metrics/+compute/taskPhaseDecoding.m)
- [+metrics/+compute/localFlowConsistency.m](../../../+metrics/+compute/localFlowConsistency.m)
- [+execution/options.m](../../../+execution/options.m)
- [+execution/planJobs.m](../../../+execution/planJobs.m)
- [+execution/runJobs.m](../../../+execution/runJobs.m)
- [+execution/runOne.m](../../../+execution/runOne.m)
- [+execution/assembleRun.m](../../../+execution/assembleRun.m)
- [+execution/verifyRun.m](../../../+execution/verifyRun.m)
- [+performance/backends.m](../../../+performance/backends.m)
- [+performance/estimateMemory.m](../../../+performance/estimateMemory.m)
- [setupNeuralEmbedding.m](../../../setupNeuralEmbedding.m)
- [examples/embedding_workflow.m](../../../examples/embedding_workflow.m)
- [tests/run_all.m](../../../tests/run_all.m)
- [tests/testFramework.m](../../../tests/testFramework.m)
- [tests/testMetricSystems.m](../../../tests/testMetricSystems.m)
- [benchmarks/run_baseline.m](../../../benchmarks/run_baseline.m)
- [benchmarks/run_kernel_benchmarks.m](../../../benchmarks/run_kernel_benchmarks.m)

## Other evidence

Read existing root README/ARCHITECTURE/VALIDATION/CUSTOMIZATION/MULTISET_STATUS, metric contracts and decision notes, task_structure, NeuralDynamics implementation map, historical metric/harmonization verification JSON, CI workflow, and local optimization/NeuralDynamics handoff records. Inspected Git status/remotes/history and the canonical-reader migration commit message. Read the supplied SSD-SPEC-001 and the R03 charter/current behavioural decision record. The private study source and raw data were not audited exhaustively or copied.

## Fresh execution

The existing embedding_workflow and three selected suites are listed in [test strategy](../../validation/test-strategy.md). Additional assertions cover PCA functional/object persistence, post-load projection/metric and export. No source fixes, study fits, benchmark comparisons or new scientific findings were produced.

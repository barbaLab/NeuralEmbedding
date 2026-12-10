# First embedding: a verified synthetic workflow

[Documentation home](../index.md) · [What the measurements mean](../explanation/scientific-concepts.md)

This tutorial uses generated count trials, not recorded data. It teaches reading, fitting, inference and nested neural prediction. It does not demonstrate a biological effect.

## Prepare MATLAB

Open MATLAB in the repository root. R2024b is the audited development version. The example uses Statistics and Machine Learning Toolbox for parallel-analysis percentiles. No parallel pool, GPU, private study data or dependency download is needed.

```matlab
addpath(pwd);
addpath(fullfile(pwd,'examples'));
result = embedding_workflow();
assert(result.model.schemaVersion == 2);
assert(result.model.fitDiagnostics.converged);
disp(result.validation.summary);
```

The existing [embedding_workflow](../../examples/embedding_workflow.m) generates 12 trials of 6 units × 30 bins using seed 125, assigns 50 Hz sampling and explicit synthetic IDs, fits two-dimensional PCA, evaluates ranks 1 and 2 in 3 outer/2 inner folds, computes observed PR and 25-surrogate parallel analysis, and constructs an equivalent class object. These are demonstration settings, not recommended analysis defaults for a study.

Expect `data`, `model`, `latent`, `validation`, `observedPR`, `parallelAnalysis` and `object` fields. The summary has one row per outer fold/method; inspect `error` and `converged` alongside scores. Negative predictive R² is legitimate. Synthetic random counts need not show meaningful latent predictability.

For normal local setup, `setupNeuralEmbedding` adds the root and optional `custom/` folder. This tutorial adds only root/examples so it is independent of private configuration. Do not use `addpath(genpath(...))`: it exposes archived code and can change dispatch.

## Reuse the model and compute a descriptive metric

```matlab
model = result.model;
inferred = embedding.infer(model,result.data.counts,[],result.data.unitIds);
assert(isequaln(inferred.latent,result.latent.latent));
ne = result.object;
ne.Animal = "synthetic";
ne.Session = "documentation";
ne.Meta.MetricMetadata = struct('Phase',"simulation");
lengthResult = ne.computeMetrics('trajectoryLength');
assert(lengthResult.valid);
disp(lengthResult.value);
```

`trajectoryLength` is the median sampled polygonal path length across trials, conditional on this fitted representation. It is not speed, a population-level P value, or evidence of impairment. See its [contract](../metrics/trajectoryLength.md) for scaling and support.

The [audit script](../validation/audit-2026-10-27/verify_workflows.m) executes this workflow and verifies model/object restoration and selected tests. Results and exclusions are recorded in [documentation status](../history/documentation-status.md). Continue with [saving/loading](../how-to/saving-and-loading.md) or [working with embeddings](../how-to/working-with-embeddings.md).

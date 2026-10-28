# METHOD-002: whole-group nested neural prediction

Document contract version: 1 (2026-10-27). Status: implemented; evaluated scope is within-session neural prediction. Related: [SQ-001](../science/questions.md). Sources: [crossValidate](../../+embedding/crossValidate.m), [selectDimension](../../+embedding/selectDimension.m), [predictionScore](../../+embedding/predictionScore.m), [cvPrediction](../metrics/cvPrediction.md).

## Target and partitions

Hold out complete trial/dependence groups. Within each outer training partition, fit candidate ranks on inner training groups and evaluate leave-one-neuron-out prediction on separate inner validation trials. A target neuron's parameters may be learned from training trials, but its held-out values must not enter inference that predicts it. Select rank by equal-fold mean MSE; exact ties choose the smallest sorted rank. Every inner fold must produce a finite, converged candidate score.

Refit the selected rank on all outer training groups and score outer test groups. Training alone determines filtering, preprocessing, baselines and learned parameters. `crossValidate` archives inner losses/errors, outer models/scores and folds. Unconverged outer fits retain diagnostic scores with an error; downstream code must check convergence and errors explicitly. `selectDimension` supplies tuning scores only, not unbiased final performance.

## Measurements

All methods use the same unsmoothed transformed-count target. Squared errors and observation counts accompany mean errors. Baseline-relative prediction is

$$R^2_{baseline}=1-\frac{\mathrm{SSE}_{model}}{\mathrm{SSE}_{baseline}}.$$

Training-only constant responses and, when equal-length aligned trials permit, training-only event templates supply baselines. Negative scores are retained. A zero/unsupported denominator is not proof of perfect performance. Refer to [predictionScore](../../+embedding/predictionScore.m) and the [metric contract](../metrics/cvPrediction.md) for output-specific aggregation.

FA/GPFA can also return Gaussian conditional log densities for hidden targets; GPFA preserves the joint temporal covariance of a trial. Summing leave-one-neuron-out densities across targets is a **conditional composite**, not a single joint density across those neurons and not Poisson information in bits. See [conditionalCompositeDensity](../../+embedding/conditionalCompositeDensity.m).

## Grouping and provenance

Default blocked folds follow supplied order. Generated per-row groups do not prove independence or chronology. Overlapping windows and copies of one physical trial must remain together. The optional [splitRegistry](../../+embedding/splitRegistry.m) uses keyed manifests, group constraints, outcome-aware assignment and explicit support reductions; [registryFolds](../../+embedding/registryFolds.m) checks integrity and inner containment. It replaces both inner and outer membership when supplied. See [task provenance contract](../task_structure.md).

This cross-validation does not estimate prediction across animals. For an animal-level impairment claim, hold out whole animals through all preprocessing, feature selection and tuning in the downstream study pipeline. A within-animal neural score can be an animal-level feature; its trial count is not the biological sample size.

## Controls and evidence

Use target-corruption tests, explicit split membership assertions, train-only preprocessing checks and known-null datasets. Examine unconverged candidates, unit-filter changes, baseline denominator instability, rank, trial/unit counts and influential animals. Fix windows/binning/smoothing prospectively or tune them within training only. Masked PCA least squares and high-dimensional GPFA need explicit numerical robustness review.

The audit executes the PCA example and selected registry/edge-case tests. It does not repeat the full GPFA density, parallel-equivalence or backend suite. Exact scope: [verification record](../project/documentation-status.md). Neither execution success nor nominal CV naming establishes valid acquisition provenance.

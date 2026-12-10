# METHOD-002: whole-group nested neural prediction

Document contract version: 2 (2026-12-04; version 1, 2026-10-27, described the per-method engines this replaces). Status: implemented, not yet revalidated end to end; evaluated scope is within-session neural prediction. Related: [SQ-001](../science/questions.md). Sources: [crossValidate](../../+embedding/crossValidate.m), [cvTask](../../+embedding/+internal/cvTask.m), [cvSelect](../../+embedding/+internal/cvSelect.m), [predictUnits](../../+embedding/predictUnits.m), [cvPrediction](../metrics/cvPrediction.md).

## Target and partitions

Hold out complete trial/dependence groups. Within each outer training partition, fit candidate ranks on inner training groups and evaluate leave-one-neuron-out prediction on separate inner validation trials. A target neuron's parameters may be learned from training trials, but its held-out values must not enter inference that predicts it. Select rank by equal-fold mean MSE; exact ties choose the smallest sorted rank. Every inner fold must produce an accepted (`fitAcceptance`), finitely scored candidate and, when quality gating is on, pass fit quality or have no applicable checks.

Refit the selected rank on all outer training groups and score outer test groups. Training alone determines filtering, preprocessing, baselines and learned parameters. `crossValidate` archives one record per inner and outer fit (`stage`), with the same fields for every method. A rejected outer fit is not scored; downstream code must check `fitAccepted`, `inferenceStatus` and errors explicitly. The flat design (`design = "flat"`, the inner loop run on all trials) supplies tuning scores only, not unbiased final performance.

## Measurements

All methods use the same unsmoothed transformed-count target. Squared errors and observation counts accompany mean errors. Baseline-relative prediction is

$$R^2_{baseline}=1-\frac{\mathrm{SSE}_{model}}{\mathrm{SSE}_{baseline}}.$$

Training-only constant responses and, when equal-length aligned trials permit, training-only event templates supply baselines. Negative scores are retained. A zero/unsupported denominator is not proof of perfect performance. Refer to [predictUnits](../../+embedding/predictUnits.m) and the [metric contract](../metrics/cvPrediction.md) for output-specific aggregation.

PCA (as probabilistic PCA), FA and GPFA can also return Gaussian conditional log densities for hidden targets; GPFA preserves the joint temporal covariance of a trial. Summing leave-one-neuron-out densities across targets is a **conditional composite**, not a single joint density across those neurons and not Poisson information in bits. See [conditionalCompositeDensity](../../+embedding/+internal/conditionalCompositeDensity.m).

## Grouping and provenance

Default blocked folds follow supplied order. Generated per-row groups do not prove independence or chronology. Overlapping windows and copies of one physical trial must remain together. The optional [splitRegistry](../../+embedding/splitRegistry.m) uses keyed manifests, group constraints, outcome-aware assignment and explicit support reductions; [registryFolds](../../+embedding/+internal/registryFolds.m) checks integrity and inner containment. It replaces both inner and outer membership when supplied. See [task provenance contract](../task_structure.md).

This cross-validation does not estimate prediction across animals. For an animal-level impairment claim, hold out whole animals through all preprocessing, feature selection and tuning in the downstream study pipeline. A within-animal neural score can be an animal-level feature; its trial count is not the biological sample size.

## Controls and evidence

Use target-corruption tests, explicit split membership assertions, train-only preprocessing checks and known-null datasets. Examine unconverged candidates, unit-filter changes, baseline denominator instability, rank, trial/unit counts and influential animals. Fix windows/binning/smoothing prospectively or tune them within training only. Masked PCA least squares and high-dimensional GPFA need explicit numerical robustness review.

The audit executes the PCA example and selected registry/edge-case tests. It does not repeat the full GPFA density, parallel-equivalence or backend suite. Exact scope: [verification record](../history/documentation-status.md). Neither execution success nor nominal CV naming establishes valid acquisition provenance.

## Held-out validation

```matlab
cv = embedding.crossValidate(D,["PCA","FA","GPFA"],[1 2 3 4 6], ...
    struct('folds',3,'innerFolds',3,'foldMode','blocked', ...
    'groupIds',trialGroups,'fitOptions',p, ...
    'execution',struct('ExecutionMode','cohort')));
disp(cv.summary)
```

Outer folds hold out whole trial groups. Inner folds select dimension through leave-one-neuron-out prediction on separate validation trials. Target-neuron loadings use training observations; withheld test values never enter the inference predicting them. PCA uses the Gaussian conditional of probabilistic PCA (Tipping & Bishop 1999: the PCA subspace with isotropic noise equal to the mean discarded training eigenvalue); FA/GPFA use conditional posterior inference. Unfittable, rejected or unscored candidates are ineligible. Exact ties choose the smallest rank. Candidate errors, folds and fitted outer models are saved.

Every method predicts the **same unsmoothed transformed-count target**. MSE and predictive R² are reported against a training-only constant response and, for equal-length aligned trials, a training-only event-locked mean. Negative R² is valid. Tuning averages fold MSE equally; scores also retain squared error and observation counts. Overlapping windows must share a group ID. Blocked folds follow input order, so supply trials chronologically. These scores measure within-session neural prediction, not behavioural prediction across animals.

Flat cross-validation on all trials (`design = "flat"`) tunes a final full-data descriptive fit. Its tuning loss is not an unbiased performance estimate; use outer-fold scores. Bin width and PCA smoothing are fixed per run. Prespecify them or add a correctly nested search before comparing predictive performance; choosing them on outer-fold results reuses the test data.

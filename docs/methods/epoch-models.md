# Epoch-conditioned latent models — method contract v1

Status: exploratory implementation; computational evidence is listed in the [validation record](../validation/epochs-2026-10-29/README.md). No animal-level inference or biological validation is implied.

## Sampling and validation

`stratifiedOutcomeGroup` unions original-trial identity, declared dependence groups and known overlapping absolute windows. It uses a local seeded stream to distribute independent groups across folds. Each feasible train/test partition contains Success and Failure; fold count is limited by minority-class group support. No observations are duplicated or outcome proportions forced to 50:50. Single-condition CV is labelled separately. Insufficient mixed-outcome support blocks the plan unless `OutcomeFallback='grouped'` is explicitly selected. Inner folds are generated only within each outer training partition. Unsupported inner selection remains an explicit failed fold, never an apparently valid low-dimensional result.

Historical `grouped` mode remains compatible. Chronological mode requires verified acquisition order and is a distinct temporal-transfer question. Physical-trial counts and proportions, group membership, fold roles, seeds and feasibility reasons are saved. Training preprocessing and dimension selection reuse the existing nested CV implementation on fitting-window observations only.

## Windows, normalization and inference

Windows select bin centers in `[event+a,event+b)`, with complete coverage checked against bin edges. Pre-reach excludes the onset boundary. No zero padding is used. Pre-smoothing is deliberately rejected in this interface: implementing boundary-safe smoothing requires a separate explicit contract. Raw time axes and event annotations are preserved. Metric masks never refit the model.

PCA uses the frozen training transform, observation mean and unwhitened orthonormal basis. FA uses its frozen Gaussian posterior, not a loading transpose. GPFA rebuilds temporal covariance for the requested inference length with all fitted parameters frozen. Its full-trial posterior is offline smoothing that uses future observations. Posterior covariance remains method-specific; deterministic PCA does not acquire artificial uncertainty.

GPFA restart parameters, likelihood histories, convergence and candidate failures are retained. Diagnostics flag timescales below bin width or at/above the fitting duration. These flags expose possible weak identification; they are not a statistical identifiability test. Numerical convergence and direct posterior agreement do not establish reliable kernel identification in a short noisy trial. Inspect restart/window sensitivities and rank-dependent failures before interpretation.

## Measurements

`epochSummary` reports each trial's RMS radius around its epoch mean and polygonal path length in unwhitened orthogonal observation coordinates. Reconstruction MSE is pooled over held-out bins and retained units in transformed count units. It is fully observed reconstruction, distinct from the leave-neuron-out predictive score saved by fitting-epoch CV.

For PCA, target-epoch observations are transformed using training parameters, then centered at the pooled held-out target mean. Capture is `sum((W'*B).^2,'all') / sum(B.^2,'all')`. Dimension-matched capture divides the numerator by the sum of the largest d squared singular values of B. Target SVD supplies a descriptive upper bound, not another independent prediction result. Zero target variance yields undefined capture with a reason. FA/GPFA do not receive this PCA-specific score.

Registered trajectory length and leave-one-original-trial-out dispersion are also evaluated separately within each outcome, with both raw and epoch-radius-normalized values. They retain existing metric versions and support rules. Event-relative unequal grids are not interpolated: unsupported dispersion is reported. These metrics are descriptive conditional on each supplied outer model; saved fitting IDs establish its held-out provenance. Duration, trial mixture, retained rank and normalization must accompany comparisons. A small projection outside the fitting epoch can reflect omitted dimensions rather than diminished activity.

Separate session/phase models retain non-identifiable axes. No cross-phase coordinate comparison or longitudinal matching is inferred. Applying a saved model across phases requires documented matched-unit identities, compatible ordering and an explicit scientific comparison; use the existing frozen inference interface only after establishing those conditions. Pooled population structure alone does not establish communication or directionality.

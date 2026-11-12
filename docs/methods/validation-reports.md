# METHOD-005: descriptive neural embedding validation reports

**Status:** Implemented; synthetic software checks pass in MATLAB R2024b with gramm ([verification record](../validation/workflow-2026-10-29/README.md)). Not scientifically validated; no real-data report has been reviewed.

## Purpose and population

The current concise calls are `reporting.summarize`, `reporting.plot` and
`reporting.export`; the longer names remain compatible. `validateNE` supplies
complete cohort records. Reports retain each backend's `scoreSpace` and
`scoreDefinition` alongside outer rows. The definitions below describe the
default countModels backend; another projection must declare its scoring target.
See the [current contract](../reference/ne-pipeline.md) and
[verification limits](../validation/ne-pipeline-2026-11-05/README.md).

Normalize and display existing `embedding.crossValidate` results without
recomputing any fitted model, tuning rule or predictive score. The population
is within-session whole-trial / group-held-out neural prediction. Folds are
technical evaluations and not biological replicates; cross-animal inference
requires whole-animal holdout and separate prespecified models.

## Data and definitions

`outerFolds` has one row per outer method x fold x animal x session x area x
run. Finite values may be negative. `innerCandidates` has one row per
candidate dimension x inner fold x outer fold, including original `Inf`
losses and error strings. `finalFits` stores final full-data descriptive models
as a separate role, never as an additional outer-fold observation.

The displayed predictive score is `1 - SSE_model / SSE_training_baseline`.
There are two non-interchangeable baselines, a constant and an event-aligned
one. Prediction is scored in the model's transformed-count space, not firing
rate. MSE values across different signal scales require caution.

`sessionSummaries` averages **only complete valid outer-fold scores**. It
reports requested vs valid fold numbers and status as `valid`, `partial` or
`failed`. `groupSummaries` first summarizes sessions within each animal x
phase x area x method and labels the session support. It does not compute
confidence intervals or biological significance tests.

## Numerical and provenance validity

The raw CV record retains candidate loss matrices and failure messages.
When those details are missing, rank coverage is unavailable; it is not
inferred from selected ranks. Missing group/trial information is represented
as `NaN` or `unknown`. A report that rendered successfully is not a scientific
validation of the model or the population dynamics.

When an execution `run` includes both detailed records and a flat
`run.validation` table, score values and counts are compared. Disagreements
are placed in `integrity`, not silently resolved by picking one version.

## Graphics

`gramm` plots performance, paired animal-session descriptors, selected ranks,
rank coverage, fit health, sampling and provenance. All plotted values are
saved as figure source-data tables. No inferential SEM, hypothesis tests or
fold-level confidence bands are generated. Missing panels are explicitly
marked unavailable, not zero. Before publication, check the grouping,
physical sizes, axis labels, signal scaling, and exact figure source tables.

## Failure conditions and unsupported claims

Malformed result structures, duplicate fold keys, wrong candidate matrices
or mismatched group/trial lengths fail rather than silently reconciling
observations. Actual acquisition chronology, true overlap dependencies and
animal identity must be supplied by the acquisition source. The system cannot
infer them from row indices or session filenames. A zero or positive held-out
score alone does not demonstrate organized task dynamics or identify a causal
substrate of impairment.

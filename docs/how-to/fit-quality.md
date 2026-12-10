# Check fit quality, refit and gate fits on cross-validation

[Documentation home](../index.md) · [Method](../methods/fit-quality.md) · [ADR-0006](../decisions/ADR-0006-fit-quality-and-cv-gating.md)

Status: added 2026-12-01, **not yet executed**. Thresholds in `default-v1` are provisional. Run `tests/testFitQuality.m` first.

## 1. Fix the policy before fitting

```matlab
policy = embedding.fitQualityPolicy();                       % "default-v1"
policy = embedding.fitQualityPolicy(struct('maxRoughness', .25, ...
    'refit', struct('maxAttempts', 6)));                     % named "custom"
legacy = embedding.fitQualityPolicy("none");                 % earlier behaviour
```

Record the policy name, version and every threshold in the study's decision record before any refit. Never change thresholds after seeing biological results.

## 2. Judge a fit you already have

```matlab
model = embedding.fit(counts, 'GPFA_FREQUENCY', p);
q = embedding.fitQuality(model, counts, policy);   % counts = the training trials
q.status            % "pass" | "flag" | "notAssessed"
q.reasons           % failed check names
q.checks            % one row per check: value, threshold, applicable, passed
q.latents           % timescale, roughness (empirical and implied), loading spread, share
reporting.plotFitQuality(q);
```

For a `NeuralEmbedding` object with attached models: `r = ne.fitQuality('Plot', true);`.

## 3. Fit with automatic refit

```matlab
[model, report] = embedding.fitWithQuality(counts, 'GPFA_FREQUENCY', p, struct('policy', policy));
report.status       % "pass" | "passAfterRefit" | "flagged" | "rejected"
report.attempts     % every attempt: seed, timescale floor, acceptance, quality, objective
```

The first attempt is identical to `embedding.fit`. Later attempts change the seed; for frequency GPFA, after a timescale or roughness failure, the second half of the budget adds a timescale floor of `policy.minTimescaleBins` bins. Only accepted, passing attempts are eligible; unconstrained fits are preferred; the training objective breaks ties.

## 4. Cross-validate with the same procedure

```matlab
cvOpts = struct('design', "flat", 'score', "trialScore", 'folds', 3, 'groupIds', groups, ...
    'fitOptions', p, 'quality', struct('policy', policy, 'refit', policy.refit));
cv = embedding.crossValidate(counts, 'GPFA_FREQUENCY', [1 2 3 4 6 8 10 12], cvOpts);
cv.byDimension(:, {'dimension', 'nFitAccepted', 'nQualityPass', 'meanScore'})
cv.selectedDimension   % NaN if no rank has every fold accepted, scored and passing
```

Use the same `refit` settings here and in step 3, so CV validates the procedure that produced the analysed model.

## 5. Gate the analysed full-data fit

```matlab
[gate, model] = embedding.cvGate(cv, model);   % model carries model.cvGate
gate.status            % "pass" | "flag" (usable, reported) | "fail" (not usable)
gate.reasons
reporting.plotCVQuality(cv, 'Gate', gate);
```

`metrics.evaluate` refuses a model whose `fitQuality` is flagged (policy `gateMetrics`) or whose `cvGate` failed, with status `fitQualityFlagged` or `cvGateFailed`. Treat those as exclusions defined in advance, and report them.

## 6. Look across sessions before any biology

```matlab
T = reporting.fitQualityTable(qualities, labels);   % labels: table of Animal, Session, Phase, Area
reporting.plotQualityCohort(T, 'GroupBy', "Phase");
```

An imbalance of flagged fits between groups (for example more flags after an intervention) is a finding about the data and the method. Report it; do not repair it by dropping sessions.

## Limits

- The checks never use task events, outcomes, phases or behaviour; they cannot tell whether a fit captures the task, only whether it is identified and free of known pathologies.
- Passing quality is not biological validation.
- The classical PCA/FA/GPFA pipeline (`execution.countModels`, `embedding.crossValidate`) is not wired yet; call `fitQuality` and `cvGate` directly.

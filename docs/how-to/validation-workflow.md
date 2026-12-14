# Session arrays, frozen models and gramm reports

**Current API:** implemented candidate; [MATLAB verification remains pending](../validation/ne-pipeline-2026-11-05/README.md).
The earlier [29 October verification](../validation/workflow-2026-10-29/README.md)
covers the earlier attachment/report patch only.

Run `setupNeuralEmbedding`. Install `gramm` separately to draw figures; count
fitting and report tables do not require it. Source help owns defaults; see the
[pipeline contract](../reference/ne-pipeline.md) for identities, splits and backends.

## Validate one session or an array

```matlab
% NE contains one NeuralEmbedding handle per session, in any array shape.
cfg = execution.config(struct( ...
    'methods', ["PCA", "FA", "GPFA"], ...
    'dimensions', [1 2 3 4 6 8], ...
    'foldMode', 'random', ...
    'binWidthMs', 20));

% Set these explicitly when required by the scientific question.
cfg.matchUnits = false;
cfg.matchTrialCounts = false;
cfg.execution.ExecutionMode = 'cohort';
cfg.execution.MaxWorkers = 4;
cfg.execution.MaxInFlight = 4;

% Use a new directory outside the source checkout.
outDir = fullfile(tempdir, 'ne_validation_001');
run = validateNE(NE, cfg, outDir);
```

Use `ExecutionMode='serial'` without Parallel Computing Toolbox. The wrapper
extracts raw counts and applies configuration, leaving existing objects, fits and
display masks untouched. With no `areas`, it discovers stored area labels. It
does not infer study phase or longitudinal unit tracking. A scalar uses the same
entry point.

A random/blocked designation alone does not establish acquisition independence.
Use a keyed audited split registry when available, and `provenancePolicy='verified'`
when that gate is required. The default records unverified inputs as provisional.

To reuse completed matching jobs:

```matlab
cfg.execution.Resume = true;
run = validateNE(NE, cfg, outDir);
```

Changed data, code, backend dependencies, selections or scientific options require
a new directory. Execution-only options do not change scientific job identity.

## Inspect and plot frozen results

```matlab
report = reporting.summarize(run);
disp(report.sessionSummaries);
disp(report.innerCandidates); % Failed and unavailable candidates are retained.

figures = reporting.plot(report, ...
    'Panels', ["performance", "pairedSessions", "selectedRank", ...
               "rankCoverage", "fitHealth", "sampling", "provenance"]);

manifest = reporting.export(report, figures, fullfile(outDir, 'report'), ...
    'Formats', ["pdf", "png", "svg"]);
disp(manifest.warnings);
```

The longer `summarizeEmbeddingValidation`, `plotEmbeddingValidation` and
`exportEmbeddingValidation` names remain supported. Neither form fits a model.
Reports retain backend score-space definitions and figure source CSVs. Inspect
export warnings; unsupported/failed work is never converted to a score of zero.

The `pairedSessions` panel pairs the session phases `"pre"` and `"post"` by
default; pass `'Phases', ["baseline", "followup"]` (in plotting order) for
other phase labels.

## Attach compatible validation explicitly

```matlab
[NE, attached] = attachRun(NE, run);
disp(attached);
save(fullfile(outDir, 'sessions_with_validation.mat'), 'NE', '-v7.3');
```

This appends validation history after checking all available records. It preserves
the descriptive models and masks. The object's full binned population must match
the count/time hashes, ordered IDs and bin width of the run. A current display
mask does not alter that source-population check.

CV retains its own training-only preprocessing and outer fits. Attaching it does
not mean the object's separate descriptive model generated the held-out scores.

## Restore the exact selected descriptive fit

A cropped, matched or sampled run can legitimately differ from the original
objects. Use its saved analysis population instead of attaching it to full data:

```matlab
inputs = load(fullfile(outDir, 'inputs.mat'), 'sessions');
sessionIndex = 1;
areaIndex = 1;
records = run.results{sessionIndex, areaIndex};  % execution.record structs
cv = records{cellfun(@(r)r.kind == "cv", records)};
fit = records{cellfun(@(r)r.kind == "model" && r.options.method == "GPFA", records)};
fitRecord = fit.payload;

ne = NeuralEmbedding.fromSessionFit(inputs.sessions(sessionIndex), fitRecord, ...
    'Area', cv.area, 'SourceID', string(run.execution.manifest.runId));
ne.attachValidation(cv.payload, cv.area, ...
    'SourceID', string(run.execution.manifest.runId));
ne.addRecords(records);

ne.NumPC = min(3, fitRecord.model.options.dimension);
if ne.NumPC >= 3
    ne.plot3(20);
end
save(fullfile(outDir, 'selected_session.mat'), 'ne', '-v7.3');
```

For an all-unit job named `All`, use the object's `AllNeurons` area label in
attachment/reconstruction. The factory performs frozen inference without fitting.
New pipeline models additionally verify source count/time identity. Old models
without these fingerprints retain their original, weaker import checks.

## Scalar compatibility API

```matlab
ne.aMask = "RFA";
cv = ne.validateEmbedding("PCA", [1 2 3], ...
    struct('foldMode', 'random', 'folds', 3, 'innerFolds', 2, 'seed', 17));
```

The existing method still appends history and preserves its explicit seed. It
delegates to the shared area backend, requires all trials/full time coverage and
does not replace `Model`. Use `validateNE` for array inputs and explicit sampling,
distributed jobs or resumable runs.

## Scientific interpretation

Outer folds estimate within-session neural prediction. Inner losses tune rank.
Selected rank is conditional on candidate coverage and convergence, rather than
a direct intrinsic-dimensionality estimate. R² values are relative to the declared
training baselines; negative values remain visible. For countModels they are in
transformed-count space. MSE need not be comparable across differently scaled
populations.

Folds, units and trials are not independent animals. The reporting layer computes
no biological confidence intervals or significance tests. Animal-level
relationships and information beyond anatomy/local activity remain downstream
questions. A successful run or plot does not validate a dynamics interpretation.

See [the complete synthetic example](../../examples/ne_array_workflow.m),
[report method](../methods/validation-reports.md) and
[ADR-0004](../decisions/ADR-0004-session-array-validation.md).

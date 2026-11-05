# Fitted objects, independent validation and gramm reports

**Implementation state:** Implemented and exercised on synthetic data in MATLAB R2024b with gramm
([verification record](../validation/workflow-2026-10-29/README.md)). Real R03 runs have not been
reported with this workflow.

## Setup and prerequisite

From MATLAB, run `setupNeuralEmbedding`. The core reporting tables require no
extra plotting package. To draw validation figures, install `gramm` separately
on your MATLAB path. This patch does **not** redistribute or install gramm.

Follow `../project/MATLAB_STYLE_SPEC.md` for code and comments, and
`../project/SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md` for reproducibility.

## 1. Interactive object from a saved full-data fit

```matlab
% The session must contain original counts, time, area and all stable IDs.
% A run.results record alone does not reconstruct the source counts.
fitRecord = record.models.GPFA;
ne = NeuralEmbedding.fromSessionFit(session, fitRecord, ...
    'Area', "RFA", 'Method', "GPFA", 'SourceID', "R03-run-001");

ne.attachValidation(record.validation, "RFA", 'Scope', "withinSession");
ne.NumPC = min(3, fitRecord.model.options.dimension);

save('session_interactive.mat', 'ne', '-v7.3');
```

The factory performs **frozen inference but no fitting**. `attachModel` rejects
nonconverged models, wrong input-unit order, incompatible bin width, wrong
training-trial IDs when recorded and fold-role models. It does not prove data
checksum identity: use an independently verified source manifest.

`ne.plot3` and `ne.animate3` require at least three displayed dimensions.
Do not call them with a lower-rank model; use other plots for those models.

## 2. Fit descriptively and validate independently

```matlab
ne = NeuralEmbedding(session, 'fitOptions', struct( ...
    'dimension', 3, 'binWidthMs', 20));
ne.aMask = "RFA";
ne.findEmbedding('PCA');        % Descriptive fit.

cvOptions = struct('foldMode', 'random', ...
    'outerFolds', 3, 'innerFolds', 2, 'seed', 20261029);
cv = ne.validateEmbedding(["PCA", "FA", "GPFA"], 1:8, cvOptions);
```

`validateEmbedding` **does perform fitting** inside nested CV; it does not
replace `ne.Model`. A blocked/random split designation is not evidence that
original acquisition overlap or trial provenance is valid. Use an audited
split registry when available. With raw data that were already binned, keep
`binWidthMs` consistent with the actual observed sample width.

Read the original result via `ne.ValidationResults` or
`ne.validationFor("RFA", 'Method', "PCA")`. Never call
`ne.findEmbedding` solely to create a validation report.

## 3. Report without refitting

```matlab
report = reporting.summarizeEmbeddingValidation(ne);
disp(report.sessionSummaries);
disp(report.innerCandidates);  % Contains failed candidate ranks.

figures = reporting.plotEmbeddingValidation(report, ...
    'Panels', ["performance", "pairedSessions", "selectedRank", ...
               "rankCoverage", "fitHealth", "sampling", "provenance"]);

manifest = reporting.exportEmbeddingValidation(report, figures, ...
    fullfile(pwd, 'new_validation_report_001'), ...
    'Formats', ["pdf", "png", "svg"]);
```

`exportEmbeddingValidation` refuses nonempty target directories. Each figure
has an accompanying source CSV. Export failures are returned in
`manifest.warnings`; inspect them rather than assuming every graphic saved.
The report writes `outerFolds.csv`, `innerCandidates.csv`, `finalFits.csv`,
`sessionSummaries.csv`, `groupSummaries.csv` and `integrity.csv` **when
available**, plus `report.mat` and metadata/manifest JSON.

A complete R03 run can be reported independently:

```matlab
report = reporting.summarizeEmbeddingValidation(run);
```

This consumes `run.results` for nested-fold details and compares available
`run.validation` flat scores to the reconstructed records. It cannot recreate
inner errors from only a flat CSV.

## Interpretation boundaries

- `r2Constant` and `r2Event` are separate baseline-relative held-out
  neural-prediction scores in transformed-count space. Negative values are
  valid observations. Failed fits must not be converted to zeros.
- An inner-candidate loss is **tuning evidence**, not outer held-out evidence.
- Frequency of selected latent dimension is not intrinsic dimensionality if
  high-rank fits have missing or failed coverage.
- Sessions, folds, trials and units are not independent animals. Paired-phase
  figures are descriptive only; no fold-based group CIs or tests are generated.
- For R03, no attempt can be made to generalize grasp-aligned reach trials to
  no-attempt trials without additional data.
- Runtime failures and unfinished tasks remain reported as failures; do not
  treat an empty graph as an effect of zero.

See `../methods/validation-reports.md`, `../methods/held-out-validation.md`.

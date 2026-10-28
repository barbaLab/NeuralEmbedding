# Verification strategy and current coverage

[Audit evidence](../project/documentation-status.md) · [Scientific validation](scientific-validation.md)

## Checks executed in this audit

The [audit runner](audit-2026-10-27/verify_workflows.m) executes the existing synthetic embedding workflow, asserts model/trajectory consistency, saves/restores functional and class records, repeats frozen projection and trajectory-length evaluation, exports a metric, and runs three existing test files. **46 tests passed, 0 failed, 0 incomplete** on MATLAB R2024b Update 6. The workflow/persistence/export assertions are additional checks, not added to the 46-test count.

| Suite | Passed | Scope |
|---|---:|---|
| [testFramework](../../tests/testFramework.m) | 10 | Reader formats/metadata, options, class agreement, active/archived dispatch, dimension selection and diagnostics |
| [testMetricEdgeCases](../../tests/testMetricEdgeCases.m) | 9 | Covariance/scale, flow, matching, convergence, negative prediction, decoder and forecast edge cases |
| [testNeuralDynamics](../../tests/testNeuralDynamics.m) | 27 | Evidence gates, shared group splits, view pairing, train-only task preprocessing, rate/noise/jitter controls, support, locking and exports |

Per-test records and source/environment binding: [results CSV](audit-2026-10-27/test_results.csv), [summary](audit-2026-10-27/summary.json), [environment](audit-2026-10-27/environment.json), [source manifest](audit-2026-10-27/source-files.csv).

## Existing broader coverage, not fully rerun here

The tests folder also contains embedding convergence/inference, metric algebra/controls, predictive density, future corruption, matched sampling, serial/parallel agreement, scheduler/resume/corruption, prepared folds, masked-prediction/backend parity and geometric backend tests. Use [tests/run_all](../../tests/run_all.m) for the complete core suite. The helper asserts no failures but permits incomplete tests; the [CI definition](../../.github/workflows) additionally rejects skips. Inspect both conditions when reporting success.

The local CI configuration targets R2024b Windows and installs Statistics and Machine Learning plus Parallel Computing toolboxes. It exports JUnit/log artifacts and excludes private `custom/` tests. This audit inspected configuration, not a remote CI run. It did not add CI, change contribution policies, or run the entire suite.

## Proportionate verification for future changes

Use analytic/property tests for formulas and coordinate behavior; integration tests for reader→fit→metric→export; corruption/identity tests for checkpoints; hidden-target/future-corruption tests for information boundaries; synthetic controls for scientific interpretation. Changes affecting numerical output need relevant convergence/failure/robustness review and downstream revalidation. Performance claims need matched numerical parity and benchmark artifacts.

Current documentation verification checks relative files/anchors, navigation, fenced examples and Mermaid parsing/rendering where available. The actual outcome and limitations are in the [audit record](../project/documentation-status.md). Visual display helpers, optional GPU/MEX/gramm environments and cross-version MAT compatibility require their own targeted checks; passing unrelated tests is insufficient.

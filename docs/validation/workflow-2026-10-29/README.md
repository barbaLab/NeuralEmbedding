# Workflow integration verification — 29 October 2026

The [validation workflow](../../how-to/validation-workflow.md) attaches a saved full-data fit to a `NeuralEmbedding` object, stores nested-CV history and reports it with gramm ([ADR-0003](../../decisions/ADR-0003-model-attachment-and-validation-state.md), [method](../../methods/validation-reports.md), [specification NE-SPEC-003](../../project/NEURAL_EMBEDDING_WORKFLOW_INTEGRATION.md)). The 22 files of the supplied patch were installed byte-identical to `PATCH_MANIFEST.csv`; this record covers the first MATLAB execution of that code.

Environment: MATLAB R2024b on Windows, gramm from the user's MATLAB Add-Ons folder (revision not recorded), batch mode. Stochastic fixtures use fixed seeds; results are synthetic software checks, not a scientific result.

## First run and corrections

All seven supplied tests errored on the first run, so no earlier statement about this code was a runtime result. Four corrections were needed:

1. `methods` is a reserved word; using it as an argument name in the method prototype stopped the class from loading. Renamed to `methodNames` in `NeuralEmbedding.m` and `validateEmbedding.m`.
2. `crossValidate` leaves an empty cell in `innerErrors` for candidates that fitted. The report builder converted it to a 0×0 string and failed. Empty cells now give an empty message.
3. A test compared a char model method with a string.
4. Code Analyzer reported nested functions in `summarizeEmbeddingValidation` assigning the enclosing loop indices `jj` and `kk`. They now use their own indices. Stale analyzer suppressions were removed.

The performance panel also gained the zero reference line required by the specification (drawn with `yline`, because gramm's `geom_hline` drew nothing on the categorical axis, and the axis is widened to include zero). Titles were shortened because they were clipped, and a single-level colour grouping is named in the title (gramm draws no legend for one level).

## Results

- **Focused tests:** `tests/testWorkflowIntegration.m`, 10 of 10 passed. Seven were supplied (attach parity and unchanged random-number state, transactional rejection of bad imports, factory and save/load, CV facade and report tables, invalidation after preprocessing, figure source tables, filtered event indices). Three were added: FA and GPFA attachment parity (both fits converged, so the parity branch ran, not the rejection branch), a report that keeps a failed inner candidate and a negative score, and refusal to export into a non-empty folder.
- **Complete suite:** `tests/run_all.m`, 129 tests (119 earlier plus these 10), 0 failed, 0 incomplete. The earlier suites cover `findEmbedding`, `metricInput`, persistence and the epoch pipeline, so the class changes did not alter them. The complete suite ran before the last edits to `plotEmbeddingValidation.m` (reference line, title); the focused tests, analyzer and example were rerun on the final files listed in the manifest.
- **Code Analyzer:** 12 patch files checked with `checkcode`. Two array-growth advisories remain in `summarizeEmbeddingValidation` (table rows accumulated in a loop); the rest report none. `NeuralEmbedding.m` still reports 18 advisories (property-name, array growth and unused-value notes) that were not reviewed.
- **Example:** `examples/validation_report_workflow.m` ran with gramm and wrote 31 files: six panels in PDF, PNG and SVG, six figure source CSVs, five report tables, `report.mat` and `metadata.json`, plus `manifest.json`. The manifest lists `Table unavailable: integrity` because the synthetic run has no integrity rows. The no-split-registry warning is raised as designed. The random counts give negative held-out R² (constant baseline about −0.23, event template about −0.08), which the report keeps.
- **Figures:** the performance, rank-coverage and fit-health PNGs were inspected. The PDFs are vector files with standard fonts. No physical-size or journal-format check was made.

## What was not checked

- No real R03 or other recorded data. Reports from real runs, and an audited split registry, remain outstanding.
- FA and GPFA attachment is checked on one small synthetic population only. GPFA parity on realistic data is untested.
- No fit-call counter around attach, load, report and render. The no-refit property is supported by tests of model identity, unchanged random-number state and unchanged fit timestamp, not by instrumentation.
- Legacy `peth` and `plotEventDensity` array behaviour, and the filtered-event `plot3` path beyond the tested index mapping, have no new tests.
- Cross-release `.mat` restore, other MATLAB or gramm versions, and an independent clean-environment rerun.
- Scientific construct validation: the synthetic fixtures of specification Section 7.2 (rate-only change, jitter, rotation, high-leverage unit, outcome-confounded folds) were not built.

A passing run shows the interfaces behave as documented on small synthetic inputs. It does not show that reported scores measure task-related dynamics.

## Source identities

[source_manifest.csv](source_manifest.csv) lists SHA-256 values of the MATLAB files after the corrections above.

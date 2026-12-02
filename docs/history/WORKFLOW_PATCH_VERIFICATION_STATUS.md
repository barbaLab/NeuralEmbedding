# Workflow patch verification record — 29 October 2026

This is the historical record for the earlier patch. The session-array API and
backend refactor have a separate [2026-11-05 verification gate](../validation/ne-pipeline-2026-11-05/README.md);
the earlier passing tests do not validate the new source revision.

## Scope

Implemented source code and new regression tests for spec `NE-SPEC-003`.
The source snapshot is the user-supplied `NeuralEmbedding.zip` (29 Oct 2026);
no claim is made about a separate live Git working tree.

**Status:** executed in MATLAB R2024b with gramm on the maintainer's machine.
The first run failed (class load error), four defects were corrected, and the
focused and complete suites then passed. The
[verification record](../validation/workflow-2026-10-29/README.md) holds the
results, corrections and source identities. This page keeps the remaining
release gates.

## Checks performed

- Compared replacement/new-file paths and SHA-256 values against the patch
  manifest; all 22 files matched before the corrections.
- Ran `tests/testWorkflowIntegration.m` (10 tests) and the complete
  `tests/run_all.m` suite (129 tests, 0 failed).
- Ran Code Analyzer on the changed MATLAB files; only two array-growth
  advisories remain in `summarizeEmbeddingValidation`.
- Ran `examples/validation_report_workflow.m` with gramm and checked the
  exported tables, PNG/SVG/PDF files and manifests.

## Checks not performed

No real R03 data, no fit-call counter, no cross-release `.mat` restore, no
other MATLAB or gramm versions, no GPFA parity on realistic data, no legacy
`peth`/`plotEventDensity` array tests and none of the scientific synthetic
fixtures in specification Section 7.2. An independent clean-environment rerun
has not been done.

## Re-running the checks

```matlab
root = 'C:\path\to\NeuralEmbedding';
addpath(root);
setupNeuralEmbedding;

r = runtests(fullfile(root, 'tests', 'testWorkflowIntegration.m'));
assert(~any([r.Failed]), 'Workflow integration tests failed.');

addpath(fullfile(root, 'tests'));
allResults = run_all(fullfile(tempdir, 'ne_workflow_patch_tests'));
```

Then run `examples/validation_report_workflow.m` and `checkcode` on the
changed files, and record the MATLAB and gramm versions.

## Release gate

This is a verified candidate for interactive and exploratory use, **not a
validated release**. Do not use attached states or new reports to update locked
R03 numerical results until a real session has been reported with an audited
split registry and source identity is checked. Scientific claims about
task-related cortical dynamics require independent measurement validation and
animal-level inference.

# Workflow patch verification record — 29 October 2026

## Scope

Implemented source code and new regression tests for spec `NE-SPEC-003`.
The source snapshot is the user-supplied `NeuralEmbedding.zip` (29 Oct 2026);
no claim is made about a separate live Git working tree.

## Checks performed here

- Compared replacement/new-file paths against the exact uploaded ZIP.
- Reviewed method/prototype correspondence and key attachment/reporting
  no-refit boundaries in the source.
- Checked that only the documented files are included in the patch.
- Produced SHA-256 file identities and a replacement-path manifest.

## Checks not performed here

**MATLAB is not installed or licensed in the execution environment.** No
MATLAB Code Analyzer, MATLAB unit-test suite, gramm plotting, MAT object
serialization, GPFA/FA numerical parity, synthetic scientific-validation
suite, or clean-environment MATLAB integration run was executed here.
The supplied MATLAB tests are designed for the maintainer to execute.

## Required next verification in MATLAB

```matlab
root = 'C:\path\to\NeuralEmbedding';
addpath(root);
setupNeuralEmbedding;

r = runtests(fullfile(root, 'tests', 'testWorkflowIntegration.m'));
disp(table(r));
assert(~any([r.Failed]), 'Workflow integration tests failed.');

% The complete historical suite can be run after the focused gate passes.
allResults = run_all(fullfile(tempdir, 'ne_workflow_patch_tests'));
```

Additionally run `examples/validation_report_workflow.m` with a compatible
`gramm` installation. Verify offscreen PDF/SVG/PNG creation and figure CSVs.
Run `checkcode`/`codeIssues` on changed MATLAB files on the supported release;
inspect the output, do not suppress warnings without review. Confirm the
MATLAB and gramm versions, toolboxes, seed settings and reference GPU/BLAS
where relevant; record differences between baseline and patch outputs.

## Release gate

This patch is a candidate implementation, **not a validated release**. Do
not use attached states or new reports to update locked R03 numerical results
until clean MATLAB verification and source-identity checks pass. Scientific
claims about task-related cortical dynamics require independent measurement
validation and animal-level inference.

# Session-array pipeline verification — 5 November 2026

Status: **implemented candidate, MATLAB execution pending**. The authoritative
starting snapshot is the supplied `NeuralEmbedding(1).zip`, uploaded 30 October
2026, which already includes the corrected earlier workflow patch. This is not
an inspection of a current live Git checkout or a new biological analysis.

The [earlier 29 October record](../workflow-2026-10-29/README.md) documents passing
MATLAB R2024b/gramm checks on that earlier source. Those results are preserved
as historical evidence and are not assigned to this change.

## Checks in this environment

The accompanying `static_checks.json` records package/function/file consistency,
new/changed documentation links, delimiter checks, whitespace/diff review and
byte preservation of the numerical fitting/CV files. These are source checks.
They do not execute MATLAB, prove numerical parity or verify graphics.

MATLAB and gramm are unavailable here. A MATLAB-aware external linter was also
unavailable; no Code Analyzer result is claimed. New tests and a MATLAB runner
are supplied for the actual execution gate.

## Required MATLAB run

```matlab
root = 'C:\MATLAB\NeuralEmbedding';
addpath(fullfile(root, 'docs', 'validation', 'ne-pipeline-2026-11-05'));
evidence = run_ne_checks(root, fullfile(tempdir, 'ne_array_checks_001'));
```

Use a new output directory. This runs the core suite, the R03 custom suite,
`checkcode` on changed MATLAB files and the synthetic array example. With gramm
available, the example exports the standard validation panels and source tables.
Inspect those graphics and the export warnings; the runner does not certify their
visual appearance. Record the gramm revision separately if not available from its
installation path. Existing optional-toolbox tests can be incomplete; review them.

For a focused first check:

```matlab
addpath(root);
setupNeuralEmbedding;
results = runtests(fullfile(root, 'tests', 'testNEPipeline.m'));
disp(table(results));
assert(~any([results.Failed]));
```

## New test scope

`testNEPipeline` covers raw extraction despite display selections, known-answer
binning, variable-length time grids, trailing samples, preserved IDs/provenance,
source-handle/RNG preservation, a callback with independent options, numerical
CV parity, scalar facade seed parity, explicit and idempotent validation
attachment, collection-wide preflight, source-count and subset rejection,
frozen-model reconstruction, object-array serialization, registry mapping and
strict gating, resume locks, and optional serial/process parity.

The synthetic extension callback is a software fixture, not an implemented new
projection technique. Existing workflow/scheduler/epoch tests provide regression
coverage when rerun. No new test result is reported before MATLAB execution.

## Open gates and consequences

- Complete MATLAB regression, Code Analyzer review and gramm visual/export checks.
- Real-session extraction/identity audit and PCA/FA/GPFA result comparison under
  the intended R03 configuration, including influential units/candidate failures.
- Process-worker environment/dependency qualification and any measured scaling.
- Scientific interpretation of metrics and downstream animal-level inference.
- Direct merge into the user's existing Obsidian vault: its files were not
  available. Linked import-ready notes accompany the deliverable instead.

No locked R03 outputs, models or manuscript numbers are replaced. Changing code
hashes requires a new run namespace. Passing these software checks will still
not establish the R03 dynamics hypothesis.

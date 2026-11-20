# Validate optional GPFA backends

The repository retains validation code and instructions. Generated numerical
records, fitted models, source snapshots and rendered summaries stay local and
are excluded from commits. Historical runs mentioned in the work log are local
evidence; they are not distributed as part of the source checkout.

## Final validation on MATLAB 2024--2026

The new [concurrent fitting implementation](../how-to/gpfa-concurrent-fitting.md)
has not been validated yet. On the workstation, add `Concurrency=true` to the
launcher to exercise its integration checks; add `RequireCUDA=true, SharedGPU=true`
to require demonstrated overlapping GPU fits. Default runs do not claim concurrent
fitting coverage. The standalone runner is `runGPFAConcurrencyValidation`.

The installed-environment launcher covers **R2024a, R2024b, R2025a, R2025b,
R2026a and R2026b**. It selects an existing Python environment only when both
MATLAB's compatibility rules and the pinned GPFA stack accept that interpreter.
R2024a needs Python 3.11; R2024b--R2025b also accept 3.12; R2026a/b additionally
accept 3.13. Unsupported future releases fail before validation starts.

```matlab
setupNeuralEmbedding;
addpath('tests/optional');
sourceFile = "path/to/NE_prepost_gpfa.mat"; % Existing source; never overwritten.
preflight = runInstalledGPFAValidation(sourceFile, Setup=true);
assert(preflight.ready);
result = runInstalledGPFAValidation(sourceFile, PreflightOnly=false);
```

`Setup=true` explicitly installs missing runtime/validation requirements,
including the pinned `pytest` package. Without it, preflight does not install
or load Python. A compatible installer-selected environment is reused. If no
compatible environment exists, setup creates one under
`.neuralembedding/validation/matlab-<release>` without replacing an incompatible
existing environment. Missing toolboxes/licenses remain explicit prerequisites.

The default permits CPU-only validation. Only the two named CUDA tests may be
skipped, and only for their expected hardware/runtime-unavailable reason.
Missing dependencies, failures and other skips fail validation. Reports show
actual pass/skip counts and mark CUDA as unvalidated when it was not exercised.
Use `RequireCUDA=true` for GPU coverage; `Environment=".../venv"` selects a
particular compatible environment. Loaded Python is never terminated.

To include GPU wheel installation in validation setup, start a fresh MATLAB
session and use `Setup=true, TorchBackend="cu124", RequireCUDA=true` on the
launcher. This replaces the separate manual Torch installation step; the
GPU and driver must be compatible with the selected build.

Each full run gets a new output directory. Python compatibility and validation
requirements are checked before the expensive core suite or source snapshot.
Errors propagate to MATLAB's batch exit status. Preflight checks and tests of
the release-selection rules do not stand in for a full validation on that release.

Launcher checks on 17 November 2026 passed on Windows R2024b and R2026b,
including the new CPU environment and the retained CUDA environment on R2026b.
The six-release selection rules and CPU/CUDA evidence accounting have automated
tests. Other MATLAB installations and a new full validation run were not
exercised by those launcher checks.

## MATLAB checks

Install the selected dependencies with `installNeuralEmbedding`, then run:

```matlab
setupNeuralEmbedding;
results = runtests({'tests/testGPFABackends.m', 'tests/testGPFAInference.m', ...
    'tests/testSourceProvenance.m'});
assert(all([results.Passed]));
```

These tests cover native adapters, trial/rank guards, frozen-model inference,
masked-observation leakage controls, scoring and source integrity. The regular
MATLAB suite does not require the optional Python GPFA packages.

## Optional integration and benchmarks

Configure a compatible Python environment using the
[installer](../../INSTALLATION.md), then run the synthetic integration runner
in a new output directory:

```matlab
addpath('tests/optional');
report = runGPFAIntegration(tempname);
```

The reusable runners under `tests/optional` retain configurations, source
manifests, checksums and numerical outputs. `benchmarks/run_gpfa_backends.m`
provides the matched synthetic workload. Python bridge tests are under
`python/tests`; the setup bootstrap tests use only Python's standard library.
Real-data smoke checks require explicitly supplied local study data.

The [record renderer](gpfa-backends/render_record.py) verifies recorded artifact
checksums before generating a summary. Its input run directory and generated
README are local artifacts, not committed source files.

Passing integration checks establishes the scope exercised by those checks,
not biological validity or optimizer convergence. Retain backend-specific
objective and convergence flags, compare scores only where their definitions
permit it, and do not reuse old validation records as evidence for changed code.
See the [method contracts](../methods/gpfa-backends.md) for those limits.

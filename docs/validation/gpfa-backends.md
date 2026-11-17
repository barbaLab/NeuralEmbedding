# Validate optional GPFA backends

The repository retains validation code and instructions. Generated numerical
records, fitted models, source snapshots and rendered summaries stay local and
are excluded from commits. Historical runs mentioned in the work log are local
evidence; they are not distributed as part of the source checkout.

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

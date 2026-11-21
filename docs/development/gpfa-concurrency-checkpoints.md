# Concurrent GPFA implementation checkpoints

Started: 2026-11-20. Baseline: `a91ab01` on `feature/gpfa-backends`.

## Resume here

Status: CP1--CP5 initial implementation drafted and source reviewed. **No validation is to run on
this computer.** The user reserved all validation for subsequent workstation runs.
Do not treat code review or newly authored checks as passing validation.

The working source is staged in the R03 project at
`outputs/gpfa-concurrency-20261120/source`; the target repository is
`C:/Users/fedba/Documents/MATLAB/NeuralEmbedding`. The staged baseline came from
`git archive a91ab01`; publish only the changed files, never replace the whole
repository or its user-owned custom scripts. No push is authorized.

## Scope and decisions

- Support `GPFA_BLOCKINV`, `GPFA_MGPLVM`, `GPFA_FREQUENCY` and classical `GPFA`
  in a common bounded process-worker task runner. Parallelize at one level:
  independent session/population fits OR candidate/fold evaluations.
- Reuse the existing execution option names for process concurrency. Explicitly
  configure the same supported Python executable on each process worker; reject
  thread pools and incompatible already-loaded worker interpreters. Never
  terminate a user's Python environment or install dependencies during fitting.
- GPU admission must be explicit: one fit per GPU by default, opt-in bounded
  sharing, explicit visible CUDA device IDs, deterministic assignment recorded
  separately from seeds. Scheduler admission applies to this runner; unrelated
  applications and independent MATLAB coordinators remain outside its control.
- Do not silently fall back to CPU after a CUDA error, retry OOM with a changed
  model, or change precision, iterations, seeds, trials or unit selection.
- Preserve the GPFA-family held-out contracts. Parallel folds retain the same
  partitions, seeds and result order as serial execution. Record failures and
  unassessed convergence honestly. Do not route Bayesian ELBOs into the legacy
  exact-likelihood/MSE report schema.
- Keep the legacy `execution.countModels` scientific contract unchanged. Add a
  GPFA-family batch entry point and parallelism to `crossValidateGPFA`; do not
  pretend the legacy `validateNE` engine accepts optional methods.
- Checkpoint each completed batch task atomically, verify input/source hashes
  on resume, and preserve failed tasks for explicit retry. A successful numerical
  operation does not imply model convergence or scientific acceptance.

## Logical steps

1. **CP1 — Process task foundation:** bounded task runner, option validation,
   worker Python configuration, CPU/GPU device assignment and failure records.
2. **CP2 — Public fitting and folds:** batch fit entry point; route independent
   folds through the same runner, preserving serial contracts and ordering.
3. **CP3 — Durable checkpoints:** per-task files, immutable source/input identity,
   resume completed tasks only after verification; record scheduling metadata.
4. **CP4 — Workstation validation source:** author deterministic CPU/process tests
   and optional GPU overlap/parity/failure-recovery runner; execute none locally.
5. **CP5 — Review and handoff:** document usage, limitations and exact pending
   workstation commands; publish source to the target branch, record file list.

## Workstation acceptance criteria (not executed)

- R2024b and R2026b initially; retain R2024a--R2026b compatible syntax and Python
  selection. Release-selection checks cover the six supported releases.
- Serial/process parity for each backend using identical data, seeds and budgets;
  compare appropriate numerical tolerances and latent subspaces, not signs alone.
- Demonstrate overlapping process tasks, bounded in-flight counts, distinct
  Python hosts and correct device assignment. One GPU/default: no overlapping
  admitted GPU tasks. Explicit sharing=2: two tasks overlap on the same GPU.
- Two GPUs: explicit device assignment and independent per-device caps.
- Checkpoint integrity, corrupt/missing output, failure, cancellation, resume,
  wrong/loaded Python, thread pools and missing GPU/dependencies.
- OOM must remain a visible failed task; other completed tasks must survive.
- Shared GPU tests may exhaust memory: choose a small fixture, then assess the
  intended workstation workload separately. Admission is not a VRAM guarantee.

## Evidence / changes

- No tests, MATLAB launches, Python probes, benchmarks or GPU operations executed
  for this implementation pass.
- CP1 drafted: `execution.gpfaOptions`, task resource resolution, explicit worker
  Python setup, bounded process scheduler and per-device admission planner.
- CP2 drafted: `embedding.fitGPFABatch`; `crossValidateGPFA` dispatches existing
  fold logic through the same scheduler. Classical `validateNE` remains unchanged.
- CP3 drafted: source/input/environment-bound plan, checksummed task artifacts,
  atomic coordinator manifest, explicit failed-task retry with old files retained.
- GPU admission is held for the complete fit+training-inference or fold operation.
  Idle PyTorch hosts may retain cached VRAM between tasks. No global VRAM guarantee.
- CP4 authored: `tests/testGPFAConcurrency.m` (pure planning/failure-identity
  checks) and `tests/optional/runGPFAConcurrencyValidation.m` (all-backend
  serial/process parity, actual backend overlap, independent Python hosts,
  resume/failure/retry, input identity, native held-out fold parity, explicit
  exclusive/shared/multiple GPU modes). Both are **unexecuted**.
- Full validation opt-in: `Concurrency=true`; GPU sharing additionally requires
  `RequireCUDA=true, SharedGPU=true`. The generated report distinguishes the
  modes actually exercised. No concurrency claim is made by default.
- Cancellation requests cancel only this runner's futures. Python cancellation
  can be delayed on older releases. Wait for work to stop or recreate the pool
  before resume; never launch a second coordinator into an occupied pool.
- Source review caught and corrected virtual-environment symlink selection,
  CPU-only serial dependency on PCT, and cleanup-failure propagation into CV.
- Remaining workstation work: execute the documented core and optional runs;
  fix failures before claiming support. Automated fold parity currently covers
  the native backend; additionally exercise Python-backend held-out folds on CPU
  and CUDA. Still add/run controlled corrupt-checkpoint, cancellation, wrong/loaded
  worker Python, thread-pool and OOM injections. Multi-GPU checks need that hardware.
- Optional follow-up after workstation acceptance: integrate these entry points
  into the user-owned R03 workflow. Its current classical scheduler and serial
  optional-backend loops were deliberately not edited in this source change.
- CP5: handoff usage is in `docs/how-to/gpfa-concurrent-fitting.md`; full validation
  opt-in is documented in `docs/validation/gpfa-backends.md`. The source change
  contains 21 files, listed below. No environment, custom adapter or generated
  validation artifact is part of this checkpoint.
- Resume next: run the workstation checks, inspect and fix failures, and record
  exact MATLAB/Python/GPU/driver versions and artifact paths here. This is an
  implementation checkpoint, not a validated release. Do not re-run validation
  on this computer without a new user instruction.

## Files in this checkpoint (relative to repository root)

Single-script handoff, 21 November 2026: `examples/run_workstation_gpfa_validation.m`
adds editable repo/data paths, dependency installation, initial checks, a fresh
two-process pool and the full validation with required shared-GPU coverage.
Per-stage state, setup/preflight/test results and failure logs are retained.
The script is authored only: no installation or validation was executed locally.

Workstation handoff correction, 21 November 2026: source inspection identified
that the optional concurrency runner applied a nondefault mGPLVM-only inference
setting to every backend. The runner now resets backend options between methods
and applies `inferMaxSteps` only to mGPLVM jobs, including CUDA jobs. No validation
was executed for this correction. Transfer the updated concurrency packet rather
than the original `447620b` ZIP before starting workstation validation.

```
+embedding/crossValidateGPFA.m
+embedding/fitGPFABatch.m
+embedding/+internal/runGPFACVTask.m
+execution/gpfaOptions.m
+execution/runGPFATasks.m
+execution/+internal/configureGPFAWorker.m
+execution/+internal/gpfaAdmission.m
+execution/+internal/gpfaResources.m
+execution/+internal/gpfaTask.m
docs/development/gpfa-concurrency-checkpoints.md
docs/how-to/gpfa-backends.md
docs/how-to/gpfa-concurrent-fitting.md
docs/validation/gpfa-backends.md
docs/validation/gpfa-backends/render_record.py
python/ne_gpfa_bridge/__init__.py
python/ne_gpfa_bridge/common.py
python/ne_gpfa_bridge/mgplvm_backend.py
tests/testGPFAConcurrency.m
tests/optional/runGPFAConcurrencyValidation.m
tests/optional/runGPFACorrectiveValidation.m
tests/optional/runInstalledGPFAValidation.m
```

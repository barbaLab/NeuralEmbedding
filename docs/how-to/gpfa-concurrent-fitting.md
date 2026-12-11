# Concurrent GPFA fitting (implementation awaiting workstation validation)

Status on 20 November 2026: source drafted; **no validation executed for this
change**. Do not use the implementation as validated scientific production code.
The development checkpoint record is `docs/development/gpfa-concurrency-checkpoints.md`.

## What runs in parallel

`execution.fitGPFABatch` dispatches independent session/population fits to process
workers. `embedding.crossValidate` dispatches candidate/fold evaluations of every
method to the same task runner. Both support GPFA, GPFA_BLOCKINV, GPFA_MGPLVM and
GPFA_FREQUENCY; `crossValidate` also PCA and FA. Only GPFA_MGPLVM uses CUDA. The existing `validateNE` /
`execution.countModels` path still supports classical PCA/FA/GPFA and retains its
existing report contract. The new batch output is not that legacy report schema.

Use one scheduling level: parallelize sessions OR folds. A process worker can
run serial work, but cannot create another parallel scheduling layer. Thread
pools are unsupported. Python is configured explicitly on each worker; the
coordinator's loaded Python host is not shared between workers. Dependencies
must already be installed. No fitting call installs packages or terminates Python.

## Independent session/population fits

Start a fresh MATLAB session after updating source. Each job describes a single
population with the same trial/unit identity conventions as `embedding.fit`:

```matlab
setupNeuralEmbedding;
jobs(1) = struct('id', "animal-a/session-1/M1", ...
    'counts', {session1Counts}, 'method', "GPFA_MGPLVM", ...
    'fitOptions', embedding.options(struct('dimension', 3, 'seed', 17)), ...
    'metadata', struct('animal', "animal-a", 'session', "session-1", 'area', "M1"));
jobs(2) = jobs(1);
jobs(2).id = "animal-b/session-1/M1";
jobs(2).counts = session2Counts;
jobs(2).metadata.animal = "animal-b";
jobs(2).fitOptions.seed = 18;

opts = struct('ExecutionMode', 'cohort', 'MaxWorkers', 2, 'MaxInFlight', 2, ...
    'PythonExecutable', "C:/path/to/NE-environment/Scripts/python.exe", ...
    'GPUDevices', 0, 'MaxFitsPerGPU', 1, ...
    'CheckpointDirectory', "C:/new-output/concurrent-gpfa");
run = execution.fitGPFABatch(jobs, opts);
disp(run.summary);
model1 = run.records{1}.value.model;
inferred1 = run.records{1}.value.inferred;
```

Supply actual data and the Python executable from installer/preflight output;
the paths/data above are placeholders. Job metadata must contain plain values.
On Linux/macOS the environment executable is usually `bin/python`.

`GPUDevices` uses zero-based PyTorch-visible CUDA ordinals. With `device='auto'`,
GPU tasks are assigned round-robin across that list when CUDA is available;
without CUDA they use CPU. Explicit `device='cuda:N'` requires that device and
never falls back to CPU. CPU-only backends reject explicit CUDA requests.
Assignment is independent of completion order; seeds are never assigned by worker.

## GPU sharing and limits

The default `MaxFitsPerGPU=1` admits at most one complete GPU task at a time on
each device. A task includes fitting and training inference, or the complete
held-out fold evaluation. CPU tasks and tasks on other GPUs may run alongside it.
For two tasks deliberately sharing one GPU, set `MaxFitsPerGPU=2` together with
`MaxWorkers>=2` and `MaxInFlight>=2`. For two GPUs use `GPUDevices=[0 1]` and
retain `MaxFitsPerGPU=1` to admit one task on each GPU.

These limits cover **one coordinator only**. They do not reserve a GPU against
another MATLAB session, another scheduler/coordinator or external programs.
Do not launch two coordinators on the same pool or checkpoint directory.
Host RAM estimates bound admission conservatively; they do not estimate or
reserve GPU memory. CUDA contexts can retain memory even while a worker is idle.
Unused PyTorch allocator caches are released after each GPU task; this does not
release active tensors or destroy the CUDA context. OOM and cleanup failures
remain visible failed tasks; no automatic CPU fallback, reduced precision or
changed optimization budget is used.

## Parallel held-out folds

```matlab
cvOptions = struct('design', "flat", 'folds', 3, 'seed', 17, 'score', "prediction", ...
    'targets', .2, 'fitOptions', embedding.options(struct('dimension', 3)));
cvOptions.execution = opts;
cvOptions.execution.CheckpointDirectory = "C:/new-output/gpfa-folds";
cv = embedding.crossValidate(counts, 'GPFA_MGPLVM', [2 3], cvOptions);
```

The training/test partitions, training-only preprocessing, target selection and
per-fold seeds retain their original definitions. Completion order does not
change the output order. A nested design runs two waves (inner selection, then
outer refits), each checkpointed in its own subfolder. Scores remain comparable
within a backend only.
Completion alone does not assert convergence. Corrected bGPFA fits now report
full-weight ELBO and parameter stability after finite warm-up. All CV fits must
pass `embedding.fitAcceptance` before scoring; selection requires accepted fits
and finite scores in every fold. Failed fits, inference and cleanup stay visible.
See [training acceptance](gpfa-backends.md) for criteria and old-model migration.

## Resume and failure handling

Set `Resume=true` with identical inputs, source, runtime environment and execution
settings to reuse checkpoint records. `RetryFailed=true` additionally retries
failed tasks; completed tasks are not rerun. Previous failed-attempt files are
preserved. Corrupt/missing records cause an integrity error: preserve the directory
for diagnosis and choose a new output directory. Do not remove files to make a
damaged checkpoint appear complete. A changed input, source, MATLAB release,
Python environment or execution policy requires a new checkpoint directory.

Only the coordinator writes the manifest. Successfully collected task results
are published atomically with checksums. A crash before manifest publication may
leave an orphan artifact, which is retained but not trusted/reused automatically.
`OnError='record'` lets other tasks complete; `'stop'` cancels outstanding futures
and raises an error after preserving collected results. On interruption, especially
on older MATLAB releases where Python cancellation may be delayed, wait for all
workers to stop or recreate the pool before resuming. No automatic interpreter
termination is attempted. Do not resume while previous GPU work is still running.

## Workstation validation (not yet run)

For a single-script install and full validation, edit `repoRoot` and `dataFile`
at the top of `qualification/run_workstation_gpfa_validation.m`, then run the whole
script in a fresh MATLAB session with no existing worker pool. It installs the
CUDA Torch/validation requirements in a release-specific environment, records
setup/preflight/initial checks, starts two process workers and requires the full
suite plus exclusive/shared-GPU checks to pass. Its logs and progress/failure
records go into a unique directory under `test-results`. No checks in that
script have been run locally. GPU 0 is the default; edit `gpuIndex` if needed.

First run the core tests and inspect failures before an integration run. The
optional runner needs a fresh compatible Python environment and a two-worker
process pool (an existing larger/thread pool is rejected):

```matlab
setupNeuralEmbedding;
addpath('qualification');
results = runtests({'tests/testGPFAConcurrency.m', 'tests/testGPFAInference.m', ...
    'tests/testJobScheduler.m', 'tests/testInstallation.m', 'tests/testValidationSetup.m'});
assert(all([results.Passed]));

report = runGPFAConcurrencyValidation("C:/new-output/concurrency-cpu", pythonExe);
% Explicitly exercise shared-GPU fits, using a NEW output directory:
gpuReport = runGPFAConcurrencyValidation("C:/new-output/concurrency-gpu", pythonExe, ...
    RequireCUDA=true, SharedGPU=true);
% For a machine with two GPUs, additionally specify GPUDevices=[0 1].
```

The runner checks serial/process latent agreement, backend-operation overlap,
separate Python hosts, checkpoint reuse, visible numerical failure and explicit
retry, input-identity rejection, fold seeds/partitions/scores, per-GPU admission
and optional sharing/multi-device assignment. Overlapping backend fit intervals
establish concurrent fits, not simultaneous CUDA kernels or a speedup. Insufficient
overlap fails explicitly; inspect timings and choose an explicit larger iteration
budget rather than weakening the check. Completion does not establish convergence.
The full corrective launcher now passes `RequireAccepted=true` and the largest
explicit qualification budget to this runner, additionally requiring accepted
serial/shared-GPU fits and all finite, accepted CV folds. Standalone default
100-step checks remain process diagnostics only.

The full installed validation can opt into this runner with
`Concurrency=true, RequireCUDA=true, SharedGPU=true`. Default validation does not
claim concurrency coverage. CPU-only runs never establish GPU sharing support.
OOM, forced cancellation, corrupt-checkpoint injection, loaded/wrong worker
Python and multi-GPU hardware still require the additional acceptance checks
listed in the development record. Nothing in this document records passing runs.

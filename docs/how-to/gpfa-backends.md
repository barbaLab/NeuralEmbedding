# Fit optional GPFA backends

For the new bounded process-worker implementation, see
[concurrent GPFA fitting](gpfa-concurrent-fitting.md). That implementation is
awaiting workstation validation; it does not extend the legacy `validateNE`
reporting engine to optional GPFA methods.

Use `installNeuralEmbedding` to install the Python stack and configure MATLAB;
see [installation and release compatibility](../../INSTALLATION.md).
R2024a uses Python 3.11; R2024b–R2025b accepts 3.11/3.12; R2026a/b also
accepts 3.13. Python 3.13 is outside MathWorks' supported R2024b interface,
even though earlier engineering checks used that combination.
Python is optional for the library and native frequency method. Install it
only for BlockInverseGPFA or bGPFA. No environment is committed to Git.

For manual setup, create an environment using an officially compatible CPython
executable from the release table above:

```powershell
python -m venv .gpfa-dev/venv
.gpfa-dev/venv/Scripts/python -m pip install -r python/requirements-gpfa.txt
```

For CUDA setup, select the build during installation in a fresh MATLAB session:

```matlab
installReport = installNeuralEmbedding(TorchBackend="cu124");
assert(installReport.ready);
```

This installs the CUDA 12.4 build of the pinned PyTorch 2.6.0 before MATLAB loads
Python, then verifies a GPU operation. The GPU and NVIDIA driver must support
that build. The prior Windows reference used driver 592.82. A GPU is optional;
`TorchBackend="default"` preserves a compatible installed build, while `"cpu"`
explicitly selects a CPU build. The installer already configures its environment.

For the manual environment above, configure MATLAB before Python is loaded:

```matlab
setupNeuralEmbedding;
pythonExe = fullfile(pwd, '.gpfa-dev', 'venv', 'Scripts', 'python.exe');
pyenv('Version', pythonExe, 'ExecutionMode', 'OutOfProcess');
info = embedding.checkGPFAEnvironment(pythonExe);
disp(info);
```

The helper verifies the expected interpreter if supplied and reports installed
packages, pinned source fingerprints and CUDA. Fitting fails for missing or
modified upstream sources. Restart or explicitly reconfigure Python yourself
if it is already loaded incorrectly; projection calls never replace or
terminate an interpreter. The loaded NE bridge must belong to this checkout.

## Ordinary projection calls

```matlab
% counts: cells of units x time raw integer counts, equal lengths here.
p = embedding.options(struct('dimension', 3, 'binWidthMs', 20, ...
    'transform', 'sqrt', 'seed', 17, 'maxIterations', 500));

[blockModel, blockResult] = embedding.fit(counts, 'GPFA_BLOCKINV', p);
p.gpfaBackend.device = 'cpu';
[bayesModel, bayesResult] = embedding.fit(counts, 'GPFA_MGPLVM', p);
[freqModel, freqResult] = embedding.fit(counts, 'GPFA_FREQUENCY', p);

% The existing object workflow uses the same method names.
NE = NeuralEmbedding(counts, fs=50, fitOptions=p);
NE.findEmbedding('GPFA_FREQUENCY');
NE.plot3;
save('frequency-fit.mat', 'freqModel');
% embedding.infer(freqModel, newCounts) uses frozen fitted parameters.
```

Thin wrappers `embedding.GPFA_BLOCKINV`, `GPFA_MGPLVM` and `GPFA_FREQUENCY`
also follow the existing `[E,model,result]` convention.
See `examples/gpfa_backends.m` for a runnable synthetic example.

Explicit CUDA:

```matlab
info = embedding.checkGPFAEnvironment();
assert(info.cudaAvailable, 'Install a CUDA PyTorch wheel or use cpu.');
p.gpfaBackend.device = 'cuda:0';
p.gpfaBackend.precision = 'float64'; % float32 is an explicit alternative
[model, result] = embedding.fit(counts, 'GPFA_MGPLVM', p);
disp(model.backendInfo);
```

Inspect status and warnings before interpreting any trajectories.
bGPFA reports fixed-budget completion, not verified convergence. Existing
`attachModel` retains its strict convergence requirement.

## Held-out inference, scores, prediction and CV

A fitted model is reusable on unseen trials without refitting. Every operation
below keeps the fitted population model frozen.

```matlab
model = embedding.fit(counts(1:6), 'GPFA_FREQUENCY', p);   % training trials only
test = counts(7:8);

latent = embedding.infer(model, test);                     % posterior from all test units
score = embedding.scoreTrials(model, test);                % held-out trial score
disp([score.name, " exact=" + score.isExactLikelihood, " bound=" + score.isVariationalBound]);

% Leave-unit-out: infer from the other units, then predict units 3, 8 and 12.
pred = embedding.predictUnits(model, test, [3 8 12]);
fprintf('R2 vs training mean: %.3f\n', pred.score.r2Constant);
```

`GPFA_BLOCKINV` and `GPFA_FREQUENCY` work as above; `GPFA_MGPLVM` additionally
optimizes only the test latent posterior and can override its test-time budget
per call, without altering the fitted model:

```matlab
inferred = embedding.infer(bayesModel, test, [], [], ...
    struct('Inference', struct('inferMaxSteps', 800, 'inferLearningRate', .03)));
```

Select a latent dimension within one backend using the CV driver. Modes are
`trialScore` (default, held-out trial score), `leaveUnitOut` (predictive R2) and
`latentInference` (held-out trajectories for downstream analyses, unscored):

```matlab
cv = embedding.crossValidateGPFA(counts, 'GPFA_FREQUENCY', 1:5, ...
    struct('folds', 4, 'seed', 3, 'mode', 'trialScore', 'foldMode', 'random'));
disp(cv.byDimension);          % failures stay visible; failed dimensions are never selected
fprintf('Selected %d: %s\n', cv.selectedDimension, cv.selectionRule);
```

Scores are not comparable across backends, and inferring latents from every
test unit is not a predictive validation. `examples/gpfa_inference_cv.m` runs
this workflow end to end on synthetic counts. Trial-level CV is distinct from
across-animal prediction, which must hold out complete animals.

## Native frequency dependency and optional MEX

The pinned source subset ships under `external/fast-mdlag`; no download or
Python configuration is needed. NE adds only necessary directories temporarily
and restores the path on success/failure. Do not run upstream startup or
recursively add the dependency tree to the global MATLAB path.

```matlab
embedding.setupFrequencyGPFA();     % verifies pinned sources; no compiler needed
embedding.setupFrequencyGPFA(true); % compiles separate upstream time-domain helper
```

The pinned frequency fitting/inference path does not call `invChol_mex`.
Its `mexUsed` is always false, including when a binary is present. The optional
compiler helper is retained for the separate upstream time-domain algorithm;
it provides no acceleration to NE's frequency path. Binaries remain local/ignored.
`mexBinaryPresent` (and its compatibility alias `mexAvailable`) report file
presence only; no binary is loaded or claimed callable by ordinary frequency fits.

## Reproduce checks

```matlab
r = runtests({'tests/testGPFABackends.m', 'tests/testGPFAInference.m'}); % no Python dependency
assert(~any([r.Failed]));
addpath('tests/optional');
report = runGPFAIntegration(tempname); % always use a new output directory
```

The optional runner requires the configured Python dependencies and runs CUDA
only when available. It saves numerical source results, objective flags,
cross-backend alignment, trial/saved-state checks, held-out inference, score,
leave-unit-out leakage and frozen-model checks, and separate fit, inference,
score and prediction timings. The regular core test discovery does not invoke
this optional runner.

```powershell
.gpfa-dev/venv/Scripts/python -m pip install pytest==8.3.5
.gpfa-dev/venv/Scripts/python -m pytest python/tests -q
```

Python tests explicitly skip absent optional packages/CUDA. Run the optional
suite with dependencies installed before claiming backend validation.

For a complete corrective validation, from the repository root:

```matlab
addpath('tests/optional');
runGPFACorrectiveValidation(tempname, pythonExe, realSourceFile);
```

This runs the core suite, Code Analyzer, the benchmark and a small read-only
real-data smoke test. It retains code/configuration snapshots, checksums and
numerical results. Private real-data objects/plots stay in `.gpfa-dev`; the
portable evidence contains only source hashes, subset description and status.
Changes to source identity invalidate older resume records; start a new run.


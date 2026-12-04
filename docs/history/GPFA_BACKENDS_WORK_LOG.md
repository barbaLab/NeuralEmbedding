# GPFA alternative backends: plan and resume log

Current checkpoint, 24 November 2026: corrected optional-backend convergence
drivers and shared fit acceptance supersede the historical status below. The
private R03 workflow now uses the policy before metrics and retains rejection
audits. See [the convergence investigation](../development/gpfa-convergence-investigation.md)
and [current R03 entry points](../how-to/r03-workstation.md). The old private
validation/R03 wrappers listed there were archived outside the checkout. All new
execution validation is reserved for the workstation; earlier results do not
validate these source changes.

## Inference and cross-validation increment — 2026-11-13 to 2026-11-16 (in progress)

Authority: owner request plus `NE_GPFA_BACKENDS_INFERENCE_CV_INCREMENTAL_SPEC.md`.
Scope: make all three backends reusable after fitting (frozen `infer`, `score`,
leave-unit-out `predict`) and add leakage-safe trial-level CV. No new scientific
endpoint; classical nested CV and `attachModel` gates are unchanged.

Implemented and verified (evidence in `.gpfa-dev`, final record pending):
- `embedding.infer` (options `ForceInference`, `Inference`), `embedding.scoreTrials`,
  `embedding.predictUnits`, `embedding.crossValidateGPFA` (modes `trialScore`,
  `leaveUnitOut`, `latentInference`; failed candidates visible and never selected).
- BlockInverse: existing upstream `predict`/`score` via the facade, observed-row
  masking; exact marginal log likelihood and exact predictive log density.
- bGPFA: numeric generative state persisted in the model; Python `infer` rebuilds the
  upstream model from it, optimizes only the test latent variational parameters with
  upstream `neuron_idxs` for observed units, digest-checks that no generative tensor
  changed, and scores by Monte-Carlo ELBO (loading-posterior KL excluded).
- Frequency: observed-unit subsetting of the fitted posterior state in the fitted
  coordinates; no fitting routine re-entered (profiler test); plug-in exact
  classical-GPFA score at posterior-mean parameters, labelled as such.
- Tests: `tests/testGPFAInference.m` (7), `testGPFABackends` (updated, 7), pytest 13/13
  (mgplvm freeze, corruption detection, leakage, positive control, MAT boundary, CUDA),
  optional integration with held-out checks on CPU and CUDA for all four methods:
  target-leakage difference 0, observed-unit control nonzero, models unchanged,
  held-out similarity to truth >= .997, predictive R2 .98-.99, CUDA/CPU held-out
  latent similarity .995. Separate fit/infer/score/predict timings are recorded.
- `custom/run_R03_NE_workflow_latest.m`: compatible with the latest API (unchanged
  `metrics.fromEmbedding`, `fromSessionFit`, `attachModel`); gained a fit-only geometry
  path for `GPFA_BLOCKINV`/`GPFA_FREQUENCY` and optional section 3B running
  `embedding.crossValidateGPFA` on the audited registry folds. Section 3B was checked
  on a synthetic session in all three modes. The full script was not run on real data.
- Docs: method contract, how-to, ADR-0005 amendment, `examples/gpfa_inference_cv.m`.

Remaining: Code Analyzer review of new files, fresh source-bound validation run into a
new folder (`runs/<date>-inference`), render the README (`render_record.py` now adds the
held-out table), Obsidian note, final report. Resume by running
`tests/optional/runGPFACorrectiveValidation.m` from the repository root in a new output
folder and never editing sources while it runs. No commit/push/merge performed.

Earlier sections below are history.

## Corrective review — 2026-11-13 (complete)

Authorized by the owner after the independent review. Preserve the existing
uncommitted implementation and branch. Plan: (1) share an explicit runtime/source
inventory across run manifests and metric revisions, cover Python/native sources
and locks, exclude development checkouts; (2) verify the native snapshot and record
MEX usage accurately (the pinned frequency call graph does not call invChol_mex);
(3) retain fresh source-bound test/benchmark evidence and generate the reported
counts/timings from it; (4) run mutation, path, numerical and regression checks,
review Code Analyzer, update repository docs and the existing vault note.
No new scientific model, endpoint or optimization criterion is introduced.

## Corrective review result

- **F1 source identity.** `performance.internal.sourceFiles` is the single
  inventory behind `embedding.sourceManifest` and `metrics.sourceRevision`. It
  covers the MATLAB packages, `python/ne_gpfa_bridge`, the vendored
  `external/fast-mdlag` snapshot and the lock files, and excludes `.gpfa-dev`,
  deprecated code and `__pycache__`. The native snapshot is checked against
  `NE_SOURCE_LOCK.json` before use. Python fits record the wrapper digest
  (`bridge_identity`) in their diagnostics. `tests/testSourceProvenance.m`
  mutates Python, native and lock files and confirms each changes the revision.
- **F3 MEX provenance.** `invChol_mex` is called only by the upstream
  time-domain `inferX`, which the frequency adapter never reaches, so
  `mexUsed=false` is definitive. `testFrequencyNeverCallsInvCholMex` places a
  throwing spy on the path and fails if a frequency fit reaches it. Compiling the
  optional helper remains untested.
- **F2 evidence.** Run `runs/20261113-final` is bound to source revision
  `eaa274cb00b699adcaa5dec95b82d3379469596717172e837a36395433a09c9d` with a
  manifest, a source archive and artifact checksums. Core suite 150/150, Python
  bridge 8/8, real-data smoke and the matched benchmark passed. The validation
  README is generated from that record by `render_record.py`, which verifies
  every checksum first. `runs/20261113-corrections` is kept as an earlier attempt.
- **Code Analyzer.** New code is clean except two advisories kept on purpose:
  `ISCL` on `numel(state.yDims)==1` (`yDims` is a per-group array) and
  `SPRINTFN` on the CRLF literal in `frequencyDependency`. Fixing the latter
  needs a fresh evidence run; it is cosmetic.
- No optimization criterion, convergence rule or scientific endpoint changed.
  Convergence limits are as before: BlockInverse exhausted 500 iterations,
  the frequency fit reports upstream flags, bGPFA convergence is unassessed.
- Operational notes: a terminal that launches `matlab -batch` owns the process,
  so killing it aborts the run. Use a detached window and wait on the process.
- No commit, push or merge performed; the owner commits at the end of this run.
Status of the three review findings (details under "Corrective review result"):
code corrections (F1 source identity, F3 MEX provenance) are implemented and
tested; F2 evidence is regenerated from the final source by
`tests/optional/runGPFACorrectiveValidation.m` and rendered by
`docs/validation/gpfa-backends/render_record.py`.
Resume here: if `runs/20261113-final/run-record.json` is absent, rerun that
runner from the repository root in a fresh output folder; never edit sources
while it runs (it aborts if the source revision changes).

Date: 2026-11-12. Original status: complete (superseded by the corrective review above;
its test counts and timings below are historical and not linked to a source snapshot).
Branch: `feature/gpfa-backends`.
Base: `2e65b93687adaf120adfd1e6c07857d629c84ee1` (`feature/ne-perf-baseline`).
The initial working tree was clean. `origin/main` is the default branch but
predates the current count-model API; retain the current development base.
No push, merge or changes to R03 analysis outputs are part of this feature.

## API reconnaissance (implementation gate)

| Contract | Current implementation |
|---|---|
| Selection | Method strings in `embedding.fit` and `NE.findEmbedding`; no registry |
| Entry points | `[model,result] = embedding.fit(D,method,p)`; `embedding.infer(model,D)`; thin `embedding.GPFA/PCA/FA` wrappers |
| Input | Raw integer count trials, cells of units x bins; numeric 2D/3D converted by `datareader.trials` |
| Trial boundaries | Cell order; object carries TrialIds/UnitIds and physical time; model can carry trainingTrialIDs |
| Output | `result.latent`, `nativeLatent`, `prediction`, `posteriorCovariance`: column cells; dimensions x bins |
| Fitted state | Value-only schema-2 model struct, stored in object Models_; MATLAB save/load |
| Options | Strict scalar struct via `embedding.options`; object FitOptions for solver settings |
| Preprocessing | `prepareFold` learns training-only mask/mean/scale, sqrt default, no smoothing for FA/GPFA; `transform` reuses them |
| Seed | `seed`, `nStarts`; restore MATLAB RNG; record restart diagnostics |
| External dependencies | No installer; package-qualified bundled GPFA; optional external plotting dependency |
| Consumers | `findEmbedding` expects orthLoadings, cumulativeVariance and infer; metrics consume latent cells; attachModel requires convergence |
| Tests | MATLAB functiontests in tests/, benchmark functions in benchmarks/; MATLAB R2024b installed |
| CV boundary | Existing CV is specifically PCA/FA/classical GPFA with held-out neuron likelihood; do not silently apply it to variational fit-only models |

## Plan (before implementation)

1. Pin and inspect upstream implementations; record licenses and supported Python.
2. Add ordinary method strings `GPFA_BLOCKINV`, `GPFA_MGPLVM`, `GPFA_FREQUENCY`,
   sharing existing preparation and schema. Add a nested strict `gpfaBackend`
   option struct rather than object properties. Preserve historical defaults.
3. Isolate Python behind `python/ne_gpfa_bridge`; use bulk numeric transfer and
   plain results. Add explicit environment check, never reset pyenv automatically.
4. Implement BlockInverse fit and valid saved-state inference; variable lengths.
5. Implement Euclidean Gaussian bGPFA on CPU/CUDA, fixed output dimension and
   ARD metadata. Reuse training trajectories only for identical input; reject
   unseen inference unless a supported upstream path is validated.
6. Vendor a pinned minimal intact fast-mDLAG subtree with attribution. Add only
   required paths temporarily. Fit single group, zero delays, upstream tapering
   and time-domain posterior, optional MEX.
7. Test boundary errors, identity/order, finite shapes, save/load, seed stability,
   known-latent recovery, classical comparison, CPU/CUDA, object plots/metrics,
   real fixture if available, and matched small runtime workloads.
8. Update method/how-to/ADR/notices/README, run MATLAB regression tests and Code
   Analyzer, inspect diff, record limitations and a reviewable PR summary.

## Operations and evidence

- Read attached specification (reference only), R03 charter, repository style,
  documentation ownership decisions, fit/infer/options/prepareFold/fitPrepared,
  class findEmbedding/attachModel, trial reader, test and benchmark conventions.
- Located existing Obsidian project at
  `C:/Users/fedba/Documents/obsidian/Science/NeuralEmbedding`.
- Created dedicated branch; no original changes were present or discarded.
- MATLAB R2024b available. NVIDIA RTX 4070 Laptop GPU / driver 592.82 detected.
  Python command currently points to a nonfunctional Windows Store alias.
- Network reads require an explicit tool escalation in this environment.

## Resume checkpoint

Implemented: ordinary method dispatch, nested options, shared trial/result
adapters, coarse MAT-file Python facade, BlockInverse fit/frozen inference,
mgplvm fit/training replay, native frequency fit/frozen inference, environment
checks and optional MEX helper. Upstream source and licenses are pinned.

Pins: BlockInverse b2609df108e4a5bb2ba339ac13082813d38bc66a;
mgplvm 497eac61b39bbb8726b61633f6d0019fb7d21a28;
fast-mDLAG 50ca037309fbf04dc8b5cd04f95bf5c82a0ba92a.

Isolated environment: `.gpfa-dev/venv/Scripts/python.exe` (CPython 3.12.14
or 3.13.14; both supported). NumPy 2.2.1, SciPy 1.15.0, sklearn 1.6.0,
PyTorch 2.6.0+cu124 installed.
Inspection checkouts and environment are ignored; no upstream binary vendored.

Interruption: automatic approval review could not run at the credit ceiling;
the first frequency smoke test was not executed. User explicitly resumed work.
Installation completed during the interruption and was inspected on resume.

Completed since first resume:
- All three small MATLAB fits passed. Six native/core tests passed.
- Six Python tests passed, including CPU/CUDA known-latent recovery, float32,
  repeatability, variable-length BlockInverse and numeric saved-state replay.
- MATLAB cross-backend integration passed with 18 units, 5 trials, 100 bins,
  dimension 3 and a maximum 500 iterations. Minimum canonical correlations
  to known latents: classical .99942, BlockInverse .99945, bGPFA .99832,
  frequency .99758. CPU/CUDA comparison passed. Raw records in
  `.gpfa-dev/integration/`; final portable evidence pending.
- Failures corrected: invalid MATLAB Python attribute syntax; 60-step bGPFA
  budget inadequate (500-step test retained the same .8 recovery criterion);
  test temporary-directory permission; memory-layout-dependent BlockInverse
  optimizer differences below 1e-7 (normalized C-contiguous boundary layout).
- Retained scientific cautions: BlockInverse exhausted the integration budget;
  frequency lower bound decreased; bGPFA convergence is unassessed. No fit is
  declared valid for biological inference from these integration checks.
- Added method/how-to/ADR/notices, example and optional validation/benchmark
  runners. Source fingerprints match the exact upstream Python commits.
- Located real source `C:/Users/fedba/Documents/MATLAB/NE_prepost_gpfa.mat`:
  first object A16/preLesion1, 137 units, 120 trials, 4000 raw 1-ms bins.
  Read-only smoke selects first six trials, first 18 nonconstant units and
  first 50 bins after explicit 20-ms binning; no biological endpoint analysis.
- Second credit ceiling blocked real-data/regression launches before execution.
  User resumed again; launches now started. No repeated installation needed.

Next: inspect `.gpfa-dev/real-smoke.log` and `.gpfa-dev/regression.log`, finish
Code Analyzer review, rerun relevant checks after final guards, run the benchmark
wrapper, freeze evidence/source hashes, finalize docs and Obsidian note.
All checkpoints are local; no commit/push/merge has been performed.
Always inspect `git status` first on resume.
Do not treat future unchecked tasks or a completed optimizer as validated science.

## Completion (2026-11-12, final resume; historical, superseded 2026-11-13)

- Core NE suite: 129 tests pass, including `testGPFABackends` (6/6). Python
  bridge: 7 tests pass, including CPU/CUDA and float32 recovery. Real-data smoke
  passes for all three methods (fit, save/load replay, trajectory metric, plot).
- Benchmark completed with an explicit `pyenv` to the isolated venv. The earlier
  "mgplvm source differs from the tested commit" failure was a launch without an
  explicit interpreter; both source fingerprints match the pinned commits in the
  venv, and the benchmark now passes. Wall/alignment figures are recorded in the
  [validation workflow](../validation/gpfa-backends.md).
- Code Analyzer: removed dead `#%ok<NASGU>` suppressions that checkcode no longer
  needs in the new files (`fitAlternativeGPFA`, `gpfaPython`, the benchmark and
  optional runners, `testGPFABackends`). Retained `numel(state.yDims)==1` in
  `frequencyGPFA` as a deliberate exception: `yDims` is mDLAG's `(1 x numGroups)`
  array, so `isscalar` would be the wrong idiom; the `ISCL` note is a
  performance micro-suggestion, not a correctness issue. Findings in
  `fitPrepared.m` are in pre-existing code untouched by this feature and are left
  intact per the style specification.
- Documentation finalized: method contract, how-to, ADR-0005, third-party
  notices, README, and the validation record all reflect the completed state and
  the retained scientific limitations.
- All checkpoints are local; no commit, push or merge has been performed. A PR
  summary is ready to be drafted on request.

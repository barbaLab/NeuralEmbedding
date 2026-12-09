# NeuralEmbedding clean-up and consolidation plan (2026-12-02, rev. 2)

Status: **approved for execution** by the maintainer on 2026-12-02. Decisions A1–A6 are resolved (section 3).

- **Part A** (clean-up) runs on `chore/rationalize-structure`, created from `feature/gpfa-backends` at `47ef48c`.
- **Part B** (consolidation) runs afterwards, on one branch per item.
- **Inputs:** the MATLAB Dependency Analyzer report and graph (2026-12-02, run on `Z:\R03\Results\NeuralEmbedding`; 599 file nodes, 2644 edges), `git grep` checks on this branch, and the 2026-12-01 audit (claude.ai project doc `NE_rationalization_plan_20261201.md`). This plan supersedes that audit for phases P0b–P3.

## 1. Policy

**Development policy.** The repository is public but pre-release, so removals and renames are made directly: no forwarding stubs, no `NeuralEmbedding:Deprecated` warnings and no root pointer files. The maintainer will publish the pre-clean-up state as a legacy release next to the new one. Until then:
- every removal and rename is recorded in `CHANGELOG.md` under `Unreleased`, so the release notes can be written from it;
- moved code kept for reference goes to `deprecated/`, and its row in `deprecated/README.md` names the replacement.

**Readability without loss of quality.** The aim is fewer files and fewer branches in the code a reader must follow.
1. **One public function per concept.** Remove aliases and wrappers whose only job is to rename or reorder outputs.
2. **A file must earn its existence.** It is public API, a substantial engine, or a helper shared by two or more callers. A single-caller helper becomes a local function in that caller.
3. **One options builder per package.** Each concern gets its own sub-structure (for example `opts.cv`, `opts.gpfaBackend`), not a scatter of `*Options.m` files.
4. **No flag arguments that switch unrelated behaviour.** Where one function serves several methods, it dispatches through one table or one `switch` in one place, not repeated `if method == ...` blocks.
5. **Leave hot paths alone.** Do not inline or merge code where that would cost speed or memory, change the numerical order of operations without evidence, or break MEX or vendored paths. `external/fast-mdlag` and the live part of `+embedding/+GPFA` are not edited.
6. **Every refactor proves it changed nothing numerically.** Part B starts with a regression baseline (R0), and a pure refactor must reproduce it bit for bit. Where floating-point reordering is unavoidable, the commit message gives the tolerance (at most 1e-12 relative) and the reason. Any intended numerical change is a separate commit with its own justification.
7. **Track the counts.** Each Part B branch reports file counts per package before and after, and the change in the public function list.

**Gates.**
- After every commit, `tests/run_all.m` passes on the workstation.
- From step S6 on, the documentation link check passes.
- In Part B, the regression suite from R0 passes.
- Nothing is pushed or tagged without the maintainer's approval.

## 2. How far the dependency map can be trusted

The analyzer ran on the Z: copy with the session path, so many of its findings are artefacts.

| Report signal | Count | Verdict |
|---|---|---|
| Missing fast-mDLAG functions (called from `external/`, `frequencyEM`, `frequencyGPFA`) | 35 | False: `embedding.internal.frequencyPath` adds them at run time |
| Missing, called from `custom/`, `test-results/`, `docs/validation/*/runs` | 13 | Out of scope: untracked and ignored |
| Missing test helpers (`gpfaBackendFixture`, `runGPFA*`, `finalizeGPFAEvidence`) | 9 | False: the runners put them on the path |
| Missing `fetchNext`, `fetchOutputs` | 2 | False: `parallel.Future` methods |
| Missing unqualified calls inside `+embedding/+GPFA` (`em`, `fastfa`, `smoother`, `princomp`, ...) | 21 | Real but dormant: called only by dead upstream entry points (D2) |
| Missing `metrics.compute.arclength` (`@NeuralEmbedding/NeuralEmbedding.m:868`) | 1 | Real bug (D1) |
| Core files with no static caller | 51 | Mostly false: see below |

Four kinds of call are invisible to the analyzer and keep most of the 51 "orphans" alive:
- `metrics.compute.(name)` in `metrics.evaluate` (the 12 compute files and their `+internal` helpers);
- `feval(engine)` in `execution.analyzeSessionArea` (`countModels`);
- the function-name string passed to `minimize` (`grad_betgam`);
- `validatestring(..., embedding.methods())`.

The analyzer does not cover Python, R or Markdown links.

## 3. Findings and decisions

**D1. Broken method (bug).** `computeEventDensity` calls `metrics.compute.arclength`, which now exists only in `deprecated/`. The method errors when called, and no test covers it.
- **A1: restore.**

**D2. Dead upstream GPFA entry points.**
- Live code uses only these package-qualified pieces: `core_gpfa.em`, `exactInferenceWithLL`, `make_K_big`, `learnGPparams`, `grad_betgam`, `core_twostage.fastfa`, `util.orthogonalize`, `invPerSymm`, `fillPerSymm`, `assignopts`, `minimize`, and `invToeplitz` and precomp with their MEX.
- Unreferenced and unusable, because their unqualified calls cannot resolve inside a package and they use `princomp`, which MATLAB has removed:
  - in `core_gpfa`: `gpfaEngine`, `cosmoother_gpfa_viaOrth`, `cosmoother_gpfa_viaOrth_fast`, `causalInference`, `causalInferencePrecomp`;
  - in `core_twostage`: `twoStageEngine`, `cosmoother_fa`, `cosmoother_pca`, `fastfa_estep`;
  - in `util`: `getTrajNewTrials`, `postprocess`, `cutTrials`, `getSeq`, `segmentByTrial`, `smoother`, `parseFilename`.
- `invToeplitzFast.m` and the `*.c` MEX sources stay: `performance.environment` probes the wrapper, and the sources are needed to rebuild the MEX.
- **A2 (b): move the dead files to `deprecated/gpfa-upstream/`,** keeping their relative layout.

**D3. Undeclared optional product.** The Signal Processing Toolbox is used in two places:
- `levinson`, in the MATLAB fallback of `invToeplitz`, which runs only when the MEX fails to load;
- `hamming`, for the guarded, non-default taper in `frequencyGPFA`.

It is not installed on the analysis machine and not declared. Declare it as optional.

**D4. Tracked binary.** `deprecated/+embedding/+UMAP/umapAndEpp.zip` (12.9 MB) is tracked; `.git` is 195 MB.
- **A3: untrack it.** History is not rewritten.

**D5. Qualification runners mixed into tests and examples** (`tests/optional/`, `examples/`).
- **A4: move them to `qualification/`.** `benchmarks/run_gpfa_backends.m` stays in `benchmarks/` and calls into `qualification/`.

**D6. Six convenience wrappers with no callers:** `embedding.PCA`, `FA`, `GPFA`, `GPFA_BLOCKINV`, `GPFA_FREQUENCY`, `GPFA_MGPLVM`.
- **A6: remove them now.** `embedding.fit` becomes the single entry point.

**D7. Documentation sprawl.** There are seven root Markdown files, `docs/project/` mixes specs and logs, and two historical files sit at the `docs/` root.
- **A5: approved as proposed.**

**D8. Overlapping APIs, all still live.** Each is handled in Part B:
- `predictHeldout` / `predictionScore`, called by `crossValidate`;
- `planJobs` / `runJobs`, called by `validateNE`, an example, a benchmark and a test;
- `runEpochs`, called by a test only;
- `runTaskStructure`, called by an example and a test.

**D9. File proliferation on this branch.** Counts are tracked `.m` files, excluding `deprecated/`, `external/`, tests, examples, docs and the vendored GPFA.

| Package | Top-level | `+internal` | Notes |
|---|---|---|---|
| `+embedding` | 42 | 24 | 6 wrappers; 5 option/setup files (`options`, `cvOptions`, `gpfaBackendOptions`, `setupFrequencyGPFA`, `checkGPFAEnvironment`); several helpers of 5–30 lines |
| `+execution` | 20 | 8 | 3 option files (`options`, `epochOptions`, `gpfaOptions`); 5 run paths |
| `+metrics` | 17 | 26 (+12 compute) | `hash` and `sourceRevision` duplicate `+performance`; internals of 4–11 lines |
| `+performance` | 12 | 4 | `hash`, `fileHash`, `sourceManifest`, `sourceRevision` overlap `+metrics`/`+embedding`; separate `options` and `predictionOptions` |
| `+reporting` | 10 | 0 | `export`, `plot`, `summarize` are one-line aliases of the `*EmbeddingValidation` functions |
| `@NeuralEmbedding` | 12 | | class file is 1752 lines |

**D10. Disk-only debris on Z:.** Run artefacts, a Python virtual environment, caches, `custom/` and sibling folders, all ignored by git. Handled in Part C.

## 4. Part A: clean-up on `chore/rationalize-structure` (steps S0–S9; one commit each)

| # | Commit message | Content |
|---|---|---|
| S0 | `docs: plan revision 2` | Done: this revision replaces the one committed in `e755a29`, and `CHANGELOG.md` is created with an `Unreleased` section. |
| S1 | `fix(object): restore computeEventDensity` | Port the cumulative-arclength computation that the method uses from `deprecated/+metrics/+compute/arclength.m`, unchanged, as a local function in `@NeuralEmbedding/NeuralEmbedding.m`. It has one caller, so no new file. Add a test that (a) compares the local function with the deprecated original on a fixture, adding `deprecated/` to the path temporarily, and (b) runs `computeEventDensity` end to end. |
| S2 | `chore(gpfa): move dead upstream entry points to deprecated/gpfa-upstream` | `git mv` the D2 files, keeping relative paths. Add `deprecated/gpfa-upstream/README.md` stating their origin, why they were unusable, and that the live engine is `embedding.internal.fitPrepared`. Add a row to `deprecated/README.md`. Confirm nothing names a moved file, including `performance.internal.sourceFiles` and the tests. |
| S3 | `chore: stop tracking umapAndEpp.zip` | `git rm --cached` the file, record its SHA-256 in `deprecated/README.md`, and add it to `.gitignore`. The file stays on disk for Part C. |
| S4 | `refactor: move qualification runners to qualification/` | `git mv` the 8 files in `tests/optional/` and `examples/run_workstation_gpfa_validation.m`. Update path setup in the runners and in `benchmarks/run_gpfa_backends.m`, plus `.github/workflows/matlab-tests.yml`, the exclusions in `tests/run_all.m`, `performance.internal.sourceFiles` and doc links. Take `char(settings.repoRoot)` from the Z: copy, but not its machine-specific paths. `tests/fixtures` stays. |
| S5 | `refactor(api): remove convenience wrappers` | Delete the six D6 wrappers. Docs that mention them now use `embedding.fit`. Add a CHANGELOG entry. |
| S6 | `test: Markdown link check` | Add `tests/testDocumentationLinks.m`, which resolves relative links and anchors in tracked `.md` files. Fix the currently broken links in the same commit. |
| S7 | `docs: specs and history out of docs/project` | `git mv`, verbatim. To `docs/specs/`: `MATLAB_STYLE_SPEC.md`, `SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md`, `NEURAL_EMBEDDING_WORKFLOW_INTEGRATION.md` → `NE-SPEC-003.md`, `NE_PIPELINE.md` → `NE-SPEC-004.md`. To `docs/history/`: `GPFA_BACKENDS_WORK_LOG.md`, `WORKFLOW_PATCH_VERIFICATION_STATUS.md`, `documentation-status.md`, `docs/neuraldynamics_implementation_map.md`. `roadmap.md` and `documentation-maintenance.md` stay where they are. |
| S8 | `docs: consolidate root files` | The root keeps only `README.md`, `INSTALLATION.md`, `CHANGELOG.md` and `THIRD_PARTY_NOTICES.md`. `ARCHITECTURE.md` is merged into `docs/architecture/overview.md`. `CUSTOMIZATION.md` moves to `docs/how-to/customization.md` and `MULTISET_STATUS.md` to `docs/methods/multiset-status.md`. `VALIDATION.md` is split: setup into `INSTALLATION.md`, the count-model contract into `docs/methods/count-models.md`, and the dated status entries verbatim into `docs/validation/status-history.md`; the R03-specific entry point is dropped. |
| S9 | `docs: entry-point index, README, optional products` | Rewrite `docs/index.md` to lead with the entry points, then link the audits. Fix the README sentence on nested CV. Declare the Signal Processing Toolbox as optional in `INSTALLATION.md` (D3). |

Stop after S9 for maintainer review and merge into `feature/gpfa-backends`.

## 5. Part B: consolidation, after Part A is merged

Each item gets its own branch from the updated `feature/gpfa-backends` and is merged before the next starts. R0 comes first; the order of R1–R5 minimises conflicts.

### R0 `test/regression-baseline` (prerequisite)

Generate golden outputs of the current behaviour on fixed-seed synthetic fixtures (`benchmarks/syntheticFixture.m`, `tests/fixtures`). Coverage:
- `embedding.fit` for PCA, FA, GPFA and GPFA_FREQUENCY. Python backends are optional and environment-gated, as in the existing tests.
- `infer`, `inferCausal`, `predictUnits`, `scoreTrials`, and `predictHeldout` with `predictionScore`.
- `crossValidate` for PCA/FA/GPFA; `crossValidateGPFA` for GPFA_FREQUENCY with both trialScore and leaveUnitOut.
- `fitQuality`, and `metrics.evaluate` over all registry entries.
- `validateNE` on a two-session synthetic run.

Storage and comparison:
- Compact `.mat` files under `tests/regression/baseline/`, under 2 MB in total.
- `tests/regression/MANIFEST.json` records the generating commit, MATLAB version and seeds.
- `tests/testRegression.m` compares outputs, bit-identical by default. Timing fields, timestamps and environment records are excluded through one documented list.

### R1 `refactor/cv-single-entry`

- `embedding.crossValidate(counts, method, dims, opts)` becomes the only CV function. GPFA-family methods go to the existing GPFA engine, which moves into `+internal`; PCA/FA keep their engine.
- One result schema: `summary`, `byDimension`, `folds`, `quality`, `selectedDimension`, `selectionRule`, `score`.
- The classical-GPFA scoring choice becomes explicit: `opts.cv.score` is `'mse'` or `'trialScore'`, defaulting to whichever reproduces the current `crossValidate` behaviour.
- `selectDimension` and `selectGPFADimension` merge into one selection function with an explicit rule.
- `countModels` is wired to fit quality through the same path. The quality verdict is recorded; exclusion is decided by `cvGate`, as for GPFA.
- `crossValidateGPFA` is removed, and `cvOptions` is folded into `embedding.options`.
- **Regression:** identical results through both former routes.

### R2 `refactor/prediction-routes`

- `predictUnits` becomes the single masked-prediction path. Leave-one-neuron prediction is re-expressed as a mask configuration, and the scoring now in `predictionScore` is routed through it.
- `crossValidate` and `metrics.compute.cvPrediction` call this single path.
- `predictHeldout` and `predictionScore` are removed. `predictHeldoutGPFA` and `scoreHeldoutFA` fold into the backend dispatch, as local functions or one internal file.
- `scoreTrials` stays, because held-out likelihood is a separate estimand.
- **Regression:** predictions identical, with a justified tolerance of at most 1e-12 if the solve path changes.

### R1 + R2 amendment (maintainer decision, 2026-12-04)

- **Order.** R1 and R2 are done together on `refactor/cv-single-entry`, R2's single prediction path first.
- **Policy 6 waived for R1 and R2.** Bit parity with the R0 baseline is not required: the whole pipeline will be validated again. The R0 baseline is regenerated after R1+R2 in its own commit; R3–R5 keep bit parity against the new baseline. The "Regression" bullets of R1 and R2 above are replaced by the property tests below.
- **One shared engine, not two routed ones.** `embedding.crossValidate` has no method-specific code. The flat grid (dimensions × folds) is the core; nested CV runs the core in each outer training set, then refits and scores the outer held-out trials (two waves, one task runner, no nested pools); selection on all trials is the core alone. One fold task (fit → fitAcceptance → fitQuality → optional quality-gated refit → score) returns one record schema for every method. One score table (masked prediction, trialScore; direction and requirements per row); latent inference is an evaluation mode. One selection function (best mean among dimensions with every fold accepted, scored and, when gated, quality-eligible; ties to the smaller dimension). One seed schedule for every method.
- **Options.** `embedding.options(p, "cv")` is a section of the same builder with its own validator; `cvOptions` is removed in R1 (R4 item 3 no longer applies to it). `performance.predictionOptions` is removed in R2 (R4 item 3 no longer applies to it).
- **PCA.** Probabilistic PCA (Tipping & Bishop 1999) gives PCA a noise model: σ² = mean discarded eigenvalue with a recorded floor; PCA and FA share one static Gaussian path. The trial score is reported as "PPCA likelihood of the PCA subspace" and requires `smoothWidthMs = 0`.
- **Capabilities, not method names.** Cross-method comparability is decided from score metadata, only with `compareAcrossMethods = true`. Method names appear only in fit, fitQuality and backend code.
- **Property tests.** Test trials never reach fitting or preprocessing; inner folds stay inside the outer training set; groups never cross folds; same seed, same result; the selection rule handles failures, quality gating and direction; PPCA σ² and likelihood match a direct Gaussian computation; a planted-rank dataset recovers its rank.

### R3 `refactor/timescales`

- One internal function extracts GP timescales for every backend. `fitQuality` and `epochDiagnostics` both call it, and the duplicated logic is deleted.
- If `epochDiagnostics` reduces to a thin call, it is folded into its caller or into the `fitQuality` report.

### R4 `refactor/package-surface`

Mostly file reduction, with no logic change.

1. **Reporting.** `summarizeEmbeddingValidation`, `plotEmbeddingValidation` and `exportEmbeddingValidation` are renamed to `reporting.summarize`, `plot` and `export`, replacing the one-line aliases. This removes 3 files.
2. **Provenance in one place.** `+performance` owns `hash`, `fileHash`, `sourceManifest` and `sourceRevision`. `metrics.hash`, `metrics.sourceRevision` and `embedding.sourceManifest` are removed and their callers updated.
   - Hash values must not change. `metrics.hash` and `performance.hash` currently canonicalise differently, so where both are used for stored records, both behaviours are kept under explicit names.
   - Check against the stored hashes in `docs/validation`.
3. **Options.** `embedding.options` absorbs `gpfaBackendOptions` (as `opts.gpfaBackend`) and `cvOptions` (if R1 left it). `execution.options` absorbs `epochOptions` and `gpfaOptions`. `performance.options` absorbs `predictionOptions`. Each builder keeps one validator.
4. **Public surface of `+embedding`.**
   - Kept public: `fit`, `infer`, `inferCausal`, `crossValidate`, `predictUnits`, `scoreTrials`, `predictiveLogDensity`, `fitQuality`, `fitQualityPolicy`, `fitWithQuality`, `cvGate`, `qualityGate`, `folds`, `splitRegistry`, `methods`, `options`, `transform`, `fitAcceptance`, `loadingAgreement`.
   - Moved to `+internal` or folded into callers: `sequence`, `outcomeAudit`, `outcomeFolds`, `registryFolds`, `conditionalCompositeDensity`, `checkGPFAEnvironment`.
   - Moved to other packages: `setupFrequencyGPFA` to `+installation`; `binSpikes` to `+datareader` if that is its consumer; `fitGPFABatch` to `+execution`, next to `runGPFATasks`.
   - Every caller is checked first. Calls in `custom/` and the examples are updated.
5. **Micro-files with one caller become local functions.** Each candidate must be confirmed as single-caller first:
   - `embedding.internal`: `frequencyNoiseTerm`, `frequencyObservedState`, `gpfaTrialContract`, `preparationParameters`, `logLikelihood`, `foldPreparations`, `withInferenceOptions`;
   - `metrics.internal`: `ridgePredict`, `idTable`, `grid`, `subset`, `fail`;
   - `execution.internal`: `startPool`, `areaSession`, `FutureGuard`;
   - `installation`: `toolboxStatus`, `compatiblePython`, `localPaths`.
6. **Targets.** About 22 top-level files in `+embedding` (42 before S5) and about 14 in `+embedding/+internal` (from 24). Report the actual counts.

### R5 `refactor/orchestration`

- `validateNE` with `execution.config` becomes the single coordinator. `planJobs` / `runJobs` / `verifyRun` / `assembleRun` are its scheduler.
- `runEpochs` and `runTaskStructure` become engines selected through `cfg.engine`, like `countModels`. They then share planning, checkpointing, atomic writes and verification, while each engine's own work stays in one file.
- `runGPFATasks` stays as the process-level scheduler beneath engines that fit GPFA in parallel.
- New runs use a single checkpoint format. Old run folders are read by the legacy release, not by compatibility code in the new one.
- **Regression:** the `validateNE` synthetic run is identical, and the epoch and task-structure tests pass.

### Not planned

- Splitting the 1752-line class file into many method files, which would multiply files.
- Rewriting vendored code.

After R5, re-run the Dependency Analyzer on a clean clone and refresh the D9 table. That result decides whether the class needs targeted cuts, such as removing dead methods.

## 6. Part C: Z: and releases, after Part B

| Step | Action |
|---|---|
| C1 | Clone to `Z:\R03\Results\NeuralEmbedding-git`, verify it against the merged head, then swap folder names. From then on the workstation pulls. |
| C2 | Move, do not delete, `test-results/`, `.gpfa-dev/`, `docs/validation/gpfa-backends/runs/` and `umapAndEpp.zip` to `Z:\R03\Results\NE-evidence\`, with a SHA-256 manifest. |
| C3 | Recreate `.neuralembedding/venv` on local disk. Delete the caches, the `*.asv` files and the empty `+CCA/+mcca`. |
| C4 | Move `custom/` to a private `R03-analysis` repository. First resolve its missing functions (`r03Config`, `r03DynamicsConfig`, `r03FromNE`, `r03PythonExecutable`, `run_ne_checks`), then port its calls to the Part B API. |
| C5 | Archive `NeuralEmbedding scripts/`. Delete the empty `NeuralEmbedding-workstation-update-cda86c9`. Delete `NeuralEmbedding-backup-20261124` only after C1 is verified. |
| C6 | The maintainer publishes the legacy release from `47ef48c` and the new release from the merged head, with notes from `CHANGELOG.md`. |

## 7. R03 outputs

- The frozen R03 outputs (the submission freeze and `NeuralDynRes`) are outside the toolbox and are not touched.
- The R03 quality refit and the fit-quality calibration run on the new API after R1, and record the commit hash they used.

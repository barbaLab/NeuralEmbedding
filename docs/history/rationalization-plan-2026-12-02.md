# NeuralEmbedding clean-up and rationalization plan (2026-12-02)

Status: **proposed, awaiting maintainer confirmation.** Nothing in this plan has been executed except creating the branch and committing this file.

- Branch: `chore/rationalize-structure`, created from `feature/gpfa-backends` at `47ef48c`.
- Supersedes phase P0b and refines P1–P2 of the 2026-12-01 audit (claude.ai project doc `NE_rationalization_plan_20261201.md`).
- Inputs:
  - MATLAB Dependency Analyzer report and graph, generated 2026-12-02 11:14–12:17 on `Z:\R03\Results\NeuralEmbedding`: 599 file nodes, 2644 edges.
  - `git grep` checks on this branch.

## 1. How far the dependency map can be trusted

The analyzer ran on the Z: copy rather than the git tree, using the session's MATLAB path. Most of its "problems" come from how it was run.

| Report signal | Count | Verdict |
|---|---|---|
| Missing files called from `external/` or from `frequencyEM`/`frequencyGPFA` (fast-mDLAG functions) | 35 | **False.** `embedding.internal.frequencyPath` adds `external/fast-mdlag` at run time. |
| Missing files called from `custom/`, `test-results/`, `docs/validation/*/runs` | 13 | Out of scope. These folders are untracked and git-ignored. |
| Missing test helpers (`gpfaBackendFixture`, `runGPFA*`, `finalizeGPFAEvidence`) | 9 | **False.** `tests/fixtures` and `tests/optional` are put on the path by the runners. |
| Missing `fetchNext`, `fetchOutputs` | 2 | **False.** These are methods of `parallel.Future`. |
| Missing unqualified calls inside `+embedding/+GPFA` (`em`, `fastfa`, `smoother`, `princomp`, ...) | 21 | **Real but dormant.** These calls come only from upstream entry points that nothing calls (D2). |
| Missing `metrics.compute.arclength` from `@NeuralEmbedding/NeuralEmbedding.m:868` | 1 | **Real bug** (D1). |
| Core files with no static caller | 51 | Mostly false. See below. |

Why most of the 51 orphans are false: four dispatch routes are invisible to static analysis.

1. `metrics.compute.(name)` in `metrics.evaluate` is a computed call. It makes all 12 `+metrics/+compute` files live, along with the `+metrics/+internal` helpers they call.
2. `feval(engine)` in `execution.analyzeSessionArea` keeps `execution.countModels` live.
3. The string `'embedding.GPFA.core_gpfa.grad_betgam'` is passed to `minimize`, which keeps `grad_betgam` live.
4. Method names are checked with `validatestring(method, embedding.methods())`.

After allowing for these, the genuinely unreferenced code is limited to the items in D2 and D6. The three new reporting functions (`fitQualityTable`, `plotCVQuality`, `plotQualityCohort`) also have no callers yet.

The analyzer does not cover the 18 Python files, R code or Markdown links.

## 2. Findings

**D1. Broken call in the class (bug, independent of the clean-up).**
- `computeEventDensity` (`@NeuralEmbedding/NeuralEmbedding.m:868`) calls `metrics.compute.arclength`. That function now exists only in `deprecated/+metrics/+compute/arclength.m`.
- The method errors whenever it is called. No test covers it.

**D2. Dead upstream entry points in the vendored GPFA core.**
- Live code uses only the package-qualified pieces of `+embedding/+GPFA`: `core_gpfa.em`, `exactInferenceWithLL`, `make_K_big`, `learnGPparams`, `grad_betgam`, `core_twostage.fastfa`, `util.orthogonalize`, `invPerSymm`, `fillPerSymm`, `assignopts`, `minimize` and `invToeplitz` with its MEX.
- The original Yu et al. pipeline files are unreferenced: `gpfaEngine`, `twoStageEngine`, `cosmoother_fa`, `cosmoother_pca`, `cosmoother_gpfa_viaOrth`, `cosmoother_gpfa_viaOrth_fast`, `causalInference`, `causalInferencePrecomp`, `util/getTrajNewTrials`, `postprocess`, `cutTrials`, `getSeq`, `segmentByTrial`, `smoother`, `parseFilename`, and `core_twostage/fastfa_estep`.
- They are also unusable as written. They make unqualified calls that cannot resolve inside a package, and `twoStageEngine` calls `princomp`, which MATLAB has removed.
- The MEX sources (`*.c`) and `invToeplitzFast.m` are not dead: `performance.environment` probes the wrapper.

**D3. Undeclared optional product.**
- Signal Processing Toolbox is not installed on the analysis machine. Two places use it:
  - `invToeplitz` calls `levinson` in its MATLAB fallback, which runs only when the Toeplitz MEX does not load.
  - `frequencyGPFA` calls `hamming`, already guarded by an assert, for the non-default taper.
- `INSTALLATION.md` does not mention it.
- Statistics (`ksdensity`, `normpdf` in the class), Parallel Computing, DataHash and gramm are already declared.
- Curve Fitting (`interparc`) is used only in `deprecated/`.
- The Coder / Computer Vision / HDL "shared functionality" hit on `configurePython` is a name collision.

**D4. Large binary tracked in git.**
- `deprecated/+embedding/+UMAP/umapAndEpp.zip` (12.9 MB) is tracked. `.git` is 195 MB.
- Removing the file from the index stops further growth. Shrinking history would need a history rewrite, which this plan does not propose.

**D5. Qualification runners mixed with tests and examples.**
- `tests/optional/` holds eight workstation qualification runners and evidence helpers.
- `examples/run_workstation_gpfa_validation.m` is a runner, not an example.
- `benchmarks/run_gpfa_backends.m` calls `runGPFAIntegration` and `finalizeGPFAEvidence`.

**D6. Legacy convenience wrappers without callers.**
- `embedding.PCA`, `FA`, `GPFA`, `GPFA_BLOCKINV`, `GPFA_FREQUENCY` and `GPFA_MGPLVM` forward to `embedding.fit` but return `[E, model, result]`.
- Nothing in code, tests or examples calls them. Only the docs mention them.

**D7. Documentation sprawl** (unchanged from audit F6).
- There are seven root Markdown files: README, ARCHITECTURE, CUSTOMIZATION, INSTALLATION, MULTISET_STATUS, THIRD_PARTY_NOTICES and VALIDATION.
- `docs/project/` mixes governing specs, historical specs and work logs.
- Two historical files sit at the `docs/` root.

**D8. Overlapping APIs confirmed** (audit F4). The orchestrators are not dead; each has callers:
- `planJobs`/`runJobs`: `validateNE`, an example, a benchmark and a test.
- `runEpochs`: only `testEpochPipeline`.
- `runTaskStructure`: an example and a test.
- `predictHeldout`/`predictionScore`: `crossValidate`.

Consolidating these is real API work with parity tests. **It belongs on separate branches, not in this clean-up** (section 5).

**D9. Disk-only debris on Z: that git never sees.**
- Run and machine state: `test-results/` (17 launches), `.gpfa-dev/`, `docs/validation/gpfa-backends/runs/`, `.neuralembedding/venv`, `__pycache__`, `.pytest_cache`.
- Editor leftovers: `@NeuralEmbedding/crossValDecode.asv` and the empty `+embedding/+CCA/+mcca/`.
- Private code: `custom/`.
- Sibling folders: `NeuralEmbedding scripts/`, `NeuralEmbedding-workstation-update-cda86c9` (empty) and `NeuralEmbedding-backup-20261124`.
- These are already ignored in git. The issue is that Z: is a copy, not a clone.

## 3. Rules for this branch

- No change to numerical behaviour. D1 is the only behavioural change, gets its own commit and needs your separate approval.
- Every rename or move uses `git mv`. Any public name that moves gets a forwarding stub with `warning('NeuralEmbedding:Deprecated', ...)`, a row in `deprecated/README.md`, and a test that the old call still works.
- ADR, spec and validation-record content is moved verbatim, never rewritten. Existing hashes are not edited.
- The vendored GPFA core and `external/fast-mdlag` are not edited, except as decided under A2.
- Gate after each commit: `tests/run_all.m` passes on the workstation. After the doc commits, the new link check passes.

## 4. Proposed commits on `chore/rationalize-structure`

| # | Commit | Content | Risk | Needs decision |
|---|---|---|---|---|
| 1 | `docs: rationalization plan and dependency audit` | This file | none | done |
| 2 | `fix(object): computeEventDensity no longer calls a removed metric` | Port `deprecated/+metrics/+compute/arclength.m` to `metrics.internal.arclength` unchanged. Repoint line 868. Add a test asserting identical output to the deprecated function on a fixture and covering `computeEventDensity`. | behavioural (restores a broken method) | **A1** |
| 3 | `chore(gpfa): document unreferenced upstream entry points` | See A2 for the two options | none / low | **A2** |
| 4 | `chore: stop tracking umapAndEpp.zip` | `git rm --cached`. The file stays on disk and goes to the evidence store. Note it in `deprecated/README.md` with its SHA-256. | none | **A3** |
| 5 | `refactor: move workstation qualification runners to qualification/` | Move `tests/optional/*` (8 files) and `examples/run_workstation_gpfa_validation.m` with `git mv`. Update:<br>- path setup inside the runners and `benchmarks/run_gpfa_backends.m`;<br>- `.github/workflows/matlab-tests.yml`;<br>- `performance.internal.sourceFiles`;<br>- doc links.<br>`tests/fixtures` stays. The local Z:-path edits in the workstation script stay out of git; the `char(settings.repoRoot)` fix goes in. | low (paths only) | **A4** |
| 6 | `test: Markdown link check` | `tests/testDocumentationLinks.m` resolves relative links in all tracked `.md` files. It runs before and after the doc moves. | none | |
| 7 | `docs: move specs and history out of docs/project` | Move with `git mv`, content verbatim:<br>- `docs/specs/`: `MATLAB_STYLE_SPEC`, `SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC`, `NE-SPEC-003` (= `NEURAL_EMBEDDING_WORKFLOW_INTEGRATION`), `NE-SPEC-004` (= `NE_PIPELINE`);<br>- `docs/history/`: `GPFA_BACKENDS_WORK_LOG`, `WORKFLOW_PATCH_VERIFICATION_STATUS`, `documentation-status`, `neuraldynamics_implementation_map`.<br>`roadmap.md` and `documentation-maintenance.md` stay in `docs/project/`. | none | **A5** |
| 8 | `docs: consolidate root files` | - Merge `ARCHITECTURE.md` into `docs/architecture/overview.md`.<br>- Move `CUSTOMIZATION.md` to `docs/how-to/customization.md` and `MULTISET_STATUS.md` to `docs/methods/multiset-status.md`; one-line pointer stubs stay at the root for one release.<br>- Split `VALIDATION.md`: setup to `INSTALLATION.md`; count-model contract to `docs/methods/count-models.md`; dated status to `docs/validation/`; the R03 entry point is removed and replaced by a link to the private study repo once it exists. | low (text moves) | **A5** |
| 9 | `docs: index leads with entry points; README CV sentence; optional Signal Processing Toolbox` | Rewrite `docs/index.md` to lead with entry points. Fix the stale README sentence on nested CV (it predates `crossValidateGPFA`). Declare D3 in `INSTALLATION.md`. | none | |
| 10 | `docs(api): mark convenience wrappers as legacy` | Help text of the six wrappers points to `embedding.fit`. No code change and no warning yet. | none | **A6** |

Commits 2–10 are independent except that 6 precedes 7–9. You can confirm a subset.

## 5. Out of scope here (separate branches, each with parity tests)

1. Single CV entry point (`embedding.crossValidate` dispatching to the GPFA engine) and wiring `countModels` to fit quality.
2. `predictHeldout`/`predictionScore` re-implemented on `predictUnits`, then deprecated.
3. Shared timescale adapter used by `fitQuality` and `epochDiagnostics`.
4. `+embedding` helpers to `+embedding/+internal` behind forwards.
5. A decision on orchestrators (`runEpochs`, `runTaskStructure`, `planJobs`/`runJobs`) versus `validateNE`.

These can change results or public behaviour, so each needs its own decision record and regression evidence. Fit-quality calibration and the R03 quality refit come before item 1.

## 6. Disk-side clean-up on Z: (not git; after the branch is merged)

| Step | Action |
|---|---|
| Z1 | Make Z: a clone (clone `barbaLab/NeuralEmbedding` to `Z:\R03\Results\NeuralEmbedding-git`). Verify `git status` there is clean against the merged branch, then swap folder names. The workstation pulls; no more copies. |
| Z2 | Move, do not delete, `test-results/`, `.gpfa-dev/`, `docs/validation/gpfa-backends/runs/` and `umapAndEpp.zip` to `Z:\R03\Results\NE-evidence\`, with a SHA-256 manifest. |
| Z3 | Recreate `.neuralembedding/venv` on local disk. Then delete caches, `*.asv` and the empty `+CCA/+mcca`. |
| Z4 | Move `custom/` to a private `R03-analysis` repository (audit phase P4). The analyzer shows that `custom/` calls functions it does not contain: `r03Config`, `r03DynamicsConfig`, `r03FromNE`, `r03PythonExecutable`, `run_ne_checks`. Resolve these first. |
| Z5 | Archive `NeuralEmbedding scripts/` to `NE-evidence/legacy-scripts/`. Delete the empty `NeuralEmbedding-workstation-update-cda86c9`. Keep `NeuralEmbedding-backup-20261124` until Z1 is verified. |

## 7. Decisions needed

- **A1**: Restore `computeEventDensity` by porting `arclength` unchanged (recommended), or remove the method with a deprecation.
- **A2**: For the dead upstream GPFA files, either:
  - (a) keep them in place and list them as unreferenced and non-functional in a `+embedding/+GPFA/README.md`, preserving the vendored tree as received (recommended); or
  - (b) move them to `deprecated/+embedding/+GPFA-upstream/`.
- **A3**: Untrack `umapAndEpp.zip` (recommended) or keep it.
- **A4**: Folder name `qualification/` and whether `benchmarks/run_gpfa_backends.m` moves with the runners (recommended: it stays in `benchmarks/` and calls into `qualification/`).
- **A5**: Approve the doc moves in commits 7–8, in particular the `VALIDATION.md` split.
- **A6**: Wrappers stay public and legacy-labelled (recommended), or start a deprecation cycle now.

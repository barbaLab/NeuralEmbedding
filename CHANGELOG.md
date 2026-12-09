# Changelog

All notable changes to NeuralEmbedding. The pre-clean-up state (`47ef48c`) will be published as a legacy release.

## Unreleased

### Added

- Regression baseline for the Part B refactors: `tests/testRegression.m` recomputes nine fixed-seed cases (`tests/regression/regressionCases.m`: PCA/FA/GPFA fit, inference, prediction and fit quality; frequency GPFA; `crossValidate`; `crossValidateGPFA` in trialScore and leaveUnitOut modes; every `metrics.registry` entry; a two-session `validateNE` run) and requires them to equal `tests/regression/baseline/` bit for bit, after removing the timing, timestamp, host and source-provenance fields listed there. `tests/regression/generateRegressionBaseline.m` writes the baseline and `MANIFEST.json` (generating commit, MATLAB release, platform, seeds). The comparison runs only on the release and platform that wrote the baseline; the CI job (R2024b) filters these tests and still fails on any other skip.
- `tests/testDocumentationLinks.m`: every relative link and `#anchor` in tracked Markdown (outside vendored `external/`) must resolve to a tracked file, folder or heading.
- Fit-quality diagnostics, quality-gated refit and CV gating (`embedding.fitQuality`, `fitQualityPolicy`, `fitWithQuality`, `cvGate`, `qualityGate`, `loadingAgreement`); quality plots in `+reporting`; `NeuralEmbedding.plotDims`. See ADR-0006.
- Optional timescale floor for frequency GPFA (`gpfaBackend.minTimescaleMs`).

### Changed

- `docs/index.md` now leads with the entry points, then reference material, then audits and dated records. The README states which CV function covers which methods. `INSTALLATION.md` declares Signal Processing Toolbox as optional and lists the two paths that use it.
- Root documentation consolidated; the root keeps `README.md`, `INSTALLATION.md`, `CHANGELOG.md` and `THIRD_PARTY_NOTICES.md`. `CUSTOMIZATION.md` moved to `docs/how-to/customization.md`; `MULTISET_STATUS.md` moved to `docs/methods/multiset-status.md`; `ARCHITECTURE.md` merged into `docs/architecture/overview.md` (section "Supported analysis framework"). `VALIDATION.md` split by topic, each section verbatim: "Setup and tests" into `INSTALLATION.md`; "Fitting and inference" into `docs/methods/count-models.md`; "Held-out validation" into `docs/methods/held-out-validation.md`; "Participation ratio and parallel analysis" and "Before biological interpretation" into `docs/explanation/scientific-concepts.md`; "Framework and archive" into the architecture overview; the introduction and the dated fit-quality entry into the new `docs/validation/status-history.md`.
- Documentation moved out of `docs/project/` (content unchanged apart from link fixes). To `docs/specs/`: `MATLAB_STYLE_SPEC.md`, `SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md`, `NEURAL_EMBEDDING_WORKFLOW_INTEGRATION.md` renamed `NE-SPEC-003.md`, `NE_PIPELINE.md` renamed `NE-SPEC-004.md`. To `docs/history/`: `GPFA_BACKENDS_WORK_LOG.md`, `WORKFLOW_PATCH_VERIFICATION_STATUS.md`, `documentation-status.md` and `docs/neuraldynamics_implementation_map.md`. `docs/project/` keeps `roadmap.md` and `documentation-maintenance.md`.
- Qualification runners moved to a new top-level `qualification/` folder: `tests/optional/{finalizeGPFAEvidence, gpfaValidationSource, runGPFAConcurrencyValidation, runGPFACorrectiveValidation, runGPFAFitQualification, runGPFAIntegration, runGPFARealSmoke, runInstalledGPFAValidation}.m` and `examples/run_workstation_gpfa_validation.m`. Use `addpath('qualification')` instead of `addpath('tests/optional')`. `benchmarks/run_gpfa_backends.m` calls them from there, and source manifests now include the folder.

### Removed

- From the former `VALIDATION.md`: the "Revised R03 entry point" and "Local study files" sections, which were specific to R03. Current R03 entry points are in `docs/how-to/r03-workstation.md`, and `custom/` ownership is in `docs/how-to/customization.md`.
- Convenience wrappers `embedding.PCA`, `embedding.FA`, `embedding.GPFA`, `embedding.GPFA_BLOCKINV`, `embedding.GPFA_FREQUENCY` and `embedding.GPFA_MGPLVM`. `embedding.fit` is the single entry point: replace `[E,model,result] = embedding.X(D,p)` with `[model,result] = embedding.fit(D,'X',p); E = result.latent;`.
- `deprecated/+embedding/+UMAP/umapAndEpp.zip` (12.9 MB) is no longer tracked and is ignored; its SHA-256 is recorded in `deprecated/README.md`. History is not rewritten.
- 16 unreferenced upstream GPFA entry points moved from `+embedding/+GPFA` to `deprecated/gpfa-upstream/`, keeping their layout: `core_gpfa.gpfaEngine`, `cosmoother_gpfa_viaOrth`, `cosmoother_gpfa_viaOrth_fast`, `causalInference`, `causalInferencePrecomp`; `core_twostage.twoStageEngine`, `cosmoother_fa`, `cosmoother_pca`, `fastfa_estep`; `util.getTrajNewTrials`, `postprocess`, `cutTrials`, `getSeq`, `segmentByTrial`, `smoother`, `parseFilename`. They could not run inside the package (unqualified calls, removed `princomp`). Replacement: `embedding.fit`.

### Fixed

- `NeuralEmbedding.computeEventDensity` (and so `plotEventDensity`) works again. It called `metrics.compute.arclength`, which had been archived to `deprecated/`, and failed whenever it was called. The cumulative chord-length computation is now a local function in `@NeuralEmbedding/NeuralEmbedding.m`, ported with unchanged arithmetic; `tests/testEventDensity.m` compares the result with the archived original.

# Changelog

All notable changes to NeuralEmbedding. The pre-clean-up state (`47ef48c`) will be published as a legacy release.

## Unreleased

### Added

- Fit-quality diagnostics, quality-gated refit and CV gating (`embedding.fitQuality`, `fitQualityPolicy`, `fitWithQuality`, `cvGate`, `qualityGate`, `loadingAgreement`); quality plots in `+reporting`; `NeuralEmbedding.plotDims`. See ADR-0006.
- Optional timescale floor for frequency GPFA (`gpfaBackend.minTimescaleMs`).

### Changed

### Removed

### Fixed

- `NeuralEmbedding.computeEventDensity` (and so `plotEventDensity`) works again. It called `metrics.compute.arclength`, which had been archived to `deprecated/`, and failed whenever it was called. The cumulative chord-length computation is now a local function in `@NeuralEmbedding/NeuralEmbedding.m`, ported with unchanged arithmetic; `tests/testEventDensity.m` compares the result with the archived original.

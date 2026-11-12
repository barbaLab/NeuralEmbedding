# ADR-0003: Frozen model attachment, CV history and gramm reporting

**Orchestration update, 2026-11-05:** [ADR-0004](ADR-0004-session-array-validation.md)
promotes session arrays and the generic wrapper. This record remains authoritative
for the original model/history boundary. Its earlier MATLAB results do not cover
the newer pipeline implementation.

**Status:** Implemented under the maintainer's workflow-patch request; synthetic software checks pass in MATLAB R2024b ([verification record](../validation/workflow-2026-10-29/README.md)). Scientific validation, GPFA parity on real data and cross-release restore remain open.
**Date:** 2026-10-29
**Related specification:** `../project/NEURAL_EMBEDDING_WORKFLOW_INTEGRATION.md`

## Context and decision

The functional `embedding.*` fitting pipeline and the interactive `NeuralEmbedding`
class previously required a second fit to reconstruct plots from saved cohort
results. CV records were not available from the class, and reporting lacked a
canonical source-data schema. Refitting could change the model identity.

Adopt a **full model record** only in a descriptive full-data slot, with exact
unit order, trial IDs where recorded, sample width and converged model checks.
Re-run `embedding.infer` on the original count trials; never reuse unexplained
latent coordinates or fit a replacement. Preserve the model struct without
altering its optimization parameters or fit timestamp. Retain a model-specific
provenance sidecar; an unknown data hash stays `unknown`.

CV scores have a distinct owner: a serialized validation history. The class
facade explicitly launches nested CV only when requested, never overwrites the
descriptive model, and delegates reporting to read-only functions in
`+reporting`. `gramm` is an optional, user-installed plotting dependency;
report-table normalization does not depend on it.

## Alternatives rejected

- Copying the loading matrix `W` without model preprocessing: insufficient for
  inference and irreproducible latent coordinates.
- Refitting on import: could change parameters, coordinates, seeds and results.
- Treating outer fold models as full-data descriptive fits: confuses training
  and evaluation populations.
- Using fold-level SEM or significance tests for animal-level changes: creates
  pseudoreplication.

## Event indexing correction

The old `addEvents` remapped sparse event-bearing trial indices to consecutive
indices. This disagreed with its documented contract (`Trial` is the original
1-based object trial index) and could misplace events when conditions were
filtered. The updated implementation preserves these indices and rejects
out-of-range/noninteger values. Historical calls that deliberately relied on
implicit acquisition-ID renumbering must construct an explicit trial mapping
before `addEvents`; this is a deliberate compatibility correction.

## Legacy plot corrections

- `plot3` maps the closest-trajectory ranking back to original trial indices
  before looking up events. The ranking is now the summed squared distance of
  the first three dimensions to the median trajectory (previously a maximum of
  signed sums), and is used only when all selected trials share one physical
  time grid; otherwise the first selected trials are drawn in order, without
  interpolation or truncation.
- `plot3` and `animate3` raise `NeuralEmbedding:PlotRank` when fewer than three
  dimensions were fitted. `peth` raises `NeuralEmbedding:TrialGrid` for
  unequal-length windows; it previously warned and returned.
- `plotEventDensity` on an object array requests one output per element.

## Deliberate limits

- The original functional `embedding.fit` record does not cryptographically
  identify the training count array. Exact unit order and supplied trial IDs
  can be verified, but **source count identity cannot be proven without an
  independent dataset fingerprint**. Imported source IDs are declarations,
  not computed hashes.
- The caller must supply original canonical session counts to reconstruct an
  interactive object; a flat `validation.csv` is insufficient.
- Method defaults and user-configurable class properties remain public and
  are not all observable via MATLAB property listeners. Changes outside the
  documented preprocessing setters require explicit cache scrutiny.
- Descriptive figures are not scientific validation of task dynamics. Animal
  relationships and inferential uncertainty belong to downstream analyses.
- Runtime support for MATLAB versions and gramm revisions must be established
  in a MATLAB environment; the patch is not certified by source inspection.

## Validation and reversal conditions

Run `tests/run_all.m` and the supplied integration tests in MATLAB, including
PCA/FA/GPFA attachment parity, save/load, negative cases, gramm offscreen
plots and exports. If a failed check modifies existing fitted models or changes
pre-existing numerical results, reject the release until corrected.

References: `../project/MATLAB_STYLE_SPEC.md`,
`../project/SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md`,
`../methods/held-out-validation.md`.

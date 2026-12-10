# NeuralEmbedding: unified workflow, model persistence, validation reports and visualization

**Current revision, 2026-11-05:** [NE-SPEC-004](NE-SPEC-004.md) and
[ADR-0004](../decisions/ADR-0004-session-array-validation.md) supersede this initial
specification's orchestration/public-workflow proposal. Session arrays now enter
through `validateNE`, with `extract.fromNE`, value-only backend jobs and optional
`attachRun`. The sections below retain the original specification and its earlier
implementation history; consult the newer contract for current signatures and
the [new verification record](../validation/ne-pipeline-2026-11-05/README.md) for status.

**Document ID:** NE-SPEC-003  
**Status:** Implemented; synthetic software checks pass in MATLAB R2024b with gramm (2026-10-29, [verification record](../validation/workflow-2026-10-29/README.md)). Milestone M6 is **not** complete: no real-data run, cross-release restore or independent clean-environment rerun has been done.  
**Prepared:** 2026-10-29  
**Intended repository location:** `docs/project/NEURAL_EMBEDDING_WORKFLOW_INTEGRATION.md`  
**Scope:** MATLAB class/functional-model interoperability; validation lifecycle; `gramm`-based summaries; existing interactive plotting; documentation and testing.  
**Source inspected:** User-provided `NeuralEmbedding.zip`, dated 2026-10-29. Confirm implementation against the working Git tree before editing; the ZIP is a snapshot, not a verified commit.

## 0. Implementation instructions and authority

This is an actionable change specification for a developer or coding agent. **Implement and test the interfaces below; do not treat proposed signatures as currently available.** Make changes in small, reviewable units while preserving existing supported APIs and scientific meaning.

**Mandatory in-repository references:**

- [`docs/project/MATLAB_STYLE_SPEC.md`](MATLAB_STYLE_SPEC.md) — authoritative guide for all new or modified MATLAB layout, naming, function help blocks, comments, error handling, examples, tests and scope control. Follow surrounding coherent file style when appropriate. Comments should explain data layout, units, assumptions and decisions rather than narrate syntax. Do **not** use the existing NeuralEmbedding source as evidence of the author's personal style.
- [`docs/project/SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md`](SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md) — architectural decisions, method specifications, test layers, run provenance, release gates and documentation policy. In particular, distinguish **software verification**, **numerical validity**, **held-out predictive validity**, and **scientific construct validity**.
- [`docs/architecture/object-lifecycle.md`](../architecture/object-lifecycle.md), [`docs/reference/data-formats.md`](../reference/data-formats.md), [`docs/methods/held-out-validation.md`](../methods/held-out-validation.md), [`docs/science/questions.md`](../science/questions.md), and [`docs/project/roadmap.md`](../project/roadmap.md).
- For study applications, the study's separately maintained scientific and analysis charter and its current decision records determine estimands and inferential claims; a working software example is not a manuscript result.

No new hidden defaults, historical-model migrations, biological inclusion rules or automatic internet dependency installs. If a decision alters the observable API, model identity, metric definition or validation population, document it through an ADR and regression tests.

## 1. Motivation and objective

**User problem.** Today `embedding.fit`/`embedding.crossValidate` produce explicit models and diagnostics, whereas `NeuralEmbedding` retains models, trajectories, selections and plots for interactive use. `execution.analyzeSessionArea` produces `record.models.(METHOD).model`, `.inference`, `.selection` and `record.validation`, but does not attach them to a `NeuralEmbedding` object. Re-running `findEmbedding` merely to obtain plots risks a different fit. Validation values can be exported, yet they lack a standard, honest graphical report.

**Target workflow:**

```text
Canonical counts + verified IDs / source manifest
     |                                 |
     +--> embedding.fit / execution.* --+--> model + inference + CV + provenance
                                          |
                         verify and attach WITHOUT fitting
                                          |
                               NeuralEmbedding handle
                               /                   \
                    interactive plots        metrics / diagnostics
                               \                   /
                                locked result tables
                                         |
                             reporting.* + gramm
                                         |
                         figures + source data + report manifest
```

**Success means:** a user can run a validated functional or cohort pipeline once, reconstruct an interactive object using the **same model**, save/load it, inspect validation without re-running CV, and generate standardized `gramm` figure panels using frozen records. A single call may initiate *new* CV when explicitly requested; reporting never triggers model fitting.

**Non-goals:** rewriting PCA/FA/GPFA; replacing nested CV; adding new neural or behaviour metrics; treating CV folds as biological animals; converting exploratory study results into confirmatory findings; implementing historical unsupported CCA/MCCA; GUI development; changing MATLAB's serialization format or supporting every historic object schema.

## 2. Verified starting state: code contracts and gaps

| Existing code | Verified behavior | Gap / risk to address |
|---|---|---|
| `@NeuralEmbedding/NeuralEmbedding.m` | Handle object with raw `D_`, binned `P_`, display `S_`, `Models_`, `E_`, `MetricResults`; `saveobj`/`loadobj` preserve fitted state without refit. | Private model slots cannot be populated from functional records; stale metrics survive preprocessing changes. |
| `@NeuralEmbedding/findEmbedding.m` | Calls `embedding.fit` or `embedding.infer` with `projectOnly=true` for one population; stores `trainingTrialIDs`. | No `attachModel`; project-only requires an existing internal model. |
| `+embedding/fit.m`, `infer.m` | Schema-2 model, retained-unit identities, learned transforms, diagnostics, `latent` and `prediction`; inference checks `unitIds` when supplied. | Attachment must protect all model/data/coordinate invariants, not merely copied loadings. |
| `+embedding/crossValidate.m` | Nested within-session whole-trial/group CV; `summary` has method/fold/rank/MSE/R²/unit count/convergence/error; `folds` retain inner scores and errors. | No standard view of fold failures, rank availability or provenance; absence of an error string does not imply all candidate fits succeeded. |
| `+embedding/crossValidate.m` (`design "flat"`) | Full-data model dimension selection, with per-rank mean scores and failures in `byDimension`. | Tuning scores must never be called held-out performance. |
| `+execution/analyzeSessionArea.m`, `assembleRun.m` | Retain `record.models`, `record.validation`; assemble `run.validation` and write `validation.csv`; execution integrity recorded. | No packaged report builder; `run` need not contain sufficient raw counts to rebuild an object. |
| `plot3`, `animate3`, `peth`, `plotEventDensity` | Legacy visual entry points exist; `plotEventDensity` already instantiates `gramm`. | Plotting methods lack comprehensive new-regression coverage; known event-index, array-return and shape hazards. |
| `docs/how-to/saving-and-loading.md` | Verified small PCA/model and class-object round trips under audit environment. | Neither all plots nor cross-release restore is certified. |

The new workflow must preserve the distinction between **frozen descriptive full-data fits** and **outer held-out predictions**. Cross-validation's outer models are fitted on subsets; do not silently choose one of them as the descriptive full-data fit.

## 3. Interfaces and ownership

Add two complementary capabilities: **attach externally fitted models** to an object, and **store/read validation records** separately. Place figure/report work in an independent functional package; keep the handle class thin.

### 3.1 Proposed public entry points

| Proposed interface | Purpose | Side effects |
|---|---|---|
| `ne.attachModel(area, model, options)` | Validate and adopt an existing PCA/FA/GPFA **schema-2** model into the correct private area slot; infer selected data with frozen parameters. | Changes only the affected model, inference/cache and model provenance; **never fits**. |
| `ne.attachValidation(cv, area, options)` | Record a validated-on-input CV result and its identity/provenance; may also take an explicitly normalized report. | Stores immutable-by-convention validation history; never fits. |
| `cv = ne.validateEmbedding(methods, dimensions, options)` | Convenience facade over `embedding.crossValidate` for selected single area/trials; stores the result. | **Fits CV models**, not the descriptive model; only when explicitly called. |
| `ne.plotValidation(options)` | Plot attached validation using the standalone reporting package. | Figures and optional file exports; never fits or mutates model state. |
| `ne = NeuralEmbedding.fromSessionFit(session, fitRecord, options)` | Construct from an explicit canonical session **with original counts**, then attach `fitRecord.model` and associated `fitRecord.inference` when compatible. | No refitting; throws on missing/incompatible source data. |
| `report = reporting.summarizeEmbeddingValidation(input, options)` | Normalize CV/run/attached history into validated tables and clear invalidity reasons. | Pure read-only computation on existing results. |
| `figs = reporting.plotEmbeddingValidation(report, options)` | Build `gramm` panels from normalized source tables. | Figures only; no inference. |
| `manifest = reporting.exportEmbeddingValidation(report, figs, folder, options)` | Save locked tables, status/metadata and plots to a **new** report directory. | File outputs; no fit, no validation recalculation. |

Public method names and argument validation must be finalized in an ADR before coding. Prefer existing MATLAB name-value conventions where compatible with supported releases. Do not expose `Models_` or `E_` as writable public properties.

### 3.2 Attachment contract (`attachModel`)

**Preconditions — all must pass before mutating any state:**

1. Scalar `NeuralEmbedding` instance; one unambiguous named area or `AllNeurons` selected; method `PCA`, `FA` or `GPFA`; model has `schemaVersion == 2`, correct field types, finite required parameters, and acceptable `fitDiagnostics.converged` state. Default **reject nonconverged models**, with no override that could mark them validated. A separate diagnostic-only mode may retain them outside `Models_`.
2. Input model's `inputUnitIds` must **exactly match** the selected object's full input unit IDs, including order, not merely sorted membership or the surviving `unitIds`. Verify `unitMask`, retained rank and count rows. No silent reordering, dropping units, padding, or accepting repeated/unknown IDs. Matched-unit identities across days remain a user/data provenance responsibility.
3. `model.options.binWidthMs` equals the object's actual binned sample width; source is unsmoothed count data with compatible physical bin times, transform/standardization and training preprocessing semantics. Verify the model's learned train-only transformations are present. Never import only `W` as a substitute for a complete model.
4. Record `fitTrialIDs`, `trialIds`, `groupIds` and explicit fitting scope (`full-data descriptive fit` versus a specified training fold). Imported `fitRecord.inference` can be retained **only** after checking trial identity, shape, unit IDs, method/rank and numerical parity against `embedding.infer(model, selectedCounts, [], unitIds)`. Easiest safe baseline: **discard imported trajectory cache and regenerate it through `embedding.infer` without fitting**.
5. A time/condition mask that changes the quantity being inferred must be recorded. Reject unverified reconstructions where window positions, bin centers or trial order cannot be established. Do not infer acquisition overlap from row numbers.
6. The current `NumPC` is a **global display request** whereas attached models can have different selected ranks in different areas. Introduce a deliberate display-rank policy: per-area rank tracking or explicit plot truncation (`displayDims <= model rank`), with a readable error when the request exceeds fitted rank. Do not silently modify the learned model's rank or refit to satisfy a plot.

**Transactional behavior:** validate using local variables, compute frozen inference, then update one model slot and its `E_`/`W_` views atomically. On any error, leave the object unchanged. Do not mutate MATLAB RNG state, source model structs, original D/P/S or unrelated areas. Store an `AttachedModelProvenance` entry containing model schema, method, area, full-data/fold role, fit IDs, source identifiers/hashes, attachment date, fit config hash, convergence and verification result. If `source hash` is unknown, store `unknown`, not a fabricated value.

**State invalidation:** attachment must invalidate/mark stale **only** metric entries depending on the replaced model or selection; preserve prior results with explicit `status="stale"` and their original provenance, or archive them in history. Never leave stale metrics looking current. Any preprocessing mutation that clears a fitted model must also detach incompatible attached validation/model views, while retaining auditable history. Define one dependency/signature helper reused by model, metric and validation caches. Changing *display-only* style must not trigger refit.

**Failure policy:** throw actionable `NeuralEmbedding:...` identifiers for schema, missing source counts, rank, identity/order, bin time, unsupported model role and incompatible inference; no automatic fallback to `findEmbedding(method)` because that would refit.

### 3.3 `fromSessionFit` bridge

`fromSessionFit` takes (a) a canonical normalized session with `counts`, `time`, `unitIds`, `area`, `trialIds`, `groupIds`, `animal`, `session`, and condition/phase where available; (b) the **final** `fitRecord` under `record.models.(method)`; and (c) the intended area/method. It must not reconstruct raw counts from `run.validation`, which contains score rows rather than samples.

The factory uses `datareader.read`/the existing constructor, validates the session's area view and sampling interval, selects the intended area and calls `attachModel`. If the recorded `fitRecord.inference` came from a different row subset than the reconstructed object, its cache cannot be adopted; use frozen inference only after verifying trial scope. Store training selection provenance (`fitRecord.selection`) as **tuning**, not an outer generalization estimate. Attach `record.validation` separately when it can be mapped to the same area/trial population.

**Example of the *target* API (illustrative; not yet executable):**

```matlab
setupNeuralEmbedding;

% session must be the verified, normalized input used for the run.
fitRecord = record.models.GPFA;

ne = NeuralEmbedding.fromSessionFit(session, fitRecord, ...
    'Area', "RFA", 'Method', "GPFA");

% The stored fit is reused. The package performs inference, never fitting.
assert(isequal(ne.Model{1}.fitTimeUTC, fitRecord.model.fitTimeUTC));

ne.attachValidation(record.validation, "RFA", 'Scope', "withinSession");
ne.plot3(20);
figs = ne.plotValidation('Panels', ["performance", "rankCoverage"]);

save('fitted_session.mat', 'ne', '-v7.3');
```

For `model` vs `record` full-data/fold ambiguity, default to **reject** fold models for the descriptive default slot unless an explicitly named fold-exploration role is requested. No attached model should be mislabeled a universally trained representation.

### 3.4 Validation facade (`validateEmbedding`)

- Exactly one selected area per invocation. Derive selected trial counts from `P` and identity/group metadata from `TrialIds`, `GroupIds` or a verified `splitRegistry`; pass existing `embedding.options(..., "cv")` and `embedding.crossValidate` without reimplementing CV.
- Expose all fit/split options explicitly through the existing options factory; do not use the object's current fitted model or its learned transforms inside CV folds. Independent CV must learn all preprocessing and dimension selection on its own training data.
- Require an explicit split policy. If only synthetic row IDs or unknown overlap provenance are available, classify the result as **provisional** and emit a clear warning; do not silently claim leakage-safe independent trials. Study cohort runs should normally consume an audited split registry.
- Return the original `crossValidate` struct without lossy reduction; store it alongside its source identity, per-area key, scope, requested method/dimensions, split-registry status/hash, options/config and support counts. Repeated invocations generate distinct records or overwrite only on an explicitly identical content key.
- Validation **must not** replace the descriptive `Model`/`E` state. Attach/infer on the full-data model and CV can coexist.
- `attachValidation` should accept a raw `crossValidate` output or a per-area run validation struct. Reject an unlabeled summary `table` as a full record (a table may be admitted as **summary-only**, with an explicit loss-of-details status and disabled rank-coverage plots).
- `ValidationResults` may be a public read-only dependent accessor backed by private storage; ensure it is serialized. Define `validationFor(area, method, selectionKey)` retrieval rather than relying on ambiguous array indices.

## 4. `gramm` validation reporting subsystem

Build plots from **frozen result structures and normalized tables**, not by calling `embedding.fit`, `crossValidate`, `computeMetrics`, or object reprojection during plotting. `gramm` is an explicitly optional external plotting dependency for the core library, **required** for validation figures; no silent install or copy of external sources. Fail with a clear install/path message when reporting is invoked without it, and record installed dependency provenance (version or source revision if available).

### 4.1 Normalized reporting data schema

Implement `reporting.summarizeEmbeddingValidation(input, options)` with adapters for:

- one `embedding.crossValidate` result (requires explicit user-supplied animal/session/area/phase metadata if meaningful);
- one `execution.analyzeSessionArea` record containing `.validation`, `.models`, `.area`, `.animal`, `.session`, `.phase`;
- a complete `run` (read `run.results` to preserve fold details; use `run.validation` as a cross-check);
- one or more `NeuralEmbedding` objects with attached validation and model provenance;
- already exported reports with the same normalized schema (read-only rendering).

It returns a `report` struct with at least:

| Table | Grain and essential columns |
|---|---|
| `outerFolds` | animal, session, phase, area, method, outerFold, dimension, mse, r2Constant, r2Event, nUnits, converged, error, status, trial/group support, provenanceStatus, runID. One row per outer held-out evaluation; never one row per trial or unit. |
| `innerCandidates` | all dimension × innerFold × outerFold × method candidates, original loss (retain `Inf`), finite/valid indicator, full or classified error, attempted/completed status and rank availability. Preserve absent candidate attempts as `unknown`, not fitted failures. |
| `finalFits` | role=`full-data descriptive`, selected dimension, convergence, fit diagnostics, selection completeness, source/session keys. One row per final model. |
| `sessionSummaries` | one row per animal × session × area × method; mean/median **valid outer** scores, number of requested/valid folds, failures, selected-rank distribution, missingness and status. Do not call a partial mean complete-CV performance. |
| `groupSummaries` | optional descriptive grouping of `sessionSummaries` by phase/area/method, including **animal count** separately from sessions/folds; preserve paired animal IDs. No inferential P values by default. |
| `integrity` | record/split registry/inventory status, corrupt/missing/unexpected jobs, provenance caveats and data availability. |
| `figureSource` | exact tables/columns used by each figure, including exclusion/finite filtering reasons. |

Add a `report.metadata` entry containing schema version, data source, metric definitions (e.g. R² denominator and transformed-count scale), CV/split scope, input source IDs, software/config hashes when known, generation timestamp and limitations. Do not infer unique animal identity from session file names. Status values must distinguish `valid`, `partial`, `nonconverged`, `failed`, `unsupported`, `provenanceUnknown`, and `summaryOnly`. A successful numerical fit and a credible acquisition-level split are separate flags.

**Checks:** enforce uniqueness of method × fold × animal × session × area × runID; verify inner matrix dimensions against candidate dimensions; verify a `run.validation` row corresponds to a full per-area record before combining; retain negative R² and finite zeros; never replace invalid/Inf values with zero; report denominator and data scale. One row of `run.validation` alone cannot reconstruct inner candidate failures.

### 4.2 Required figure panels (all in `gramm`)

Each plot function returns the `gramm` object(s), MATLAB figure handle(s), source-data table(s), and provenance. Figures should work headlessly where graphics are available. Use small stable categorical palettes, consistent axis labels, and identical plotting rules for Pre and Post; use distinct aesthetic encodings for **method**, **phase**, and **status**.

| Panel key | Figure design / implementation | What it answers / prohibited inference |
|---|---|---|
| `performance` (default) | Outer-fold held-out `r2Constant` and `r2Event`, separate facets/scales, `gramm.geom_point` for individual folds and a descriptive `gramm.stat_summary` only when support is clear. Draw a zero reference line; negative scores visible. Facet area/method; label R² baseline and transformed-count scale. | Does model prediction exceed its baseline? Fold points are dependent within sessions and must **not** create animal-level CI/P-values. |
| `pairedSessions` (default when meaningful) | One summarized score per animal per phase, matched Pre/Post lines/points, faceted by area and method. Display **individual animal identities** and missing pairs. For animals with multiple sessions per phase, use a prespecified equal-animal aggregation and show support. | Descriptive pre/post comparison; not evidence of biological change from fold-level tests. Prohibit pairing if identity uncertain. |
| `selectedRank` (default) | Distribution of selected dimension across outer folds, with method and area separation and counts/coverage labels. Include the final full-data selected rank with a *different* marker or separate facet, not as an independent fold. | Numerical selection stability, **not intrinsic neural dimensionality**. |
| `rankCoverage` (required) | Dimension × fold candidate map: use `gramm.geom_point` with fixed square marker (or `gramm`-supported tile aesthetic) coloured by finite/converged/failed/unknown status; supplementary loss-versus-dimension curves restricted to eligible finite fits. Facet by method/area, provide explicit coverage denominators. | Are high-dimensional candidates missing because of fitting failure? Plot failures; do **not** plot only winning dimensions. |
| `fitHealth` (required) | Stacked or faceted counts of converged, nonconverged, failed and unavailable outer fits; support by method, phase, area and session; show `nValid/nRequested`. Where available add optimizer/restart diagnostics as a separate panel. | Exposes numerical failure imbalance; never recode failure as poor predictive performance. |
| `sampling` (required) | Paired or faceted distributions of per-fold retained unit counts and actual train/test groups/trials, plus outcome-support imbalance when known. Data fields not available should appear as `not recorded` in the report, never imputed. | Can trial/unit/sample composition account for score differences? |
| `provenance` (required report section) | Compact status count or categorical plot for known/unknown dependence groups, missing integrity jobs, and dataset/run caveats; full text reasons in CSV/manifest. | Is the prediction population auditable? Not a numerical validation score. |
| `mse` (optional) | MSE by method/area/session and transformed-count scale. Avoid comparing different count/variance scales across sessions as if comparable. | Descriptive error magnitude; not direct strength of dynamics across phases. |

**`gramm` behavior:** use the existing `plotEventDensity` integration as a local coding reference, but put data shaping outside drawing calls. Favor `g = gramm('x', ..., 'y', ..., 'color', ...); g.geom_point(); g.facet_grid(...); g.set_names(...); g.draw();` or the documented syntax for the installed `gramm` version. Check which plot primitives and categorical labels work in the tested version before relying on `geom_tile`, custom point shapes or vector export. Avoid silently aggregating repeated trials/folds via a default statistic. If a desired panel is unsupported by `gramm`, implement an alternative *within gramm* where adequate, or mark the panel unsupported with a precise diagnostic rather than silently substituting a different inferential display.

**Empty/partial cases:** a single fold should still render its individual value without fabricated error bars. If no valid folds exist, render a status panel describing failure and save `outerFolds.csv`; never show an empty graph that resembles a null effect. Summary-only exports can plot basic performance but must disable inner-candidate/coverage reports with explicit explanation.

### 4.3 Reporting API and export contract

**Proposed use (not yet executable):**

```matlab
report = reporting.summarizeEmbeddingValidation(run);

figs = reporting.plotEmbeddingValidation(report, ...
    'Panels', ["performance", "pairedSessions", "selectedRank", ...
               "rankCoverage", "fitHealth", "sampling", "provenance"]);

manifest = reporting.exportEmbeddingValidation(report, figs, ...
    'C:/study/validation_report_001', ...
    'Formats', ["svg", "pdf", "png"]);
```

Output directory must be newly created or explicitly verified empty; no accidental overwrite. Export `report.mat`, `metadata.json`, `manifest.json`, `outer_folds.csv`, `inner_candidates.csv`, `final_fits.csv`, `session_summaries.csv`, `group_summaries.csv` when defined, `integrity.csv`, and **figure-specific source CSVs**. Save vector figures at legible physical sizes if the graphics/`gramm` combination supports them; log unsupported export formats explicitly. Keep figure-generating code, `gramm` version/revision, config and plot options. Do not serialize a `gramm` object as the only reproducible plot artifact.

The manifest must distinguish `executionComplete` from `scientificallyValidated`, preserve invalid/failure counts and explicitly enumerate missing columns/plots. Source tables are the authority for final figure re-generation; plotting must not rerun CV or change scoring. Export functions may compute purely descriptive summaries from locked fold records but never recompute model fits or inferential statistics.

### 4.4 Design constraints for scientific interpretation

- In nested CV, **outer fold scores** estimate neural prediction on held-out trials/groups; **inner scores** select rank. Compare candidate ranks only on their designated inner data. Never pool inner and outer errors as observations of one process.
- R² is baseline-relative prediction in transformed-count space; record exactly whether constant or event template is the denominator. `r2Event` may be negative. MSE may not be directly comparable across unequal neuronal variance or preprocessing settings.
- Do not interpret the most frequently selected rank as intrinsic dimension when candidate rank coverage is unequal or high ranks failed to converge.
- Show the **animal** as the generally independent replicate for biological comparisons. Session summaries are nested, folds are technical evaluations. Any group CI or statistical test must be external to the plotting layer and supplied as a separate, locked result with its actual estimator, dependence treatment and uncertainty definition.
- Plot outcome/session/sampling composition, errors and negative controls where present. No non-significant result may be labelled "unchanged"; no blank plot may be interpreted as preservation.
- An event-aligned dataset describes the population of trials in which the event occurred, not trials without it. Unknown chronological/overlap IDs prevent strong leakage-safety claims.

## 5. Existing interactive visualizations: repairs and tests

Keep `plot3`, `animate3`, `peth`, `computeEventDensity` and `plotEventDensity` public APIs working for existing callers. Refactor only as needed for correctness and maintainability; do not redesign legacy displays as validation plots.

1. **`plot3` event indices:** replace filtered-selection index lookup with the correct mapping from `find(obj.cMask)` to original trial indices. Align event `Trial` semantics with `addEvents` and explicitly test events after filtering conditions; never treat local filtered index as global ID. Verify per-trial time mapping and reject unsupported event/time mismatch.
2. **Unequal trial lengths:** `plot3` currently concatenates/uses `cat(3,...)` when finding representative trajectories. Replace this selection with a documented safe rule: require a verified common physical-time grid for distance-to-template ranking; otherwise offer deterministic non-ranking/fixed-ID display or return an informative error. Do not silently truncate/interpolate/warp trajectories.
3. **Dimensions and slots:** verify `>=3` available dimensions for `plot3`/`animate3`; give a readable error or explicit 2-D alternative (new method only) instead of indexing past stored latent rank. Ensure multi-area views map models/trajectories to the correct area slot. Preserve plot-only dimension truncation without mutating fits.
4. **`plotEventDensity` collection bug:** in the object-array branch call each scalar method for its declared single output (`g{oo} = obj(oo).plotEventDensity(...)`); do not request four outputs. Add test for both scalar and object array with `gramm` available.
5. **PETH and display state:** test homogeneous/heterogeneous time windows, area/condition selection, axes consistency and no unexpected changes to model state. Clear error if representation is unsupported. `peth` uses display `S` and must never be presented as fitted GPFA validation.
6. **Figure handles:** where feasible return useful figure/axes handles without breaking no-output calls; avoid implicit current-figure reliance and closing unrelated graphics. Preserve old signatures as a compatibility baseline.
7. **Persistence:** save/load a heterogenous set of fully fitted objects and inspect `Model`, `E`, attached validation, metric status and subsequent plotting. Save/load must not call `embedding.fit`, update fit timestamp or regenerate RNG-dependent parameters.

## 6. Implementation plan and dependencies

| Milestone | Deliverables / principal files | Acceptance gate |
|---|---|---|
| **M0 — Baseline and ADR** | Freeze source snapshot/tests; `docs/decisions/ADR-0003-model-attachment-and-validation-state.md`; initial API/schema decisions; dependency policy for `gramm`. | Existing `tests/run_all.m` baseline captured; no behavioral changes; assumptions and unsupported cases documented. |
| **M1 — Frozen-model bridge** | `@NeuralEmbedding/attachModel.m`, `@NeuralEmbedding/fromSessionFit.m`, small private common compatibility/provenance helpers; class storage/accessors; `tests/testAttachedModels.m`. | No refit, exact unit/bin/trial identity, inferred states parity, transactional failure, full-data/fold distinction, multi-area and load/save tests. |
| **M2 — CV lifecycle** | `@NeuralEmbedding/attachValidation.m`, `validateEmbedding.m`, `validationFor.m` (or approved equivalents), status/cache rules; `tests/testValidationLifecycle.m`. | Explicit new CV works, imported CV doesn't fit, stale states labelled, schema/source mismatch rejected, outer scores unchanged from functional path. |
| **M3 — Report tables** | `+reporting/summarizeEmbeddingValidation.m`, internal adapters and validators; `tests/testValidationReports.m`. | Exact fold/candidate/error counts, negative R², incomplete/missing runs, rank-coverage denominators, metadata and provenance all preserved. |
| **M4 — `gramm` figures and exports** | `+reporting/plotEmbeddingValidation.m`, `exportEmbeddingValidation.m`, `@NeuralEmbedding/plotValidation.m`; `tests/testValidationGraphics.m`. | Seven required panel families, deterministic source tables, proper missingness/failure visual encoding, no fit calls, headless save checks and missing-`gramm` error. |
| **M5 — Legacy plot fixes and tutorials** | Minimal class visualization corrections, updated docs/tutorials, example `examples/validation_report_workflow.m`; `tests/testVisualizationRegression.m`; release note. | Object plots work on documented shapes and selections; full example reproduces from saved models/CV records; documentation matches actual API. |
| **M6 — Validation/release sign-off** | Synthetic and real-fixture scientific validation, run manifest, compatibility/performance notes, verification report and changelog. | Clean-environment rerun; numerical equivalence to baseline for unchanged methods; explicit supported MATLAB/`gramm` versions and remaining limits. |

Order matters: M1/M2 should not depend on `gramm`; M3 table normalization should be testable without graphics; M4 must not call into numerical fit functions. Avoid a large class rewrite that would risk breaking preserved MAT objects. Use small private helpers instead of copying a second numerical engine.

## 7. Required verification and scientific tests

### 7.1 Software and integration tests

- **Attachment parity:** for each PCA/FA/GPFA, fit a small synthetic canonical population using the functional API; attach it; assert exact method/fit identity and numeric equality (within method-specific tolerance) of `embedding.infer` and `ne.E`. Test saved and restored object. Ensure fit timestamp, model params and RNG are unchanged.
- **Negative attachment cases:** wrong area, reordered units, duplicate/missing unit IDs, wrong bin width, differing count/time window, schema mismatch, rank mismatch, outer-fold masquerading as full-data, missing raw counts, failed inference and nonconverged model. Assert unchanged object state and informative error.
- **CV parity:** compare facade results with an independently invoked `embedding.crossValidate` under identical counts/options/split IDs; check equality of outer fold membership, selected ranks, scores and candidate errors. Validate training-only transforms and no dependency-group overlap.
- **Metric lifecycle:** compute a metric, replace/clear its model and verify it becomes stale or is archived, not silently presented as current. Save/load restores historical and current entries with distinct provenance.
- **Reporting fixtures:** synthesize missing/failed/nonconverged GPFA candidates, negative `r2Event`, differing animal/session counts, missing `run.results`, summary-only input, incomplete provenance and missing job outputs. Verify all denominators, no imputed zeros, and correct plot eligibility flags.
- **Figure tests:** run `gramm` smoke tests with graphics off; assert expected panels, number of groups, saved source tables and exported file existence; close only figures created by the test. Separate `gramm`-missing test to check the message. Do not skip all reporting tests merely because an optional library is absent; table tests remain mandatory.
- **Legacy display tests:** scalar/object-array event-density outputs, filtered event indexing, insufficient latent dimensions, unequal trial grids, PETH on supported data and complete post-load plotting.
- **No-refit instrumentation:** substitute a test double or explicit fit-call counter around `embedding.fit` for attach/import/report/render/load actions; expect zero calls. `validateEmbedding` must explicitly call `crossValidate` and may fit only inside its outer/inner pipeline.

### 7.2 Scientific validation cases

Preserve separate synthetic fixtures for (i) unchanged latent signal with altered firing rate or observation noise; (ii) unchanged geometry but timing jitter; (iii) pure latent rotation; (iv) altered task-locked trajectory reproducibility; (v) missing high-rank GPFA convergence; (vi) a high-leverage unit; (vii) outcome-confounded folds and overlapping windows. Use these to check what the report **reveals** and what it cannot infer. A successful graphics test is not evidence of construct validity.

For a study demonstration, show animal-level descriptive summaries per phase, visibly count unmatched animals, report `nAnimals`, `nSessions`, `nFolds`, `nUnits` and trial/group counts separately, and require the existing provenance gates before describing CV as leakage-safe. No new inferential model or biological claim is authorized by this specification.

### 7.3 Definition of done

- [ ] All proposed public methods documented with executable minimal examples, types, units, supported releases, side effects and failures.
- [ ] Frozen imported model is identical to source; inferred latent states reproduce; **no fitting on attachment, load, plotting or export**.
- [ ] Old `NeuralEmbedding` constructor, `findEmbedding`, `metricInput`, `computeMetrics`, saving/loading and supported visualizations remain compatible.
- [ ] Nested CV original fold/model/error details preserved; `full-data` selection, `outer score` and `inner tuning` never conflated.
- [ ] Report tables and figure source data reconcile to both a complete `run` and its `validation.csv` where applicable; differences are flagged, not silently resolved.
- [ ] Required `gramm` panels make failures, missingness, rank coverage, unit/trial support and provenance legible; plotting uses no model fitting.
- [ ] Study summaries show biological animal replication and never use folds as independent observations for uncertainty.
- [ ] Tests pass (including intentional invalid cases), documentation/ADR and changelog updated in the same PR, run manifest archived with MATLAB/`gramm` versions.
- [ ] Validation report honestly states what is numerical, predictive, exploratory or biologically inferential; unsatisfied provenance/GPFA numerical gates remain visible.

## 8. Recommended public workflow after implementation

The intended everyday flow has **one** fitting event and optional independent validation:

```matlab
setupNeuralEmbedding;

% Obtain verified source session, including physical trial/group identity.
ne = NeuralEmbedding(session, 'fitOptions', fitOptions);
ne.aMask = "RFA";
ne.findEmbedding('GPFA');                 % Fit once, for exploration.

% Explicit CV fits training-fold models; it does NOT replace the display fit.
cv = ne.validateEmbedding(["PCA", "FA", "GPFA"], 1:8, cvOptions);

% Read/report the already stored validation, with no additional fits.
report = reporting.summarizeEmbeddingValidation(ne);
figs = reporting.plotEmbeddingValidation(report);

ne.plot3(20);                              % Inspect saved trajectories.
save('ne_working.mat', 'ne', '-v7.3');
```

For cohort runs, run `execution.*` (or a study adapter) once, then call `fromSessionFit` with the **same normalized source session and selected final fit record**, attach `record.validation`, and generate reports from `run`. This avoids a second descriptive fit. Longitudinal animal-level inference consumes locked animal summaries downstream; it is **not** performed by the general-purpose `gramm` reporting layer.

---

**Historical status when this specification was first drafted:** None of the proposed new `attachModel`, `attachValidation`, `validateEmbedding`, `fromSessionFit`, `plotValidation` or `reporting.*` interfaces has been implemented or run as part of this specification. Existing MATLAB execution and version compatibility were not tested in the environment used to draft this file. The verified present behavior and code defects above were identified by source inspection of the supplied ZIP and its bundled documentation/audit records.

## Patch implementation note (2026-10-29)

The source patch adds the named public attachment, validation and reporting
entry points, source-data exports, regression tests, documentation and the
ADR. The standalone `gramm` dependency remains optional for the core library.
See `../how-to/validation-workflow.md` and the [verification record](../validation/workflow-2026-10-29/README.md).
Installing the patch exposed three defects, fixed in this repository: `methods`
is a reserved word and could not name a prototype argument; inner-candidate
rows broke on empty error cells; and a test compared a char to a string.

**Do not label milestone M6 complete.** Open release gates: scientific
synthetic-validation fixtures (Section 7.2), FA/GPFA parity beyond the small
synthetic checks, a fit-call counter around attach/report/load, legacy `peth`
and `plotEventDensity` array tests, cross-version serialization, and a
real-data run with an audited split registry.

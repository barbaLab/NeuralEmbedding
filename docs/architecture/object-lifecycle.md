# Object lifecycle and persistence

[Saving/loading recipe](../how-to/saving-and-loading.md) · [Component inventory](components.md)

`NeuralEmbedding` inherits from `handle` and `matlab.mixin.CustomDisplay`. Assigning an object to a second variable aliases mutable state; it is not a new biological observation or independent model. Functional `model` and inference outputs are value structs and are easier to archive independently.

## Construction and fitting

The [constructor](../../@NeuralEmbedding/NeuralEmbedding.m) calls `datareader.read`, stores raw count cells and raw time/IDs, maps canonical `fitOptions` into class controls, and calls `performPrePro`. It maintains raw `D_`, binned `P_`, display `S_`, latent `E_`, and `Models_` slots for named areas plus the all-neuron view. Those arrays are private but are exposed through selected dependent properties. Despite a “Transient stores” comment, `P_`, `S_` and `E_` are not declared MATLAB `Transient` properties.

`findEmbedding('PCA'|'FA'|'GPFA')` fits each selected area through `embedding.fit`, records training trial IDs and infers selected trials. `Reproject=true` fits a contiguous selected interval then infers the full binned trial. `SmoothPCA` is an alias for PCA, not a separate statistical model. Quantitative post-smoothing is rejected.

`findEmbedding(method,true)` uses a saved compatible model for inference and checks bin width. `W`/`Winv` are convenience loading views; a GPFA loading transpose is not its posterior inference operator. `Model` is the complete model authority.

`attachModel` and `NeuralEmbedding.fromSessionFit` adopt a complete schema-2 full-data fit produced elsewhere (for example `record.models.(METHOD).model`) without fitting. They verify method, convergence, unit order, bin width and recorded training trials, then re-run `embedding.infer` on the object's counts and update one area slot only if that succeeds. Each attached slot keeps a provenance record (`ModelProvenance`); an unknown source hash stays `unknown`. [ADR-0003](../decisions/ADR-0003-model-attachment-and-validation-state.md) records the decision.

`validateNE` accepts a session object/array and returns a run without changing
the source handles. `extract.fromNE` reads their raw counts, time and identities;
workers receive standalone values. `attachRun` explicitly appends compatible CV
history after collection-wide population checks. The scalar `validateEmbedding`
facade delegates to the same area backend and retains its existing selected-area
contract. Neither validation API replaces `Model`. `reporting.*` reads frozen
records and never fits. See the [current pipeline](session-arrays.md).

New pipeline CV/final-fit records carry count/time population hashes. Attachment
checks those hashes and ordered identities; an incompatible sampled/cropped run
requires reconstruction from saved analysis sessions. Earlier models lacking
fingerprints retain their original import checks. Source group labels and audited
registry analysis-group labels are preserved separately.

## Mutation and cache caution

Masks select areas, conditions and time; adaptation recomputes frozen-model inference for the current selection. `performPrePro` and a changed time mask clear model/embedding/loading caches before rebinning and mark existing `MetricResults` and validation-history entries `stale` (with `valid=false` and a `staleReason`) instead of deleting them. Attaching or refitting a model marks only the metric results of that area stale. Stale entries remain available as history and must not be mistaken for current-selection outputs. Other directly writable properties are not all covered: refit and recompute after changing analysis settings, and do not assume every setter invalidates every dependent result.

`metricInput` requires exactly one selected area and a schema-2 fitted model. `computeMetrics` appends/replaces a full result by `CacheKey`; it does not reduce the result to legacy `M` fields. Fit convergence still needs review before quantitative interpretation.

## Save and restoration

The class `saveobj` returns the object; `loadobj` performs no refitting or preprocessing. Complete models, data and caches are serialized by MATLAB. The audit verifies a cell collection of fitted objects and functional model records round-trip under the installed R2024b environment, plus post-load projection and metric calculation. See the [verification record](../history/documentation-status.md).

This does not guarantee cross-release compatibility, every collection shape, visualization behavior, or restoration without the class/package code on the MATLAB path. A model schema mismatch requires explicit migration/refitting. Legacy loading-only models lack the parameters required by current inference. Archive the code snapshot, MATLAB/toolbox versions, raw/analysis data identity and configuration with any long-lived MAT object.

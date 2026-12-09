# Work with counts, models and metrics

[First tutorial](../tutorials/first-embedding.md) · [API map](../reference/api-overview.md)

## Choose an interface

For one recording or a collection, start with the
[session-array workflow](validation-workflow.md): one object per session,
`validateNE` for explicit validation, and optional frozen-result attachment.
The lower-level interfaces below remain available for numerical experiments;
they use the same headless computation rather than a second implementation.

Use functional `embedding.fit`/`infer` for explicit quantitative records. Use the class for selection, cached area-specific models and visualization. Both use canonical count readers and fit options. The functional fitter does not rebin; a class constructor can sum input samples into a wider integer-multiple bin width.

For a runnable starting point, continue from the tutorial's `result`:

```matlab
data = result.data;
p = embedding.options(struct('dimension',2, ...
    'binWidthMs',data.sampleWidthMs,'unitIds',data.unitIds));
[model,states] = embedding.fit(data.counts,'PCA',p);
assert(model.fitDiagnostics.converged);
```

For new data, first establish raw count units, physical time, unit matching, trial population and dependence groups. Do not pass smoothed rates or already square-rooted counts to this API. FA/GPFA need unsmoothed counts and a positive rank below the retained unit count. Reject or explicitly classify nonconverged fits before using downstream metrics.

## Held-out neural validation

The [example](../../examples/embedding_workflow.m) gives an executed PCA nested-CV call. Adapt its group IDs to acquisition-derived dependence, not arbitrary row numbers. Flat cross-validation on all trials (`crossValidate` with `design = "flat"`) tunes a final descriptive model; only the outer folds of the nested design estimate held-out performance. Fix bin width, smoothing and candidate grid prospectively, or nest their selection too. Do not tune them on outer scores.

## Convert to a metric input

Use `ne.metricInput(metadata)` for one selected object/area, or `metrics.fromEmbedding(model,states,counts,timeSeconds,metadata)` for functional records. Both use frozen inference and explicit coordinate metadata. Required biological/trial metadata are listed in [data contracts](../reference/data-formats.md); do not fabricate them to pass validation.

Inspect available metrics and resolved defaults at runtime:

```matlab
entries = metrics.registry();
entry = metrics.registry('trajectoryLength');
disp(entry.defaultOptions);
```

The dispatcher takes a canonical input, name and options struct or name/value arguments. Review `status`, `valid`, warnings, support and counts before `value`. `unsupported`, `notImplemented`, `insufficientData`, `partial` and `numericalFailure` are meaningful outcomes; do not coerce them to zero. `valid=true` is not scientific sign-off.

## Sampling and comparison

`metrics.matchedSampling` and `subspaceStability` provide resampling/refitting workflows; consult their source help and [existing contracts](../metrics/README.md). Subspace comparison needs genuinely matched units and compatible observation coordinates. Changing unit subsets generally requires refitting. Repeated draws measure sensitivity within available animals; they do not increase biological N.

Observation-space `taskReliability` uses audited views and a shared split registry via [task_reliability_workflow](../../examples/task_reliability_workflow.m). That example is available but not executed in the first tutorial; its behavior is covered selectively by the NeuralDynamics tests in this audit.

## Restore a functional fit in an object

To avoid refitting solely for visualizations, use `NeuralEmbedding.fromSessionFit` with the complete original session and the full-data model. See [validation workflow](validation-workflow.md) for the supported area/identity requirements, history retrieval and `gramm` figures. The attachment can verify matching IDs and bin times but cannot prove an absent raw-data checksum.

## Plot latent dimensions

`plot3` shows the first three dimensions. `plotDims` draws every pair of chosen
dimensions as a lower-triangular grid of 2-D panels, up to the fitted rank and
independent of `NumPC`:

```matlab
ne.aMask = "RFA";
figs = ne.plotDims('Dims', 1:4, 'MaxTrials', 40, 'ColorBy', "time", 'Event', "GraspStarted");
figs = ne.plotDims('ColorBy', "condition");   % gramm facets if gramm is on the path
```

Trials closest to the median trajectory over the chosen dimensions are drawn
(selection order when trial time grids differ); means need a shared time grid.
The figure shows the stored embedding only. Separately fitted sessions have
their own latent coordinates, so compare sessions through one frozen model, not
side by side. Added 2026-12-01; not yet executed.

Before interpreting any trajectory, check the fit: `ne.fitQuality('Plot', true)`
or the [fit-quality how-to](fit-quality.md).

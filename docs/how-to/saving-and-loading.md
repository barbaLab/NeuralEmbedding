# Save and restore an analysis

[Object lifecycle](../architecture/object-lifecycle.md) · [First tutorial](../tutorials/first-embedding.md)

## Complete functional model

Continue from the tutorial. `tempname` chooses a fresh file rather than replacing a previous result.

```matlab
model = result.model;
D = result.data.counts;
ids = result.data.unitIds;
modelFile = [tempname '.mat'];
save(modelFile,'model','D','ids','-v7.3');
saved = load(modelFile,'model','D','ids');
restoredStates = embedding.infer(saved.model,saved.D,[],saved.ids);
assert(isequaln(restoredStates.latent,result.latent.latent));
```

The audit verifies this behavior on PCA. The model holds learned preprocessing, retained-unit mask/IDs and complete parameters. `prediction` is in transformed-count units with training centering/scaling undone; it is not automatically a firing rate. Schema-2 compatibility and identical unit order are required.

## Object collections

Continue after computing the tutorial's `lengthResult`:

```matlab
objects = {ne,ne};
objectFile = [tempname '.mat'];
save(objectFile,'objects','-v7.3');
savedObjects = load(objectFile,'objects');
restored = savedObjects.objects{1};
assert(isequaln(restored.E,ne.E));
assert(strcmp(restored.Model{1}.fitTimeUTC,ne.Model{1}.fitTimeUTC));
restored.findEmbedding('PCA',true);
again = restored.computeMetrics('trajectoryLength');
assert(isequaln(again.value,lengthResult.value));
```

This is an intentionally tiny collection containing the same handle twice, not two independent fitted populations. Restoration retains data, complete models, latent caches and `MetricResults`; no fit is triggered by `loadobj`. Post-load frozen projection and metric calculation were executed in the audit. Plotting, event interactions, arbitrary heterogeneous object arrays and cross-MATLAB-version restoration were not tested here.

## Export numerical results

```matlab
exportDirectory = tempname;
manifest = metrics.export({lengthResult},exportDirectory);
```

The exporter writes `results.mat`, `summary.csv`, per-level CSV tables, configuration JSON and `manifest.json`. An existing nonempty directory raises `metrics:LockedOutput`. JSON nonfinite values become `null`; retain status/reasons when importing. These are numerical result artifacts, not a full reconstruction archive.

For long-term use also freeze source (including needed custom adapters), input IDs/checksums, configuration, seeds/splits, MATLAB/toolbox versions, method definitions and diagnostics. The [run policy](../project/documentation-maintenance.md) defines the Level C gap. Older loading-only fits must be refitted; do not claim they have been upgraded merely because MATLAB loads them.

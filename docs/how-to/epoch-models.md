# Fit an epoch and infer a complete held-out trial

This workflow is exploratory. Trial CV validates within-session neural prediction; animals remain the biological replicates. New cross-epoch measurements do not change the R03 endpoint hierarchy. See the [method contract](../methods/epoch-models.md), [decision](../decisions/ADR-0002-epoch-models.md) and [run schema](../reference/epoch-runs.md).

## Input

Supply normalized sessions with `animal`, `session`, `counts` (one units-by-bins matrix per trial), a common regular `time` vector in seconds, `trialManifest`, `unitManifest`, and `events`. Each `events{k}` is a scalar struct with event times on that trial's time axis, such as `grasp`, `reachOnset`, `contact` and `retraction`. Missing event values are NaN. Event names are case-sensitive; custom reference fields work without algorithm changes.

The trial manifest maps each selected observation to its `source_index`. It retains physical trial IDs, overlap groups, outcomes, actual acquisition order and provenance. Unit `source_row` values must be unique global row positions in the supplied common tensor. This differs from native-area payloads where source rows can start at one separately in each area. PM is the existing RFA alias; original spelling remains in `area_alias`. QC-eligible units are retained without count matching in the primary configuration. Constant or otherwise ineligible fitting channels can still be removed by the established training-only model filter; inspect `unitMask` and the effective-unit diagnostics.

ALLneurons requires both areas and verified simultaneous trial observations. A missing area does not prevent its available counterpart from being analyzed; the unavailable combination is saved with a reason. No padding or row-position pairing across separate recordings is performed.

## Run all three contexts

```matlab
cfg = execution.options(struct(), "epoch");
cfg.methods = "PCA"; % Also accepts "FA" and "GPFA"; inspect numerical diagnostics.
cfg.populations = ["PM", "S1", "ALLneurons"];
cfg.cv.OutcomeFallback = 'grouped'; % Explicit choice for rare-outcome sessions.
run = execution.runEpochs(sessions, newOutputDirectory, cfg);
```

Defaults fit full trial, grasp-centred movement-associated activity `[-0.25,0.25)` s, and pre-reach activity `[-0.5,0)` s relative to reach onset. These are candidate windows, not claims about isolated movement execution or preparation. Inspect contact/retraction/reach event annotations alongside grasp. Full inference and all three evaluation epochs are independent of the fitting context.

```matlab
cfg.fitEpochs = struct('name', 'movement', ...
    'referenceEvent', 'grasp', 'windowSec', [-.25 .25]);
cfg.inferenceEpoch = struct('name', 'fullTrial', 'referenceEvent', '', 'windowSec', []);
cfg.metricEpochs = [struct('name', 'preReach', 'referenceEvent', 'reachOnset', ...
    'windowSec', [-.5 0]), cfg.fitEpochs];
```

Change `fitEpochs` to the pre-reach descriptor to obtain the reverse cross-epoch comparison. Exact held-out identities and split-reuse hashes show whether two contexts used the same evaluation trials. Missing fitting windows are excluded with reasons by default; `missingWindow='error'` rejects the combination. Inference/metric coverage failure is reported explicitly. Different eligible sets need not have matching partitions and must not be compared as paired observations without checking IDs.

## Alternative validation and sensitivity configurations

```matlab
cfg.condition = 'Success'; % Or 'Failure'; separate within-condition CV.
cfg.cv.Mode = 'chronological'; % Requires actual verified acquisition order.
plans = execution.epochSensitivityConfigs(execution.options(struct(), "epoch"), 1:8);
for ii = 1:numel(plans)
    execution.runEpochs(sessions, fullfile(newSensitivityRoot, plans(ii).name), plans(ii).config);
end
```

Sensitivity plans include 300, 500 and 800 ms grasp-centred windows and full trial, plus separate repeated equal-count controls. Exact selected units and seeds are retained. Use a common optimization policy for short/full GPFA comparisons. Do not choose a primary window from the strongest lesion difference.

## Private R03 entry points

Use the ignored `custom/run_R03_PCA_epochs.m` callable PCA-only entry point with
audited sessions, a new output directory and explicit epoch options. The redundant
interactive `run_R03_PCA_timing_masks.m` wrapper was archived outside the checkout.
`run_R03_neuraldynamics` also dispatches epoch configurations to this general
workflow. Run `setupNeuralEmbedding` to expose private helpers. See the
[R03 workstation guide](r03-workstation.md) for the active entry points.

`r03EpochSessions(NE_, eventTable)` adapts complete stored coverage without unit/trial count matching. The optional event table uses `animal`, `session`, `source_index`, `grasp`, `reachOnset`, `contact`, `retraction`, all in the stored trial-relative seconds. Without it, the historical grasp alignment supplies zero and unavailable other events remain NaN. Original identity and synchrony are not invented. The 28 October owner non-overlap assumption is recorded; it does not verify chronology or synchrony. `cfg.cv.AllowProvisional=true` permits explicitly provisional area-specific diagnostics on legacy data, never silently validated mixed-outcome claims or unverified pooled fits.

The inspected historical first session had no saved event annotations. A real-data pre-reach comparison therefore requires an authoritative event source. Historical files and outputs remain unchanged.

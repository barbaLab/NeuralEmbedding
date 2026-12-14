# Fit an epoch and infer a complete held-out trial

This workflow is exploratory. Trial CV validates within-session neural prediction; animals remain the biological replicates. New cross-epoch measurements do not change a study's prespecified endpoint hierarchy. See the [method contract](../methods/epoch-models.md), [decision](../decisions/ADR-0002-epoch-models.md) and [run schema](../reference/epoch-runs.md).

## Input

Supply normalized sessions with `animal`, `session`, `counts` (one units-by-bins matrix per trial), a common regular `time` vector in seconds, `trialManifest`, `unitManifest`, and `events`. Each `events{k}` is a scalar struct with event times on that trial's time axis, such as `grasp`, `reachOnset`, `contact` and `retraction`. Missing event values are NaN. Event names are case-sensitive; custom reference fields work without algorithm changes.

The trial manifest maps each selected observation to its `source_index`. It retains physical trial IDs, overlap groups, outcomes, actual acquisition order and provenance. Unit `source_row` values must be unique global row positions in the supplied common tensor. This differs from native-area payloads where source rows can start at one separately in each area. Any area label is accepted; labels are trimmed and upper-cased, and `area_alias` keeps the original spelling. If a study spells one area two ways, merge them in the study adapter before building the manifest. QC-eligible units are retained without count matching in the primary configuration. Constant or otherwise ineligible fitting channels can still be removed by the established training-only model filter; inspect `unitMask` and the effective-unit diagnostics.

A population is an area label, `"all"` (every area pooled) or `struct('name', N, 'areas', A)` for a named union. A population of two or more areas requires QC units in each area and verified simultaneous trial observations. A missing area does not prevent its available counterpart from being analyzed; the unavailable combination is saved with a reason. No padding or row-position pairing across separate recordings is performed.

## Run all three contexts

```matlab
cfg = execution.options(struct(), "epoch");
cfg.methods = "PCA"; % Also accepts "FA" and "GPFA"; inspect numerical diagnostics.
cfg.populations = "auto"; % Default: each area with QC units, then "all". Or e.g. ["S1", "all"].
cfg.cv.OutcomeFallback = 'grouped'; % Explicit choice for rare-outcome sessions.
run = validateNE(sessions, execution.config(struct('engine', "epochs", ...
    'engineOptions', cfg)), newOutputDirectory);
```

Each job (one session, population and fitting epoch) writes one `"epoch"` record;
`run.results{s,k}{1}.payload` is the combination result and `run.jobs` lists the jobs
in order. Set `execution.Resume=true` in the configuration to continue an interrupted
run in the same directory.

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
    validateNE(sessions, execution.config(struct('engine', "epochs", ...
        'engineOptions', plans(ii).config)), fullfile(newSensitivityRoot, plans(ii).name));
end
```

Sensitivity plans include 300, 500 and 800 ms grasp-centred windows and full trial, plus separate repeated equal-count controls. Exact selected units and seeds are retained. Use a common optimization policy for short/full GPFA comparisons. Do not choose a primary window from the strongest group difference.

## Historical data without event annotations

Objects saved before event annotations were recorded carry only their alignment event. Build sessions from them with a study adapter that keeps complete stored coverage, without unit/trial count matching, and merges an authoritative event table keyed by `animal`, `session` and `source_index`, with event times in the stored trial-relative seconds. Without one, only the alignment event is known and other events remain NaN; original identity and synchrony are not invented. A recorded non-overlap assumption does not verify chronology or synchrony. `cfg.cv.AllowProvisional=true` permits explicitly provisional area-specific diagnostics on such data, never silently validated mixed-outcome claims or unverified pooled fits. A pre-event comparison requires an authoritative event source.

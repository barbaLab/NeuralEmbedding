# Provenance and observation-space task structure

This increment implements P0.1–P0.3 and P1.1/P1.3 of the R03 NeuralDynamics v1 specification. It does not complete numerical rescue, frozen transfer, residual cross-area prediction, CCA or animal-level inference. Successful software tests do not release those scientific gates.

## Contracts and compatibility

Existing count orientation remains **units × bins**, in trial cells. Numeric inputs remain units × bins × trials. Existing trajectory metrics retain bins × dimensions. No old public signature or default split/scoring behavior changes. The `"cv"` section of `embedding.options` adds optional `splitRegistry` and `trialIds` (named `trialKeys` before 2026-12-04). Supplied registries replace both outer and inner split generation; flat cross-validation on all trials uses its separate full-training selection plan. Registry-backed outputs explicitly carry provenance status and registry hash.

`datareader.trialManifest(table)` retains the entire supplied source population. Selection uses `selected_for_neural`, with exact `source_index` and reasons. A `sample_id` distinguishes windows; all windows sharing a physical `original_trial_id` or overlap group are unioned before splitting. Duplicate area source keys, contradictory outcomes for one physical trial, duplicate tensor indices and evidenced crossing windows are rejected. Missing provenance is `unknown`; true flags require evidence. NoAttempt rows may be retained in the source manifest but cannot be selected for grasp-aligned tensors. Source adapters own outcome-label interpretation.

`datareader.unitManifest(table)` preserves native area aliases, source rows, IDs, tracking evidence and QC exclusions. RFA and PM canonicalize to RFA. An **UNKNOWN** area is permitted only for an explicitly QC-excluded source row with a recorded reason; it is retained for audit and never enters an area/joint view. This extends the source manifest to represent incomplete metadata without inventing an RFA/S1 assignment. Unit matching by row is supported only through the owner's documented validated identity statement; missing channel/cluster details remain missing.

`datareader.ensembleViews(rfa,s1,T,options)` pairs **manifest source keys**, sorts common physical sample keys and checks event/bin correspondence. Missing area trials are reported and never filled. Directly comparable RFA, S1 and RFA_S1_JOINT use the common population. Maximal-coverage single-area outputs are separately labelled. Unknown physical identity/overlap/simultaneity blocks validated joint use. Explicitly requested provisional diagnostics remain provisional. A joint scoring fold with no training-variable units in either area returns NA and a reason.

## Split and support policy

`embedding.splitRegistry(T,options)` uses deterministic canonical keys and a local random stream. It greedily balances group-level outcome histograms and group counts while retaining the natural mixture. It does not trim trials or require both labels in a fold. Saved outcome order is never used as chronology. Chronological mode requires verified acquisition indices and overlap/identity evidence.

Requested K is reduced only for independent-group support, with an exported reason. An unsupported inner plan stays unsupported. Every inner training/test group is contained in outer training. `registryFolds` checks registry integrity, complete key populations and group containment; trial metadata must agree with the shared registry. Exported `folds.csv` contains levels, parent outer folds, keys, roles, outcomes and seeds. Actual independent groups, trial counts and class composition are archived with each estimate.

Development defaults are **2 training groups, 1 test group and 1 group in each independent training half**. These are the smallest useful computational checks, not adequate biological replication or a locked class-support policy. They are explicit in the private configuration and public options. Increase and assess their sensitivity before a scientific release. Count controls use the smaller QC-eligible native-area count, without an arbitrary trial cap; repetition count and seeds are explicit. There is no global cross-session count matching and no automatic outcome balancing.

## Metric definitions

`metrics.taskReliability(view,registry,options)` fits observation-space templates independently of latent models. Default targets are unsmoothed square-root counts. Raw counts and training-only unit-SD or area-RMS normalization are explicit sensitivities. Exact constants are identified before computing inverse scales to avoid floating-point variance artifacts.

- **event_template_gain:** held-out event-template SSE and constant-training-mean SSE are summed across folds before computing `1 - SSE_task/SSE_constant`. Tiny/zero denominators yield NA/reasons.
- **crossfit_task_signal_energy:** independent training-group halves produce two templates. The same fixed temporal centering operator is applied separately to each; their elementwise product is averaged across active units/bins, then equally across outer folds. The independent half means avoid subtracting a shared noisy reference. Negative values are retained. Raw unnormalized energy has the independent zero-mean noise interpretation; fitted-normalization variants are sensitivity estimands and need not preserve unbiasedness.
- **task_trajectory_repeatability:** equal-held-out-trial mean of temporal cosine between each test trial and a training-derived template. Test-trajectory norms define a descriptive shape statistic; it is not a prediction R2 or a rate-independent mechanistic measurement.

NATURAL_ATTEMPTED retains all eligible observed trials. WITHIN_SUCCESS and WITHIN_FAILURE use supported condition-specific training/test subsets and otherwise return NA/reasons. `byOutcome` additionally pools the **same natural-population predictions** by outcome, without refitting. These two summaries are distinct. No standardized common-support or outcome/phase transfer is silently substituted.

Per-fold, per-trial, per-time, per-unit, per-area and training-half records are archived. Marginal SSE contributions reconcile exactly. Unit weights, training variances, offsets, effective unit IDs, support, normalization and hashes remain available. No bins, trials, folds or sessions are used as independent animal replicates.

`metrics.ensembleControl` supports natural, repeated equal-count-per-area and trainingAreaBalance views. Equal-count selection uses identifiers and a local RNG, not evaluation activity. Area balance weights each training block by inverse square root of its summed active-unit variance. Both native and weighted area variance fractions, active counts and target SSEs are exported. Selected native-area controls share the joint population and registry. A joint gain is not evidence of cross-area coupling.

`metrics.eventShift` applies one uniform circular offset to all units of each dependence group. It preserves simultaneous population structure and breaks event locking. This is not a cross-area residual trial-pair shuffle. The latter belongs to P2.2.

## Usage and outputs

Generic usage is shown in `examples/task_reliability_workflow.m`. The existing metric dispatcher supports `metrics.evaluate(metrics.fromEnsemble(view),'taskReliability',options)` with `SplitRegistry` and `TaskOptions`. A fitted full-data embedding is never needed. When using registry-backed latent CV, pass native compound unit IDs in `fitOptions.unitIds` explicitly.

Private R03 entry point:

```matlab
setupNeuralEmbedding;
cfg = r03DynamicsConfig();          % audit_only; no neural score fitting
run = run_R03_neuraldynamics('NEW_OUTPUT_DIRECTORY', cfg);
% Or supply normalized sessions with authoritative trial/unit manifests:
cfg.Profile = 'validation_smoke';
run = run_R03_neuraldynamics('ANOTHER_NEW_DIRECTORY', cfg, sessions);
```

`custom/` remains ignored by Git. The new R03 adapter normalizes each saved object independently so metadata availability can be audited before longitudinal matching. It retains all stored trials rather than reproducing legacy count matching. Source-file identity/digest, resolved inputs, source snapshot, configuration, runtime/hardware, keyed job records and SHA-256 completion markers are preserved in a **new** release directory. A changed code/input/config hash requires a different release; corrupt completed artifacts are rejected. Summary CSV regeneration reads completed records rather than refitting. Each result CSV links invariant metadata through input/config/code/run hashes and the shared split hash.

Profiles currently implemented: `audit_only`, `validation_smoke` and all-supplied-session `task_structure`. `r03_full`, numerical rescue, transfer and the later scientific modules are deliberately unavailable in this increment. `AllowProvisional=true` explicitly enables technical diagnostics on unverified legacy groups; it cannot turn their status into validated or authorize biological contrasts. `EventShifts=0` in the development audit default does not claim a completed real-data negative-control analysis.

## Remaining scientific gates

The historical objects lack original acquisition trial IDs, absolute event timing and verified nonoverlap groups. K15 also has unassigned native-area rows (8 Pre, 2 in each Post session); the manifest preserves/excludes these without filling labels from another session. A source trial/event mapping is required for validated R03 CV and simultaneity. Longitudinal unit availability and independent QC must be reviewed before transfer. P0.4 regularized masked prediction and GPFA fit rescue remain outstanding. Observational task-template measurements cannot establish degradation of a dynamical mechanism, outcome independence, coupling or causation.

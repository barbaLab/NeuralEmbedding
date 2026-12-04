# Scientific validation and unresolved gates

[Questions](../science/questions.md) · [Verification](test-strategy.md)

The software has meaningful synthetic verification and controls. It is not globally scientifically validated. Each release/claim must state the data population, estimand and operating regime for which evidence applies. The following matrix distinguishes observed safeguards from requirements still needing study-specific evidence.

| Concern | Observed safeguard/evidence | Remaining gate / falsification check |
|---|---|---|
| Count/time/unit contracts | Strict readers, explicit orientation, saved masks and IDs | Acquisition identity, tracking/QC and exclusions are external evidence; generated IDs are insufficient |
| Leakage and dependencies | Training-only preprocessing; masked prediction; whole-group/registry splits; synthetic corruption/containment tests | Recover physical trial/nonoverlap/synchrony evidence; hold out animals for cross-animal claims |
| Convergence and numerical validity | Restart/likelihood records, positive noise checks, failed candidate exclusion and typed statuses | Sensitivity to ranks, seeds, iterations, conditioning, noise floors and influential units; report all failed candidates/folds |
| Dimensionality | Explicit rank grids; smallest-rank tie rule; PR target separation | Failure-driven low-rank selection, unequal sample size and limited identifiability; no universal healthy direction |
| Normalization/alignment | Declared coordinate transforms, raw/radius variants, common-grid and unit-matching requirements | Compare scientifically defensible scale/alignment choices; normalized stability can mask raw change |
| Sampling | Original/group identity, count controls and refitting workflows | Trial/unit matching sensitivity and animal influence; draws/bins/units are not additional biological replicates |
| Task structure | Observation-space comparator, training-only templates, independent-half energy, negative estimates retained | Event jitter, outcome mixture, rate/noise and unit-count explanations; real negative controls need their own run records |
| Cross-area organization | Keyed common views and explicit provenance gates | Simultaneity and pairing evidence, residual/task baselines and held-out cross-area tests; concatenation alone is not coupling |
| Reproducibility | Seeds, hashes, model records, export locks and atomic job integrity | Environment lock/release, full custom dependencies, independent reproduction and long-term archive |
| Biological interpretation | No animal-level P values from the metric dispatcher | Direct incremental comparison against anatomy/local activity; estimates and uncertainty; causal evidence separate |

## R03-specific status

The current [task-structure contract](../task_structure.md) records missing acquisition trial IDs/absolute event/nonoverlap provenance in legacy objects and unassigned native-area rows in one animal. Strict validated scoring is blocked where evidence is unknown; explicit provisional diagnostics remain provisional. This audit did not reacquire data, revise those gates, fit behavioural models or promote an earlier smoke run to a scientific result.

The earlier [implementation map](../history/neuraldynamics_implementation_map.md) contains pre-implementation intentions and is not the final capability list. Current source/task documentation excludes numerical rescue, frozen transfer, residual cross-area prediction, active CCA and full animal-level inference. An unresolved GPFA/masked-prediction robustness issue is a scientific-method work item, not a documentation typo.

## Release criterion

For a publication-critical use, name the primary question/contrast, replicate and dependence structure, target trial population, chosen method version, uncertainty and multiplicity policy. Freeze code/data/configuration/diagnostics/numerical outputs and reproduce independently where feasible. Seek controls that can weaken the interpretation and report null/discordant results. Check the target journal's current reporting/data/code requirements at submission; this documentation pass is not a manuscript-compliance certification.

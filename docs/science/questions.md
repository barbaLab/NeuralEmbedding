# Scientific questions and evidence register

[Vision](vision.md) · [Methods](../methods/index.md)

These stable IDs organize future work. They are **proposed** questions, formulated during the 2026-10-27 audit; they are not retrospective prespecification of existing study analyses. Owner for each: maintainer/scientific lead, to assign. No biological claim is marked validated or locked here.

| ID and question | Estimand, population and inference unit | Alternatives / falsification | Evidence and next gate |
|---|---|---|---|
| SQ-001: Do latent models predict unseen neural observations? | Held-out masked-neuron MSE and baseline-relative R² within a session; whole dependence groups held out | Apparent skill from leakage, event template, rate differences or excluding failed high ranks; reject an advantage absent on held-out targets | [Count models](../methods/count-models.md), [nested CV](../methods/held-out-validation.md); synthetic corruption tests exist; audit support, failures and baselines before a dataset-specific claim |
| SQ-002: Which trajectory properties reflect task organization rather than arbitrary coordinates? | Prespecified geometry/temporal summaries in a fixed window/rank/population; animal for biological contrasts | Uniform gain, rotation, jitter, observation noise and unequal trial/unit counts; a metric can fail specificity while remaining numerically correct | [Metric inventory](../methods/index.md), [concepts](../explanation/scientific-concepts.md); require scaling/rotation/noise/rank controls and report discordant outcomes |
| SQ-003: How much event-related organization is measurable without latent fitting? | Pooled held-out task-template gain, independent-half energy and held-out temporal cosine in eligible attempted trials | Outcome mixture, event alignment, rates, unit count or area dominance; compare event shifts and explicit normalizations | [Task structure](../task_structure.md), [testNeuralDynamics](../../tests/testNeuralDynamics.m); acquire true trial/group/synchrony evidence before validated study scoring |
| SQ-004: Do neural measurements add behavioural information beyond anatomy and local activity? | Incremental predictive/associative information for continuous impairment; animals are replicates and held-out units | Anatomy, MFR/LvR, sampling, influential animals and binary grouping; falsified if incremental information is absent or unstable within uncertainty | Downstream study analysis, not an existing core API; define a few nested/comparative models and whole-animal validation before fitting |
| SQ-005: Can shared/inter-area organization be distinguished from common event drive? | Held-out cross-set association/prediction conditional on task structure, paired synchronized recordings | Shared task timing, pairing errors, concatenation and unit imbalance; joint-population gain alone is insufficient | [Multiset boundary](../methods/multiset-status.md); prospective method/paired-data contract and negative controls required before implementation |

## Traceability and claim status

| Record | Question | Implementation/evidence | Status and claim boundary |
|---|---|---|---|
| VERIFY-20261027 | SQ-001–003 | [Audit record and machine-readable evidence](../history/documentation-status.md) | Synthetic software verification only; not animal-level inference |
| Historical metric characterization | SQ-002 | [Existing implementation report](../metrics/IMPLEMENTATION.md), [historical record](../metrics/validation/verification_record.json) | Prior snapshot evidence; numerical/construct controls, not current biological validation |
| Application hypotheses | SQ-004–005 | Study charters and locked analysis records remain outside this repository | Proposed association/prediction questions; no causal mechanism claim authorized by this software |

For a result-bearing run, add a stable claim/run ID, method version, immutable input/code/config/output references, validation report and status. Include negative/null findings and supersession reasons. No result is promoted because it is statistically significant. See [maintenance and run policy](../project/documentation-maintenance.md).

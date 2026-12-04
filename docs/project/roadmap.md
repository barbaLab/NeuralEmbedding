# Scientific capability and documentation roadmap

[Vision](../science/vision.md) · [Scientific validation](../validation/scientific-validation.md)

Current integration milestone: [NE-SPEC-004](../specs/NE-SPEC-004.md) and
[ADR-0004](../decisions/ADR-0004-session-array-validation.md) implement the session-array
API, value-only workers, extension callback, explicit attachment and concise
reporting aliases. The next gate is the [supplied MATLAB verification](../validation/ne-pipeline-2026-11-05/README.md),
including existing suites, process parity and gramm exports. Source checks alone
do not close lifecycle, scientific-validation or performance gaps below.

This prioritized backlog is **proposed**, not a scheduled commitment or external issue submission. Owner roles are suggestions; named owners remain to be assigned. Priority P0 blocks the affected scientific claim, P1 is the next useful milestone, P2 is conditional future work. Move implementation work to the verified repository's issue tracker when the maintainer chooses to open issues; do not maintain a parallel task-status ledger here.

| ID / priority / kind | Missing capability or evidence and consequence | Sources / scientific need | Required evidence and next action |
|---|---|---|---|
| GAP-01 P0, data/validation | Physical trial identity, nonoverlap and synchronized event/bin evidence for legacy R03 input; validated CV/joint conclusions remain gated | [Manifests and task contract](../task_structure.md); SQ-001/003/005 | Acquisition/source mapping, reviewed exclusions and independent group membership; study owner/data steward to resolve before validated scoring |
| GAP-02 P0, numerical-method investigation | Masked prediction conditioning and GPFA candidate failure can alter score/rank interpretation | [predictionScore](../../+embedding/predictionScore.m), [predictHeldout](../../+embedding/predictHeldout.m), [fitPrepared](../../+embedding/+internal/fitPrepared.m); SQ-001 | Failed-candidate/animal/unit influence audit, conditioning diagnostics, prespecified budgets/regularization alternatives and reference parity; numerical lead reviews before any rescue policy |
| GAP-03 P1, reproducibility | Substantial uncommitted/untracked implementation; HEAD alone cannot reproduce the current system | [Snapshot evidence](../history/documentation-status.md), source manifests | Maintainer reviews existing changes, commits a coherent tested state when separately authorized, then freezes a reproducible release; this task does not commit/push |
| GAP-04 P1, documentation/release | No consolidated environment support matrix, root license/citation metadata or archived citable release identified | [Configuration](../reference/configuration.md); FAIR reuse | Establish authorship/vendor-license requirements, chosen license, supported environment and citation/release metadata; do not invent a license or DOI |
| GAP-05 P1, documentation automation | New Markdown/diagram/example checks are recorded locally but not yet integrated into CI | [Maintenance](documentation-maintenance.md), [CI](../../.github/workflows) | Add a lightweight docs check after maintainers choose tooling; prove failure on broken links/examples, preserve core/private boundaries |
| GAP-06 P1, construct validation | Metric operating regimes under noise/rate/jitter/rank/normalization/sample imbalance are incompletely qualified for application data | [Methods](../methods/index.md), [testMetricValidation](../../tests/testMetricValidation.m); SQ-002/003 | Prespecified controls, raw plus normalized effects, sensitivity/influence reports and independent method review; no universal “dynamics quality” score |
| GAP-07 P1, lifecycle reliability | Preprocessing, time-mask and model changes now mark retained metrics and CV history `stale` ([ADR-0003](../decisions/ADR-0003-model-attachment-and-validation-state.md), `testWorkflowIntegration`). Other writable controls and cross-version persistence remain unqualified | [Class lifecycle](../architecture/object-lifecycle.md) | Audit the remaining public setters for cache dependence and test cross-release restore before claiming lifecycle safety |
| GAP-08 P1, evidence packaging | Performance reports/fixtures partly live outside the repository; peak worker memory missing | [Benchmark plan](../performance/benchmarking.md), [benchmarks](../../benchmarks) | Bind public redacted workload/config/source/environment/raw timings and measured memory or explicit missingness; benchmark lead, no inferred speed claims |
| GAP-09 P2, method development | Frozen transfer and paired cross-area/residual organization not established by the current count API | [Multiset status](../methods/multiset-status.md); SQ-005 | Define pairing, estimand, train-only transforms, held-out controls and model capability contract before implementing CCA/MCCA or transfer |
| GAP-10 P2, study inference | Incremental behavioural information beyond anatomy/local activity remains a downstream question | [SQ-004](../science/questions.md) and study charter | Prespecified interpretable comparisons, whole-animal validation, uncertainty and leave-one-animal-out sensitivity; scientific/statistical lead |
| GAP-11 P2, performance research | GPU/cluster acceleration, approximate geometry or faster causal inference lacks representative validated demand | [Complexity](../performance/complexity.md) | Profile a real bottleneck, state accuracy/estimand constraints, compare matched workloads and document tradeoffs before adding complexity |

## Decision gates

The immediate deliverable is an understandable, executable documentation system with explicit limits. The next scientific milestone is a provenance-qualified, numerically defensible within-session/task measurement. If that gate fails, keep results provisional and investigate alternatives; do not select more favorable code versions. Cross-area and animal-level claims follow only after their own data/model gates.

Before publication, freeze the analysis chain and numerical/source-data tables, independently reproduce it, identify biological n and dependencies, and review target-journal reporting requirements. A full Level C release is not completed by writing this roadmap.

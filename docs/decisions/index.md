# Decisions

[Documentation home](../index.md) · [Maintenance](../project/documentation-maintenance.md)

## Rules

From [ADR-0009](ADR-0009-documentation-and-decision-log.md):

- An accepted ADR is not edited. Only its Status and "Superseded by" fields change.
- A change of mind, a correction of substance or an extension is a new ADR that
  names what it supersedes, in whole or in part.
- A Proposed ADR may be edited until it is accepted or rejected.
- Verification progress and test results go in `docs/validation/`, never in an ADR.
- A plan is not a decision; a plan that changes in a way that matters produces an ADR.

Header block of every record:

```
- Status: Proposed | Accepted | Rejected | Superseded by ADR-NNNN
- Date: YYYY-MM-DD
- Authority / Owner: who decided
- Supersedes: none | ADR-NNNN (in whole / in part: what)
- Superseded by: (only once it happens)
```

Body: Context, Decision, Alternatives, Consequences, Validation and reversal.
Create a record when a consequential method or architecture choice is made;
ordinary defects belong in commits and PRs.

## Records

| ID | Decision | Status | Date | Supersedes | Superseded by |
|---|---|---|---|---|---|
| [ADR-0001](ADR-0001-documentation-ownership.md) | One technical authority, linked scientific notebook | Superseded | 2026-10-27 | | ADR-0009 |
| [ADR-0002](ADR-0002-epoch-models.md) | Separate fitting, inference and metric epochs | Accepted (exploratory use) | 2026-10-29 | | |
| [ADR-0003](ADR-0003-model-attachment-and-validation-state.md) | Frozen model attachment, CV history and gramm reporting | Accepted | 2026-10-29 | | refined by ADR-0004; in part ADR-0010 |
| [ADR-0004](ADR-0004-session-array-validation.md) | Session arrays and value-only validation workers | Accepted | 2026-11-05 | refines ADR-0003 | in part ADR-0010 |
| [ADR-0005](ADR-0005-gpfa-backends.md) | Optional GPFA adapters within the count-model API | Accepted | 2026-11-12 | | in part ADR-0007, ADR-0008 |
| [ADR-0006](ADR-0006-fit-quality-and-cv-gating.md) | Fit quality separate from numerical acceptance; CV gating of analysed fits | Proposed | 2026-12-01 | | in part ADR-0008 |
| [ADR-0007](ADR-0007-gpfa-fixed-model-lifecycle.md) | One fixed-model lifecycle for every GPFA backend | Accepted | 2026-11-13 | in part ADR-0005 | in part ADR-0008 |
| [ADR-0008](ADR-0008-one-cv-engine-one-prediction-path.md) | One cross-validation engine and one masked-prediction path | Accepted | 2026-12-04 | in part ADR-0005, ADR-0006, ADR-0007 | |
| [ADR-0009](ADR-0009-documentation-and-decision-log.md) | Science in the repository, project management in the vault, immutable decisions | Accepted | 2026-12-09 | ADR-0001 | |
| [ADR-0010](ADR-0010-session-object-orchestrator.md) | The session object runs the pipeline and keeps its results | Accepted | 2026-12-09 | in part ADR-0003, ADR-0004 | |

ADR-0007 is dated before ADR-0006 because it was written on 2026-11-13 as an
amendment inside ADR-0005 and given its own number on 2026-12-09.

## Earlier rationale that is not an ADR

| Record | Scope |
|---|---|
| [Metric implementation decisions](../metrics/DECISIONS.md) | Coordinates, weighting, missingness, causal prefixes, sampling and disabled backends; preserved without an invented approval date or owner |
| [CCA/MCCA status](../methods/multiset-status.md) | Archived multiset implementations and validation requirements |
| Commit `595c3f2` (2026-10-13) | Canonical reader/options/class integration, archived APIs and private study configuration |
| [NeuralDynamics implementation map](../history/neuraldynamics_implementation_map.md) | Historical investigation; see the [current contract](../task_structure.md) for implemented profiles |
| [Rationalization plan](../history/rationalization-plan-2026-12-02.md) | Dated plan for Part A, B and C; the R1 + R2 amendment in it is recorded as ADR-0008 |

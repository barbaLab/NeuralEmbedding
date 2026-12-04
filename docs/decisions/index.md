# Decisions and historical rationale

[Documentation home](../index.md) · [Maintenance](../project/documentation-maintenance.md)

Accepted decisions have one authoritative version-controlled home. Obsidian indexes these records and holds exploratory alternatives; it must not maintain a competing accepted copy.

[ADR-0004](ADR-0004-session-array-validation.md) is the current accepted
session-array/coordinator decision: `extract.fromNE`, `validateNE`, explicit
`attachRun`, and pluggable headless backends. The implementation is a candidate
pending the [new MATLAB checks](../validation/ne-pipeline-2026-11-05/README.md).

| Record | Status / authority | Scope |
|---|---|---|
| [ADR-0001: documentation ownership](ADR-0001-documentation-ownership.md) | Accepted for this documentation system by the explicit user task, 2026-10-27 | Gradual Level C adoption, repository/Obsidian split and evidence labels |
| [Metric implementation decisions](../metrics/DECISIONS.md) | Existing recorded implementation rationale; preserved without inventing an ADR approval date/owner | Coordinates, weighting, missingness, causal prefixes, sampling and disabled backends |
| [CCA/MCCA status](../methods/multiset-status.md) | Existing deliberate scope boundary | Archived multiset implementations and validation requirements |
| Commit `595c3f2` | Git-recorded change and rationale, 2026-10-13 | Canonical reader/options/class integration, archived APIs and private study configuration |
| [NeuralDynamics implementation map](../history/neuraldynamics_implementation_map.md) | Historical investigation/proposal | Consult [current contract](../task_structure.md) for implemented profiles and final scope |

Do not retroactively call all existing technical choices “accepted ADRs.” Create a new record when a consequential choice is actually made: specify context, alternatives (including no change), evidence, decision, consequences, status/date/owner, validation/reversal conditions and supersession links. Maintain the old rationale when a decision is superseded. Ordinary defects belong in issues/PRs; a separate ADR is not required for every fix.

[ADR-0002: independent fitting, inference and metric epochs](ADR-0002-epoch-models.md) records the 29 October extension and scientific limitations.

[ADR-0003: frozen model attachment and validation reporting](ADR-0003-model-attachment-and-validation-state.md) records the API boundary implemented on 2026-10-29. Synthetic software checks pass in MATLAB R2024b ([verification](../validation/workflow-2026-10-29/README.md)); scientific validation on real data is outstanding.

[ADR-0006: fit quality separate from numerical acceptance; CV gating of analysed fits](ADR-0006-fit-quality-and-cv-gating.md) is **proposed** (2026-12-01). Implementation authored, not executed; see the [method page](../methods/fit-quality.md).

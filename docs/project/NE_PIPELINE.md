# NE-SPEC-004: Session-array workflow integration

Status: accepted scope, implemented candidate, MATLAB runtime verification pending.

Date: 2026-11-05. Supersedes NE-SPEC-003's separate interactive/cohort orchestration recommendation.

The current implementation authority is [ADR-0004](../decisions/ADR-0004-session-array-validation.md),
the [pipeline contract](../reference/ne-pipeline.md), source help and
[`execution.config`](../../+execution/config.m). The original NE-SPEC-003 remains
historical rationale for model attachment, lifecycle and gramm reporting.

The delivered public workflow is `extract.fromNE` → `validateNE` → frozen
`reporting.summarize/plot/export`, with optional explicit `attachRun` and
`NeuralEmbedding.fromSessionFit`. Both a scalar and an array use session/area value
jobs. No numerical algorithm is implemented inside the wrapper. Other projection
techniques can supply a named backend while keeping the same execution contract.

All MATLAB changes follow [MATLAB_STYLE_SPEC.md](MATLAB_STYLE_SPEC.md).
Documentation ownership, decisions and evidence follow
[SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md](SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md)
and [ADR-0001](../decisions/ADR-0001-documentation-ownership.md).

## Acceptance gates

| Capability | Implementation and required verification |
|---|---|
| Honest raw extraction | Known-answer binning, source IDs, variable trial lengths, window bounds, generated-ID flags and unchanged handles. |
| Generic orchestration | Scalar/array inputs, unrestricted session/phase labels, explicit selections, value-only payloads and a custom-backend fixture. |
| Reproducible execution | Reference CV parity, shared scalar-facade seed, serial/process parity, complete/failed jobs and immutable resume. |
| Safe handoff | Complete-collection preflight, reordered/altered/subset rejection, idempotent attachment, frozen model inference and object-array save/load. |
| Honest reports | Full candidate failures, negative scores, backend score definitions, source CSVs and gramm export without fitting. |
| Study compatibility | R03 adapters delegate selection/execution; source snapshots, configuration provenance and existing custom tests remain available. |

See the [verification record](../validation/ne-pipeline-2026-11-05/README.md) for
checks actually run and the supplied MATLAB runner. A code patch is not a new
validated R03 analysis; no locked numerical outputs or manuscript numbers change.

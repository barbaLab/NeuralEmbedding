# ADR-0001: one technical authority, linked scientific notebook

- Status: Superseded by [ADR-0009](ADR-0009-documentation-and-decision-log.md)
- Date: 2026-10-27

Decision authority: explicit project-owner task to establish this system. Ongoing maintainer: to assign. Related: [maintenance](../project/documentation-maintenance.md), [documentation status](../history/documentation-status.md), SSD-SPEC-001 v1.0.

## Context and alternatives

NeuralEmbedding has current code, older prose, historical validation records and local study-specific additions. Repository docs and an Obsidian workspace are both required. Full parallel copies would drift; repository-only documentation would omit the requested research notebook; notebook-only technical truth would lose version-coupled review.

## Decision and rationale

Keep current mission/methods/architecture/API guidance/performance evidence and accepted decisions in repository documentation and source. Keep exploratory ideas, personal investigations and research-planning notes in Obsidian, with links and short dated summaries. Adopt the supplied documentation specification at Level C gradually; report gaps rather than claim immediate full compliance. Use the existing detailed metric contracts instead of duplicating them into a second method tree.

## Consequences

Code and affected docs change together. New evidence must identify its tested code snapshot; a dirty working tree needs file hashes as well as HEAD. Existing notes and source files remain intact. Repository links stay relative/portable; Obsidian can use verified local links while new docs are uncommitted. No publication, push, refactor or scientific-method acceptance is implied by this documentation decision.

## Validation and reversal

Check navigation, examples, source references and evidence labels. Review ownership at the next maintainer handoff. If the storage arrangement changes, create a superseding ADR with migration/link handling; do not silently replace historical rationale. Supersedes: none.

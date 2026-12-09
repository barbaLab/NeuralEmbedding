# Maintain documentation, evidence and decisions

[Documentation home](../index.md) · [ADR-0009](../decisions/ADR-0009-documentation-and-decision-log.md)

This project adopts **SSD-SPEC-001 v1.0, Level C, gradually**, as requested in the 2026-10-27 documentation task. The [supplied specification](../specs/SCIENTIFIC_SOFTWARE_DEVELOPMENT_SPEC.md) is retained verbatim for provenance; its original “proposed repository standard” status is preserved. This guide records the scoped adoption. Completed documentation does not imply that all Level C software/release requirements are met.

The user guidance separates tutorials, task recipes, reference and explanation following [Diátaxis](https://diataxis.fr/). Scientific contracts, validation and decisions have their own linked sections. Release metadata, identification, accessible licensing and provenance are follow-up work informed by [FAIR4RS](https://www.nature.com/articles/s41597-022-01710-x); no FAIR compliance certification is claimed.

## One source of truth

| Information | Authoritative home | Update trigger |
|---|---|---|
| Mission, hypotheses/register and established methods | `docs/science/`, `docs/methods/`; existing detailed `docs/metrics/` and `docs/task_structure.md` | Changed scientific target, definition, scope or evidence |
| Architecture, data/lifecycle contracts | `docs/architecture/`, `docs/reference/` and source help | Changed components, ownership, schema, execution or persistence |
| Exact signatures/defaults | Source help and option factories | Interface or default change; examples/tests updated together |
| Measured performance | Reproducible benchmark artifacts and `docs/performance/` | Speed/scaling claim, backend/default change |
| Decisions | Repository `docs/decisions/`, immutable once accepted ([rules](../decisions/index.md#rules)) | Consequential method/architecture choice; a change is a new superseding record |
| Milestones, tasks, status and diary | Maintainer's Obsidian vault (task board is the only source of truth for task status) | Task started, reviewed or done; the repository roadmap holds scientific capability gaps, not tickets |
| Exploratory research notes | Obsidian vault research folder, until the idea becomes a method, contract or decision in the repository | New hypothesis, unresolved alternative or research note |
| Result-bearing run facts | Immutable run archive and machine-readable manifest | Every substantive computational result |

Obsidian holds project management and short dated summaries with links to repository files. It does not mirror method pages or ADRs, and the repository does not link to it. Repository docs use relative links and no user-specific paths. Update local vault links if the checkout moves; replace with version-specific remote links only after the relevant files are actually published. A docs folder is not automatically a GitHub Wiki.

## Definition of done for a change

1. State the user/scientific question, estimand and affected behavior. Identify whether the change affects API, numerical outputs, scientific interpretation, data contracts, architecture or performance.
2. Update the corresponding source help and documents in the same change. A numerical/metric change needs a method-version review and explicit downstream revalidation, even if its function signature is unchanged.
3. Update runnable examples and relevant tests. Use meaningful controls for the altered quantity; passing software tests is a separate gate from scientific validity.
4. Record a consequential decision in an ADR with alternatives/evidence/consequences/status/date/owner. An accepted ADR is not edited: a change is a new ADR that supersedes it, and test results go in `docs/validation/`.
5. Bind reported tests/results to code/config/input/environment/seeds/splits. Speed claims need matched workloads, numerical equivalence, raw timings and limitations.
6. Review links/diagrams and the Git diff. Preserve raw data and unrelated changes. Record exclusions, failed attempts and unresolved gaps.

### Review checklist for later contribution-template integration

- [ ] Scientific/user objective and scope are clear; question/issue IDs linked.
- [ ] API, data orientation/units, defaults, side effects and compatibility are accurate.
- [ ] Method meaning, normalization, grouping and leakage boundaries reviewed.
- [ ] Relevant tests, controls and diagnostics reported with exact scope.
- [ ] Architecture/ADR updated where consequential, or omission justified.
- [ ] Performance evidence supports any speed/scaling claim.
- [ ] Run/source/config/input identity and affected downstream outputs recorded.
- [ ] Examples, links, old-version status and claims remain consistent.

This pass leaves unrelated root contribution/CI policies intact. Integration of the checklist is a proposed follow-up.

## Minimum run record and publication gate

For a result-bearing scientific run, require: unique run ID/status (`exploratory`, `validated`, `locked`, `superseded` or `failed`), scientific question/method version, exact code snapshot, input/dataset IDs and generated hashes, resolved configuration/hash, seeds, environment, hardware, split membership if relevant, timestamps, output checksums, diagnostics/validation report and reconstruction command. Use null plus a reason for inapplicable fields; never hand-enter guessed hashes or procedural facts.

For a documentation-only verification run, source hash/HEAD/dirty-state manifest, runner, environment, exact assertions/test selection and machine-readable results are required; no biological claim ID is needed. The [audit record](../history/documentation-status.md) implements that scope. Existing library manifests are useful but are not yet guaranteed to satisfy every publication field; an analysis archive must close the gaps explicitly.

A locked publication package preserves code, inputs or authorized access instructions, custom dependencies, preprocessing/exclusions, models, diagnostics, output tables, figure source data and a clean reconstruction path. Check a fresh environment independently where feasible and document floating-point tolerances. Review scientific validity separately before locking.

## Review cadence

Review affected docs per change; review questions/evidence/contradictions at milestones; check installation/examples/compatibility/metadata at release; reproduce and sign off scientific claims before publication. Assign a documentation owner at the next handoff. No recurring automation or new process ceremony is installed by this guide.

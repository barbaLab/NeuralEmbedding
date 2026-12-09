# ADR-0009: Science in the repository, project management in the vault, immutable decisions

- Status: Accepted
- Date: 2026-12-09
- Authority: project owner's request of 2026-12-09
- Supersedes: [ADR-0001](ADR-0001-documentation-ownership.md)

## Context

ADR-0001 split documentation between the repository (technical truth) and an
Obsidian notebook (exploration and planning). Two problems followed.

- Accepted records kept changing. ADR-0003 gained a banner, ADR-0005 a
  correction and two amendments, ADR-0006 an update, and status lines carried
  verification progress ("awaiting MATLAB verification"). A reader could not tell
  what had been decided on a given date without reading git history.
- Planning lived in three places: the repository roadmap, the rationalization
  plan (which received an amendment), and vault notes. None of them showed
  which task was in progress.

## Decision

**Where things live**

| Content | Home |
|---|---|
| Scientific documentation: vision, questions, methods, contracts, validation records, decisions | Repository `docs/` |
| Project management: milestones, task board, status and diary, risks, handoff brief | Obsidian vault, `Science/NeuralEmbedding/` (the board is the only source of truth for task status) |
| Exploratory research notes that are not yet a method or a result | Vault `Research/` folder; when one becomes a method, contract or decision, it moves to the repository |

The repository does not link to the vault; the vault links to repository files.

**Decision records are immutable once accepted**

- An ADR has a header block: Status, Date, Authority or Owner, Supersedes,
  Superseded by. Status is one of Proposed, Accepted, Rejected, Superseded.
- After acceptance, only Status and "Superseded by" may change. A change of
  mind, a correction of substance or an extension is a new ADR that names what
  it supersedes, in whole or in part.
- A Proposed ADR may be edited until it is accepted or rejected.
- Verification progress, test results and run status never go in an ADR. They go
  in validation records (`docs/validation/`) and in the vault diary.
- Plans are not decisions. A plan in `docs/history/` is a dated record and is not
  amended; when a plan changes in a way that matters, the change is an ADR.
- `docs/decisions/index.md` lists every record with its status and supersession.

## Consequences

- The amendments in ADR-0005 and ADR-0006 were moved, unchanged in substance,
  to ADR-0007 and ADR-0008. Status lines of ADR-0001 to ADR-0006 were rewritten
  into the header block; their bodies are otherwise unchanged.
- The repository roadmap keeps the scientific capability gaps only; engineering
  milestones and tasks are on the vault board.
- `docs/metrics/DECISIONS.md` stays as preserved implementation rationale. It is
  not an ADR and is not renumbered.

## Reversal

Supersede this record with a new ADR. Do not edit it.

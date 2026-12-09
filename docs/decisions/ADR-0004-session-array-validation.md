# ADR-0004: Session arrays and value-only validation workers

- Status: Accepted
- Date: 2026-11-05
- Authority: project owner's explicit implementation request
- Supersedes: none (refines ADR-0003, see "Supersession")
- Superseded by: in part [ADR-0010](ADR-0010-session-object-orchestrator.md) (public entry points on the object, reporting names, `attachRun` appends result records)

Related: [pipeline contract](../reference/ne-pipeline.md), [architecture](../architecture/session-arrays.md), [verification](../validation/ne-pipeline-2026-11-05/README.md).

## Context and alternatives

One `NeuralEmbedding` handle per recording session already expresses the user's
interactive workspace. Cohort workers already operate on session/area structs.
Separate researcher-facing interactive and batch workflows make these compatible
representations harder to use and invite an unnecessary second fit for plotting.

Considered: retaining separate public workflows; sending mutable session handles
to workers; moving numerical algorithms into the class; promoting the existing
object-to-values boundary. The last option preserves the scheduler and numerical
engines while making the session collection the normal input.

## Decision

- Use `extract.fromNE`, `validateNE` and `attachRun` as concise public names.
- `validateNE` accepts one session or an array of session handles, extracts raw
  counts and metadata, applies explicit selections and calls the existing
  `execution.planJobs` / `runJobs` scheduler. It does not mutate the handles.
- Worker payloads contain value data only. Masks, existing learned parameters,
  display smoothing and unrelated object metadata never choose the cohort sample.
- `cfg.engine` names a headless callback. `execution.countModels` delegates to
  the existing PCA/FA/GPFA CV, selection and fitting implementations. Future
  projections can supply another callback without editing the coordinator or
  scheduler. Backend-specific options and score definitions stay with that backend.
- Preserve full outer/inner CV records separately from descriptive final fits.
  `attachRun` attaches validation explicitly after checking the entire collection.
  `fromSessionFit` restores a compatible descriptive fit without fitting.
- Keep `reporting.summarize`, `plot` and `export` as concise aliases for the
  existing report implementation. Existing longer entry points remain supported.
- Keep R03 interpretation and acquisition adapters in `custom/`. Generic phases
  and area names are unrestricted. The distinct task-structure/epoch workflows
  retain their existing estimands and are not merged into embedding validation.

## Consequences and scientific scope

Source counts, physical time and ordered identities are fingerprinted. A sampled
or cropped population cannot silently become whole-session object validation.
Registry analysis groups are retained separately from source group labels;
generated or supplied labels alone never establish acquisition independence.
Verified mode requires a validated registry, whose integrity and keyed population
are checked. The existing registry generator retains its own manifest contract.

Numerical algorithms, scores and resampling estimands are not redefined. New model
records add source identity. Compatibility is preserved at the existing scalar
facade and R03 runner signatures. Changed source hashes intentionally prevent
resuming pre-refactor runs in place. Use a new output directory for this revision.

Custom engines must return the documented neural-prediction envelope. Extending
the scheduler does not automatically add interactive model import, masked
prediction, metrics or scientific validity for a new technique. Those capabilities
need their own adapters and tests. External engine dependencies must be declared
in `engineFiles`; transitive dependencies cannot be inferred reliably.

No new biological result or R03 manuscript claim is established by this refactor.
Folds remain technical evaluations. Generalization to new animals and incremental
behavioural information require their own animal-wise analyses.

## Verification and reversal

Require extraction known answers, unchanged source handles, parity with the
existing numerical engine, scalar/array execution, serial/process parity,
resume/source locks, registry mapping, transactional attachment, negative source
identity tests, save/load and gramm exports. The new MATLAB tests are supplied;
they have not run in this delivery environment. Reject release if these checks
change the established numerical target or fail to preserve fitted-model identity.

## Supersession

Refines the orchestration/API recommendation in NE-SPEC-003 and ADR-0003. The
model, CV-history and reporting ownership established by ADR-0003 remains in force.
No earlier numerical verification record is evidence for these new interfaces.

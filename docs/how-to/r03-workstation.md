# R03 workstation entry points

Current private-script migration: 24 November 2026. Source reviewed; execution
validation remains assigned to the workstation. `custom/` stays ignored by Git;
the private driver and its index are supplied separately in the transfer packet.

## Software and GPFA validation

Edit repository/data paths and GPU ordinal in
`qualification/run_workstation_gpfa_validation.m`, then run the whole script in a
fresh MATLAB session. It uses the supported R2024a--R2026b installer policy and
the corrected-backend qualification, including accepted fits sharing one GPU.
Installation/qualification failure remains a failure. Use new output directories;
old validation artifacts and source snapshots remain historical evidence.

The other functions under `qualification/` are maintained components called by that
launcher. They are not duplicate legacy scripts and were retained.

## Study workflow

After workstation software qualification, open
`custom/run_R03_NE_workflow_latest.m`. Edit the existing required paths, cohort,
binning, rank/budgets, windows and declared measurement rationale. Run sections
in order, inspecting the identity/split audits and validation results before
explicitly acknowledging the existing review gate. Do not reuse old source-bound
checkpoints or select an endpoint from impairment associations.

The old categorical mGPLVM ban is removed. Optional final fits now use
`embedding.fitAcceptance`; section 5 recomputes that decision from the actual
model before geometry metrics or interactive-object attachment. A stored accepted
flag is insufficient. The metric fit audit records acceptance, criterion, policy
schema and rejection reason. Rejected models/trajectories remain diagnostic only.
Existing fit-record errors still block use even if numerical acceptance passes.

Other safeguards remain: original counts/identities, trusted unit matching,
natural trial counts, audited grouped whole-trial splits, no invented chronology
or synchrony, review/rationale gates, source/session/area checks, new result
directories outside code, frozen-model attachment, metric capability restrictions
and the separate event-epoch restriction to supported classical methods.

Acceptance does not establish a global optimum, latent-scale equivalence or
biological validity. Review floor activity, seeds/tolerances, representative
workload performance and metric stability. Keep failures/missingness across
animals visible. Animals remain the biological replicates; across-animal
prediction must hold out complete animals.

## Other retained study entry points

| Entry point | Distinct role |
|---|---|
| `custom/run_R03_neuraldynamics.m` | Provenance audit and observation-space task structure; explicit epoch dispatch |
| `custom/run_R03_PCA_epochs.m` | Callable PCA epoch workflow with audited sessions/events |
| `custom/buildNEobject_R03LesionStudy_revised.m` | Compatibility adapter for explicit NE/tank/session inputs and the generic validator |
| `custom/tests/testR03Study.m` | Private study regression suite, separate from core software checks |

Configuration and data adapters remain in `custom/`; the source/data/cohort
contracts are not replaced by the cleanup. The main private workflow itself
requires a separately reviewed workstation study run with real inputs.

## Retired launchers

| Archived script | Replacement |
|---|---|
| `custom/run_final_validation_installed.m` | `qualification/run_workstation_gpfa_validation.m` |
| `custom/run_R03_embedding_validation.m` | Main private workflow, or explicit builder API where its compatibility behavior is intended |
| `custom/run_R03_PCA_timing_masks.m` | `run_R03_PCA_epochs(sessions,newOutputDirectory,cfg)` |

Original private files were backed up with SHA-256 hashes outside the repository,
then removed only from the active `custom/` directory. No result, data, environment,
validation helper or historical run snapshot was deleted. The older
`.gpfa-dev/run_final_validation_313.m` was not present in the inspected checkout;
no action was taken against absent or uninspected files.

The workstation transfer includes an explicit retirement manifest and an update
script. It first checks payload/current-file identities, backs up replaced and
retired files outside the repository, and refuses to retire edited legacy files.
It does not install dependencies, launch MATLAB or run validation.

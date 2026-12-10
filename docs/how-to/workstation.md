# Workstation qualification and study workflows

## Software and GPFA validation

Edit repository/data paths and GPU ordinal in
`qualification/run_workstation_gpfa_validation.m`, then run the whole script in a
fresh MATLAB session. It uses the supported R2024a--R2026b installer policy and
the corrected-backend qualification, including accepted fits sharing one GPU.
Installation/qualification failure remains a failure. Use new output directories;
old validation artifacts and source snapshots remain historical evidence.

The other functions under `qualification/` are maintained components called by that
launcher. They are not duplicate legacy scripts.

## Study workflows

Study drivers, data adapters and cohort decisions are not part of the library.
Keep them in the ignored `custom/` folder or in a separate study repository; see
the [customization guide](customization.md). Run them only after workstation
software qualification, and follow the order the library's safeguards assume:

1. Import counts with their original identities, trusted unit matching and
   natural trial counts; never invent chronology or synchrony.
2. Build and audit grouped whole-trial splits before any fitting.
3. Run held-out validation and inspect it before explicitly choosing the
   measurement (method, rank, window) and recording the rationale. Do not select
   an endpoint from its association with an outcome of interest.
4. Recompute `embedding.fitAcceptance` from each final model before computing
   metrics or attaching it to an interactive object. A stored accepted flag is
   insufficient. Record acceptance, criterion, policy schema and rejection
   reason; rejected models and trajectories remain diagnostic only, and existing
   fit-record errors still block use even if numerical acceptance passes.
5. Write every run to a new result directory outside the source checkout, and
   keep failures and missing data visible in the audits.

Acceptance does not establish a global optimum, latent-scale equivalence or
biological validity. Review floor activity, seeds/tolerances, representative
workload performance and metric stability. Animals remain the biological
replicates; across-animal prediction must hold out complete animals.

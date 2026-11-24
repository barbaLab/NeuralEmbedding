# GPFA convergence and fit-acceptance checkpoint

Started 24 November 2026 from `69ab148`, branch `feature/gpfa-backends`.
User instruction: investigate/fix optional-backend convergence, enforce fit
acceptance before metrics and CV selection, commit locally, never push, and
leave all execution validation to the workstation. **No tests/model runs here.**

## Findings from pinned source and existing workstation evidence

- High canonical correlations establish subspace recovery/consensus, not absolute
  metric-scale agreement or optimizer stationarity. Preserve this positive evidence.
- Classical MATLAB GPFA uses change / absolute likelihood. Pinned BlockInverse
  uses change / gain since iteration two: identical `tolerance` values have
  different meaning. It also measures the FA initializer before enforcing the
  observation-noise floor, creating a possible initial constraint-transition drop.
- Frequency variational EM's likelihood substitutes posterior Gamma rate for
  expected squared residual. That identity holds at the unrestricted coordinate
  optimum; clipping precision to the variance floor changes the rate, invalidating
  the substitution. Compute the likelihood from the original expected residual.
- mGPLVM upstream supports a stop callback but ours always returned false and
  hard-coded convergence unassessed. Its ramped stochastic training loss is not
  a suitable fixed-objective convergence monitor. Add full-weight, common-random
  ELBO and parameter stability checks after a finite, explicit burn-in schedule.
- Existing metrics and optional CV do not universally gate convergence. A finite
  array, successful call, high recovery or mean over partial folds must not bypass
  numerical fit acceptance.

## Implementation steps / resume

1. Corrected NE-owned optimization drivers with unchanged pinned upstream source
   files; retain attribution and report local driver/criterion identities.
2. Shared `embedding.fitAcceptance` policy; invalid typed metrics for rejected
   fitted count models; optional CV requires accepted fits and all finite folds.
3. Update diagnostic/qualification runners and tests without executing them.
   A rejected diagnostic fit may be saved, but cannot produce valid metrics.
4. Workstation handoff: bounded qualification across budgets, convergence curves,
   seed/metric stability and warm timing. No claim of fixed numerical outcomes
   until that run; preserve all old validation artifacts and their interpretation.
5. Publish reviewed files, logical local commits and a transfer packet. No push.

Current state: corrected drivers, shared gates, regression checks and workstation
qualification are authored. Source review only; **no validation executed**.
See [investigation](gpfa-convergence-investigation.md) for equations, source pins,
acceptance scope, private-driver migration and remaining scientific requirements.

Resume from the local commits and rerun the updated workstation script with new
output directories. Qualification requires every synthetic/real-subset case and
every compared concurrent fit/CV fold accepted; failures remain failures. Preserve
qualification.json, fitted models, convergence histories and concurrency artifacts.
Do not modify pinned upstream files or relax gates to make qualification pass.

Private follow-up, 24 November 2026: the owner authorized the R03 script migration
and launcher cleanup. `custom/run_R03_NE_workflow_latest.m` now recomputes the
shared policy before geometry metrics and retains acceptance/rejection details in
the fit audit. Private code stays ignored and travels in a separate private
transfer payload. Three superseded private wrappers were archived outside code;
distinct task-structure/epoch entry points and all results remain. See
[current R03 entry points](../how-to/r03-workstation.md). No validation ran here.

Private driver byte SHA-256 for this transfer checkpoint:
`99615ad1ca858d118cd437e75c81de773b3f313245180e771dc7f30027805a1b`.
The private payload/retirement manifests accompany
`gpfa-r03-workstation-20261124-PRIVATE.zip`; they are outside the public repository.

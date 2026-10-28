# Scientific vision and boundaries

[Documentation home](../index.md)

## Established scope reconstructed from implementation

The library extracts low-dimensional descriptions of neural count trials and measures prediction, covariance structure, trajectory geometry and task organization. Intended users are researchers working with simultaneously recorded populations and explicit trial, time and unit identities. Its concrete contribution is a shared count-model/inference contract and traceable metric outputs, not proof that a particular representation is biologically privileged.

[PCA/FA/GPFA](../methods/count-models.md) address complementary problems: descriptive variance compression, shared/private covariance, and temporally structured latent inference. [Held-out prediction](../methods/held-out-validation.md) tests whether other neurons and training trials help predict masked neural observations. [Trajectory metrics](../methods/index.md) quantify specified geometric or temporal properties. [Task reliability](../task_structure.md) supplies an observation-space comparator without requiring a latent model.

Existing implementations make these quantities available but do not establish that alternatives are generally inadequate or that NeuralEmbedding outperforms other packages. No such comparative evidence was identified in this audit.

## Motivating application: R03

R03 asks whether impairment following focal M1 injury relates to altered task-related organization in spared sensorimotor cortex, and whether those measurements add information beyond anatomy and local activity. This is an application hypothesis to test, not a library axiom. The scientific progression is behaviour, local activity, within-area organization, shared/inter-area organization, and neural–behavioural relationships. CCA/shared-area validation and animal-level behavioural modelling are not delivered by the present core.

For R03, retain the current charter and behavioural decision record outside this library as authorities: conditional retrieval success is primary; reach-attempt probability secondary; overall retrieval supportive. Continuous impairment is preferred. Trial-level neural scores do not create independent animals. This pass uses those definitions for scope only and imports no manuscript effect sizes or new biological findings.

## Proposed development objectives

| Horizon | Scientific capability | Success gate |
|---|---|---|
| Near term | A new researcher can reproduce a bounded example and distinguish valid computation from valid inference | Executable example, restoration checks, source/run identity, explicit limitations |
| Next milestone | Quantify how rank, count sampling, rate/noise, scale and task composition affect each intended metric | Prespecified synthetic controls, influence/robustness records and independent method review |
| Medium term | Compare refitted, frozen-transfer and cross-area measurements on defensible populations | Verified acquisition identities, shared splits, numerical failure policy, matched baselines |
| Long term | Test incremental animal-level behavioural information beyond anatomy/local activity | Whole-animal validation with leakage-safe preprocessing and uncertainty appropriate to small biological N |

The roadmap is a recommendation from this audit, not a promise of staffing or approval of new endpoints. Named owners and dates remain to be assigned by the maintainers.

## Non-goals and risks

No automatic causal discovery, universal “healthy dynamics” score, guaranteed online GPFA decoder, replacement for acquisition/QC, or generic validated CCA/MCCA interface is provided. A smoothed latent trajectory is not evidence of an autonomous dynamical mechanism. Strong apparent effects can arise from sampling, preprocessing, latent scale, event alignment, nonconvergence or data leakage.

Reproducibility risks include uncommitted source, ignored study code, incomplete acquisition manifests, missing release/license metadata, and MATLAB/toolbox compatibility. Address them through [validation gates](../validation/scientific-validation.md), [provenance](../reference/data-formats.md) and the [roadmap](../project/roadmap.md).

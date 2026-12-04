# Optional GPFA convergence investigation

Source review: 24 November 2026, starting at `69ab148` on
`feature/gpfa-backends`. Corrections are authored, not numerically validated.
All execution validation is reserved for the workstation.

## What the previous evidence means

The reported minimum canonical correlations of 0.9976--0.9994 to known latent
processes, and strong pairwise agreement, are positive evidence of recovery of
the same trajectory subspace on this high-SNR synthetic fixture. They can coexist
with incomplete optimization. Canonical correlation is invariant to invertible
linear coordinate changes: agreement does not establish agreement in latent
scale, trajectory length, dispersion, posterior uncertainty or selected dimension.
The real-data smoke did not have known latent ground truth.

The old flags had different meanings:

| Backend | Previous source behavior | Interpretation |
|---|---|---|
| Classical GPFA | Relative likelihood change, four recorded EM iterations in the cited fixture | Its own stopping criterion passed; not a shared cross-model optimum |
| BlockInverse | Gain-normalized stopping; floor imposed only after initial FA likelihood | Could demand many more steps at the same numeric tolerance and record a constraint-transition drop |
| mGPLVM | NE callback always false; NE unconditionally labelled convergence unassessed | Upstream did not diagnose failure; our wrapper never assessed it |
| Frequency | Upstream convergence and decreasing-bound flags both possible; NE rejected the combination | The printed decreasing-bound warnings were real diagnostics, with a floor-dependent error in the evaluated bound |

The original package sources therefore did contain convergence warnings for
BlockInverse/frequency. A warning is neither proof that every output is wrong
nor permission to ignore numerical acceptance. No previous validation record
has been edited or retroactively reclassified.

## BlockInverse correction

Pinned upstream: DrugowitschLab/BlockInverseGPFA,
`b2609df108e4a5bb2ba339ac13082813d38bc66a`, `_em` and `fit`.

Its relative improvement divides by gain since its early baseline. Classical NE
uses absolute likelihood magnitude. These are different units for the tolerance;
matching `500` iterations and `1e-4` does not match stopping accuracy. The FA
initial noise can also be below the configured floor before the first E-step.

The NE-owned `blockinv_em.py` floors the initializer before any likelihood,
uses the pinned posterior/kernel-update routines, and evaluates the returned
post-M-step state. It requires three successive
`abs(LL_new-LL_old)/max(1,abs(LL_old)) <= tolerance` comparisons. A decrease larger
than `objectiveDecreaseTolerance` times that scale rejects the fit and restores
the last parameters. It does not disable the floor or silently drop a bad update.
History includes the feasible initial state and every proposed update.

## Frequency bound correction

Pinned upstream: egokcen/fast-mdlag,
`50ca037309fbf04dc8b5cd04f95bf5c82a0ba92a`, `em_mdlag_freq.m`.

Write the unconstrained Gamma precision rate as
`b_raw = b_prior + E[SSE]/2`. The expected log likelihood contains
`-sum(E[phi].*(b_raw-b_prior))`. Upstream instead substitutes the stored posterior
rate, which equals `b_raw` before clipping. Applying the private-variance floor
changes the posterior mean and stored rate to `a/E[phi]`, invalidating that
substitution. The Gamma KL must still use the actual clipped posterior rate.

The NE-owned `frequencyEM.m` retains `b_raw` for the expected residual term and
keeps the actual posterior rate for the KL. The floor, priors, ARD and pinned
helper routines remain in force. Three stable full-bound changes are required;
material corrected-bound decreases reject the fit. This corrects a source-level
inconsistency; a workstation run must determine whether other decreases remain.

## mGPLVM convergence assessment

Pinned upstream: tachukao/mgplvm-pytorch,
`497eac61b39bbb8726b61633f6d0019fb7d21a28`, `optimisers/svgp.py`.

Upstream's callback receives a stochastic, KL-ramped loss evaluated before its
Adam update. Its KL and group-learning-rate ramps are asymptotic. Fixed-budget
completion could not support a convergence claim, and our old wrapper correctly
did not invent one, but did not implement any assessment either.

The NE-owned trainer uses upstream parameter groups and the genuine model ELBO.
An explicit finite linear warm-up reaches full KL weight and learning rates.
After warm-up, post-update checks use two independent fixed MC banks at full KL
weight and all trainable parameter changes. Monitoring preserves training RNG
state. Three consecutive checks must meet objective and parameter tolerances.
The recorded plateau learning-rate schedule permits settling rather than perpetual
constant-rate stochastic updates. This is numerical training stability, not a
gradient-stationarity, global-optimum or biological-validity certificate.
MC-bank sample size, warm-up, learning-rate schedule and thresholds are recorded.
Frozen test-posterior optimization retains its separate stopping diagnostics.

## Acceptance boundary

`embedding.fitAcceptance` recomputes a versioned decision from the actual fitted
model, requiring convergence, a recognized optional-driver certificate, finite
observation loadings and positive noise. Stored convenience decisions cannot
override it. Historical optional models without this certificate require refits.
PCA/FA/classical GPFA retain their original optimizer/convergence semantics.

Metrics return `fitRejected`, invalid and NaN, for rejected fitted inputs.
Attachment, bootstrap representation refits and count-based CV representations
use the same gate. GPFA CV stops before held-out evaluation on rejection, retains
the rejected fold and only selects dimensions with every planned fit accepted
and every score finite. Fully supplied algebraic/descriptive trajectory inputs
without a fitted-model record remain descriptive inputs, not certified fits.
Low-level frozen inference/scoring functions remain available for diagnostic
leakage/replay checks; callers must not promote those numbers to accepted analysis.

## Workstation acceptance and scientific handoff

Run the updated `qualification/run_workstation_gpfa_validation.m` in a fresh MATLAB
session after editing its repository/data paths. It supports R2024a--R2026b.
The full launcher runs regression checks, retained diagnostic smoke tests,
bounded synthetic/real-subset fit qualification (fresh fits at budgets `[500 1500]`)
and accepted serial/process/shared-GPU fits. All requested cases must qualify;
a fixed budget is never accepted by fiat. Old checkpoints have different source
identities: use new output directories. Preserve failed runs for diagnosis.

After this passes, qualify representative production sessions and ranks. Inspect
full-objective curves, floor activity, ARD, repeated seeds, tighter tolerances,
larger budgets, metric stability and held-out predictions. Compare warm wall time
at comparable accepted quality, including monitor overhead; the tiny previous
fixture did not establish a speed advantage over classical GPFA. Small real-data
subsets and one GPU do not establish cohort-scale memory stability.

The private ignored R03 driver was subsequently migrated, at the owner's explicit
request, to `embedding.fitAcceptance` in both final-fit recording and the section
5 metric audit. It now admits mGPLVM only under the same acceptance policy as
other backends, retaining fit errors and the existing scientific safeguards.
Private code remains outside Git and is included explicitly in the workstation
transfer. See [the R03 guide](../how-to/r03-workstation.md) for migration and the
archived launcher inventory. An accepted fit alone does not validate biological inference,
animal replication, latent scaling/alignment, sampling robustness or multiplicity.

## Validation status

No MATLAB, Python test, fit, numerical check, compilation or GPU run was executed
locally for this change. Authored tests cover floor/bound algebra, post-update
stopping and rollback, stochastic-monitor stability, old-model rejection,
invalid metrics, and complete-fold selection. Their results and any remaining
optimizer failures must come from a new workstation run.

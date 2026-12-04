# CCA/MCCA status relative to the revised embedding API

Leaving CCA/MCCA unchanged was deliberate in the PCA/FA/GPFA validity and metric
implementation. They have not been validated or migrated by that work. This is
a scope boundary, not evidence that the historical implementations are sound.

The subsequent framework cleanup moved these functions and their former object dispatch into `deprecated/`. They are no longer selectable through the active class. The issues below describe the archived code.

## Why the same model contract does not apply automatically

The revised count API fits one population using a frozen preprocessing record,
unit IDs and complete PCA/FA/GPFA model parameters. FA/GPFA expose observation
loadings, residual covariance and latent covariance, allowing hidden-neuron
conditional prediction and a shared/private covariance decomposition.

The current CCA/MCCA functions instead return projections and canonical
correlations from multiple supplied arrays. They do not save an equivalent
training/inference record or define FA/GPFA private covariance and a latent prior.
`sharedVariance` and Gaussian hidden-neuron density cannot be attached by naming
canonical weights 'loadings'. Joint projection and validation also need a clear
definition of corresponding observations across sets, and all preprocessing and
projection learning must stay inside jointly grouped training folds.

General trajectory metrics can accept an explicitly labelled CCA trajectory
through `metrics.input`, with a declared coordinate/scale policy and conditional
descriptive scope. That does not make the CCA fitting workflow cross-validated.
`NE.metricInput` and the refitting metrics remain scoped to saved PCA/FA/GPFA
models. The prior 58-test report does not validate CCA/MCCA.

## Concrete issues in the archived multiset path

- `+embedding/MCCA.m` independently samples trial indices with replacement per
  set. Equal trial counts do not establish corresponding observations across sets.
- `@NeuralEmbedding/findEmbedding.m` temporarily forces NumPC to 30 for MCCA,
  then composes each object's projection using the first set's W/Winv.
- `+embedding/+MCCA/project.m` references pars and dims absent from its signature.
- The current CCA/MCCA outputs do not record training-only centering/scaling,
  held-out transforms, paired trial IDs and the covariance/coordinate conventions
  required by the revised fitted-model contract.

These points were read before archiving; their algorithms were not repaired
as part of framework harmonization. A superficial transpose/adapter change
would not resolve them.

## Required next multiset revision

Define whether sets are simultaneously recorded regions, sessions from matched
units, or condition-averaged trajectories. Require explicit trial/time pairing,
or a separately justified alignment target where trials are not paired. Save
per-set training preprocessing, feature IDs, projection matrices and the chosen
multiset objective/regularization. Transform new data with those frozen records.
Use joint whole-trial outer folds, nested regularization/rank selection and
held-out cross-set association/prediction controls; across-animal prediction
must hold out animals. Test mismatched IDs, reordered sets, unequal lengths,
rank deficiency, frozen means/scales and leakage. Expose only capabilities that
the fitted model actually supports. This belongs to the inter-regional/shared
dynamics revision, distinct from the completed within-population validity work.

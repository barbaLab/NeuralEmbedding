# Implementation decisions

The user-supplied NeuralEmbeddings_metrics_implementation_spec.md defines the
requested scope. The existing revised count-based embedding API is authoritative
for fitting and inference; historical workspace scripts are not metric contracts.
No source project reference under the mirrored sources directory is edited.

| Specification concern | Repository implementation / resolution |
|---|---|
| Extend framework | `+metrics/evaluate`, `registry`, `+internal`, `+compute`; `NE.computeMetrics` routes new names to that dispatcher |
| Orientation | Time x dimension only in canonical metric input; explicit transpose from backend neuron/latent x time |
| Native GPFA vs orthogonal states | Native C/R/K0 for fitted covariance; saved orthogonal observation states for trajectory geometry |
| Quantile ambiguity | Inverse weighted ECDF everywhere, including even-sample medians |
| Missingness | Complete requested support by default; partial estimates remain diagnostic; no generic NaN omission |
| Original identity | OriginalTrialID excludes every bootstrap copy from its own cross-trial template/neighborhood; GroupID also constrains CV |
| Neural validation | Existing nested CV extended with explicit outer fold IDs, inner provenance, per-trial/unit sums and joint conditional density |
| Character-vector method bug | Fix `crossValidate` string conversion so 'PCA' is one method rather than three characters |
| Causal GPFA | Frozen-model exact prefix inference; slower than a dedicated streaming filter but auditable and future-safe |
| Transition dimension | Fixed and prespecified for P1; only ridge strength is tuned. Neural dimension selection remains a separate nested cvPrediction task |
| Classifier | Explicit ridgeLeastSquares linear classifier, as permitted alternative; no hidden logistic substitution |
| Subspace alignment | Unweighted SVD span geometry; legacy Alignment remains separate |
| Reliability | Four equal-size refits per draw; preA/preB, postA/postB, preA/postA share units and dimension |
| Sampling | Refit unit subsets; optional outcome quotas; local substreams, checkpoint/resume, no automatic failure retries |
| Older object fits | Raw data can be reused; loading-only/old fits require explicit refitting. Adapter never silently fits |
| Optional P2 | All three disabled with typed notImplemented; external parity/assumption gates not met |
| Controls | Synthetic contraction/noise/velocity controls and label shifts; no biological P values |
| Performance | Exact bounded pair blocks; two point-map cache entries; no approximation mode |
| Export | New locked directory, MAT + long CSV + standard JSON; status accompanies undefined values |

Scientific choices remain with the analysis owner: analysis windows, event
definition, trial/outcome population, neural transform/binning, fixed geometry
dimension, dimension search range, count-matching rule, neighborhood and epsilon
sensitivity grids, task epochs, forecast horizons and downstream inferential
hierarchy. These are not selected from synthetic results or from the significance of group effects.

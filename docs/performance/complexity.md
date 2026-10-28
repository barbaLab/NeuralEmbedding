# Computational complexity and scaling limits

[Benchmark protocol](benchmarking.md) · [Architecture](../architecture/overview.md)

These are source-derived bounds/estimates, not timing measurements. Let U be retained units, R trials, T maximum bins per trial, B total bins, q latent rank, P eligible metric points, c query-block size, I optimizer iterations, S restarts, J candidate ranks and Ko/Ki outer/inner folds. Dense double arrays cost 8 bytes per element before container/copy overhead.

| Operation | Dominant work / storage | Implementation and qualifications |
|---|---|---|
| Reader/training preparation | O(UB) traversal/storage plus full concatenated/transformed copies; rank/SVD adds work | [prepareFold](../../+embedding/+internal/prepareFold.m); raw, transformed, joined and centered arrays may coexist |
| PCA training | Economy SVD roughly O(UB min(U,B)); input and loading/singular-vector workspaces | Full training spectrum is computed even for small q; rank checking may add another decomposition in uncached public fit |
| FA EM | Repeated dense covariance/posterior/loadings work; depends on U, q, B, I and S | [fastfa](../../+embedding/+GPFA/+core_twostage/fastfa.m); audit did not derive a tight bound for every internal path. No constant-iteration claim |
| Exact GPFA posterior | Dense latent-time solve can cost O((qT)^3), O((qT)^2) matrix storage per duration; additional loading/trial work | [exactInferenceWithLL](../../+embedding/+GPFA/+core_gpfa/exactInferenceWithLL.m) groups equal trial lengths; prior/kernel structure and backend affect constants |
| GPFA fitting | Repeated posterior/kernel/EM work over distinct durations × iterations × starts | Whole trials are retained; maximum T and failed/repeated fits can dominate. Full covariance outputs cost more than mean-only prediction |
| Nested validation | About methods × Ko × (J Ki candidate fits + one outer refit), plus masked scoring | [crossValidate](../../+embedding/crossValidate.m); reference hidden-neuron prediction repeats inference over targets |
| Causal GPFA prefixes | Sum of dense solves over prefixes; naive bound O(q^3 T^4) per trial | [inferCausal](../../+embedding/inferCausal.m); no dedicated streaming state-space filter |
| Tangling | O(P²q) pair work, O(cP) block pair arrays plus points/results | [tangling](../../+metrics/+compute/tangling.m); exact maxima, no approximate neighbors |
| Local-flow consistency | O(P²q) distances plus reference per-query sorting up to O(P² log P); O(cP) pair block plus saved neighbors | [localFlowConsistency](../../+metrics/+compute/localFlowConsistency.m); opt-in exact topK preserves identity/tie semantics |
| Dispersion | Straightforward nested trial/template loops O(R²Tq), storage O(RTq + RT) | [trajectoryDispersion](../../+metrics/+compute/trajectoryDispersion.m); requires common grid |
| Path length / empirical covariance PR | O(Pq) length; O(Pq² + q³) covariance/eigendecomposition | [trajectoryLength](../../+metrics/+compute/trajectoryLength.m), [effectiveDimensionality](../../+metrics/+compute/effectiveDimensionality.m); observation targets replace q by U |
| Ridge flow/epoch models | Approximately O(Bq² + q³) per fit/penalty, multiplied by folds/horizons | Representation refits can dominate; [flow](../../+metrics/+compute/flowPredictability.m), [decoding](../../+metrics/+compute/taskPhaseDecoding.m) |
| Task reliability | Per-fold training/test template reductions O(UTR); stores dense U × T × R array plus contribution tables | [taskReliability](../../+metrics/taskReliability.m); three populations, controls and event shifts multiply work |
| Resampling, export and checkpointing | Draw refits multiply fitting/metric cost; MAT/CSV/JSON and hashing scale with retained artifacts | [matchedSampling](../../+metrics/matchedSampling.m), [checkpointStore](../../+metrics/+internal/checkpointStore.m); serialization is not free |

## Parallelism, copies and acceleration

CV jobs, surrogate replicates and selected sampling tasks can use explicit parallelism. The cohort scheduler uses bounded `parfeval` process jobs; cohort mode turns inner parallelism off. Processes copy/serialize per-area data, start MATLAB workers and write separate artifacts; warm throughput and cold end-to-end cost differ. `MaxInFlight` and a memory estimate bound scheduling, not actual peak allocation. The [memory estimator](../../+performance/estimateMemory.m) includes process overhead and dense latent-time workspaces; it is not a measured peak.

[performance.backends](../../+performance/backends.m) offers optimized FA/GPFA masked prediction, fold preparation reuse, bulk density, Cholesky and qualified MEX. Reference settings remain defaults. Prepared folds are training-only value structs with a byte limit; they do not cache across arbitrary datasets. Bulk density reuses full-trial likelihood work but still evaluates masked marginals. GPFA mean-only prediction avoids unnecessary posterior covariance allocation. Exact topK avoids a scientific approximation.

No established core GPU/cluster deployment path or speedup is claimed. `gpuArray` occurs in a class smoothing helper, not an audited GPU GPFA solver. Precision, backend, worker count, data transfer and synchronization belong in any comparison. See [benchmark evidence](benchmarking.md).

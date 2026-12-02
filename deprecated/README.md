# Archived code — excluded from the supported runtime

These are source archives, not an alternate supported installation. Do not add
this folder, its subfolders, or the entire repository recursively to the MATLAB
path. `setupNeuralEmbedding` adds only the repository root and optional custom
folder. Archives are excluded from the analysis source manifest and metric
fingerprint. Files already deleted before this cleanup were not restored.

| Archived interface | Supported route / limitation |
|---|---|
| `datareader.is.*`, `datareader.convert.*` | `datareader.read`, with one count/time/identity contract |
| `embedding.trials` | `datareader.trials` |
| `embedding.PCA/GPFA.loadParams`, `.reduce`, `.project` | `embedding.options`, `embedding.fit`, `embedding.infer`; full saved models required |
| Class `pars`, `assignEPars`, `assignMPars` | Constructor `fitOptions`; see `docs/architecture/overview.md` |
| `diagnostics.pars.*`, `.compute.*` | Direct `diagnostics.ParticipationRatio` / `ParallelAnalysis`, with `diagnostics.options` |
| `diagnostics.CVReconstruction` | `embedding.crossValidate`, or the versioned `cvPrediction` metric |
| `CrossSessionAlignment`, `SessionStability` | See `subspaceAlignment` / `subspaceStability`; estimands differ, no silent numerical substitution |
| `ManifoldVolume`, `PermutationTest`, `TimeShiftTest`, generic null helpers | Historical assumptions and dependence handling not validated; no automatic replacement |
| Legacy `Arclength`, `Alignment`, `DPrime` and their pars/compute helpers | `trajectoryLength` / `subspaceAlignment` where scientifically appropriate; no versioned DPrime replacement |
| CCA/MCCA functions and parameter packages | Await an explicit paired-set fitting/validation contract; see `docs/methods/multiset-status.md` |
| UMAP bundle (`+embedding/+UMAP/umapAndEpp.zip`) | Unsupported optional backend. Untracked since 2026-12-02 and kept on disk only; 12,911,803 bytes, SHA-256 `2b9c8a6897f800aae8a919d26aa7e1481c17768bc572d5abd596a461242e63af`. Earlier commits still contain it. |
| Upstream GPFA entry points (`gpfaEngine`, `twoStageEngine`, cosmoothers, causal inference and their `util` helpers), in [gpfa-upstream/](gpfa-upstream/README.md) | `embedding.fit` through `embedding.internal.fitPrepared`; the archived files could not run (unqualified package calls, removed `princomp`) |
| Old dependency installer | Forwards to root `installNeuralEmbedding`; lightweight setup performs no downloads |

The archived `object_api` files preserve the previous dispatch and parameter
loading implementation for reference. The active object now accepts only
PCA/FA/GPFA (including the PCA alias SmoothPCA) and versioned metrics. Unsupported
methods fail explicitly instead of returning placeholders or entering obsolete
code. Vendored GPFA inference/EM dependencies remain active and covered by tests.

Participation ratio and parallel analysis remain supported. Their numeric
observation orientation is now **neurons × time**, matching trial cells; transpose
old samples × neurons arrays explicitly. Their public function names remain
unchanged, but use `diagnostics.options(name)` instead of `diagnostics.pars.*`.

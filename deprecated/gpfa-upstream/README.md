# Upstream GPFA entry points (archived)

These 16 files come from the GPFA MATLAB code of Byron Yu, John Cunningham and
colleagues (Yu et al., 2009), vendored under `+embedding/+GPFA`. They were moved
here on 2026-12-02 (rationalization plan, step S2), with their layout kept
relative to `+embedding/+GPFA`:

| Folder | Files |
|---|---|
| `+core_gpfa/` | `gpfaEngine`, `cosmoother_gpfa_viaOrth`, `cosmoother_gpfa_viaOrth_fast`, `causalInference`, `causalInferencePrecomp` |
| `+core_twostage/` | `twoStageEngine`, `cosmoother_fa`, `cosmoother_pca`, `fastfa_estep` |
| `+util/` | `getTrajNewTrials`, `postprocess`, `cutTrials`, `getSeq`, `segmentByTrial`, `smoother`, `parseFilename` |

## Why they could not run

- No supported code called them.
- They call each other without package qualification (for example `cutTrials`,
  `smoother`, `segmentByTrial`, `fastfa_estep`). Inside a MATLAB package such
  calls do not resolve, so the first one raises an undefined-function error.
- The two-stage path calls `princomp`, which MATLAB has removed.

## Live code

The supported engine is `embedding.internal.fitPrepared`, reached through
`embedding.fit`. It uses only the package-qualified upstream pieces that remain
in `+embedding/+GPFA`: `core_gpfa.em`, `exactInferenceWithLL`, `make_K_big`,
`learnGPparams`, `grad_betgam`, `core_twostage.fastfa`, and the `util`
routines with the Toeplitz and precomputation MEX files and their C sources.

Do not add this folder to the MATLAB path.

# Pinned native frequency GPFA dependency

Source: https://github.com/egokcen/fast-mDLAG
Commit: 50ca037309fbf04dc8b5cd04f95bf5c82a0ba92a
License: MIT; original LICENSE and CITATION.cff retained.
Snapshot: unmodified .m/.c/.h sources from mDLAG/core_mdlag, util,
variable_transformations. Demos, datasets, figure reproduction, inducing
implementation and precompiled binaries are intentionally excluded.
NE only temporarily adds these directories through its private adapter.
No upstream startup script is run. NE_SOURCE_LOCK.json verifies all 71 native
source files, with CRLF normalized to LF. The frequency call graph has no MEX
calls; invChol_mex belongs to the separate time-domain inferX implementation.
embedding.setupFrequencyGPFA(true) may compile that time-domain utility, but
does not accelerate the NE frequency backend.


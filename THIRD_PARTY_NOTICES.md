# Optional GPFA dependencies

- **BlockInverseGPFA** — Brooks M. Musangu and Jan Drugowitsch; modified BSD
  based on Elephant. Source: https://github.com/DrugowitschLab/BlockInverseGPFA
  (the upstream documentation also uses CausalityInMotion).
  Commit b2609df108e4a5bb2ba339ac13082813d38bc66a.
  Original license: [external/licenses/BlockInverseGPFA.txt](external/licenses/BlockInverseGPFA.txt).
- **mgplvm-pytorch** — Ta-Chu Kao, Kristopher Jensen and contributors; MIT.
  Source: https://github.com/tachukao/mgplvm-pytorch
  Commit 497eac61b39bbb8726b61633f6d0019fb7d21a28.
  Original license: [external/licenses/mgplvm-pytorch.txt](external/licenses/mgplvm-pytorch.txt).
- **fast-mDLAG** — Evren Gokcen and contributors; MIT.
  Source: https://github.com/egokcen/fast-mDLAG
  Commit 50ca037309fbf04dc8b5cd04f95bf5c82a0ba92a.
  Original [license](external/fast-mdlag/LICENSE),
  [citation](external/fast-mdlag/CITATION.cff) and
  [snapshot inventory](external/fast-mdlag/NE_PROVENANCE.md) are retained.
  Original source headers, including separately attributed utilities, remain intact.

Python packages are installed separately; only their license notices are copied.
fast-mDLAG's selected native source directories are vendored unmodified.
NE adapter code and the MEX fallback sentinel are outside those upstream source
directories. Existing bundled Yu GPFA attribution is unchanged.


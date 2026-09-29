function out = PermutationTest(X, labels, pars)
%PERMUTATIONTEST Permutation test for label-linked manifold decoding.
%   Tests whether latent-space nearest-centroid decoding accuracy exceeds
%   a label-shuffle null. Appropriate for condition-label permutations in
%   reaching experiments (e.g., session labels within rat).
%
%   Usage:
%       pars = diagnostics.pars.PermutationTest();
%       out  = diagnostics.PermutationTest(X, labels, pars);
%
%   Input:
%       X      - [T x N] neural matrix or [T x d] latent matrix.
%       labels - [T x 1] condition labels (numeric or categorical).
%       pars   - struct from diagnostics.pars.PermutationTest().
%
%   Output:
%       out.obs_accuracy  - observed cross-validated accuracy.
%       out.null_accuracy - [nPerm x 1] shuffle distribution.
%       out.pvalue        - one-tailed permutation p-value.
%       out.effect_z      - standardised effect size.

if nargin < 3
    pars = diagnostics.pars.PermutationTest();
end

out = diagnostics.compute.permutationTest(double(X), labels(:), pars);
end

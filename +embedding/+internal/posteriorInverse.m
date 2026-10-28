function [inverse, logdet] = posteriorInverse(M, backend, blockSize)
% POSTERIORINVERSE Select an explicit exact GPFA covariance solver.
%   [V,logdetM] = posteriorInverse(M,'reference',d) uses the locked
%   persymmetric implementation. 'cholesky' solves the same positive-definite
%   latent-time system. No ridge, truncation or low precision is introduced.
%
%   M is d*T by d*T, never an observation-space N*T by N*T matrix. The
%   caller owns its lifetime, so a changed parameter state cannot reuse it.
    backend = validatestring(backend, {'reference', 'cholesky'});
    if strcmp(backend, 'reference')
        [inverse, logdet] = embedding.GPFA.util.invPerSymm(M, blockSize, 'offDiagSparse', true);
    else
        asymmetry = norm(M-M', 'fro')/max(1, norm(M, 'fro'));
        assert(asymmetry <= 1e-10, 'embedding:Numerical', 'Unexpected posterior-precision asymmetry.');
        L = chol((M+M')/2, 'lower');
        inverse = L'\(L\eye(size(M)));
        inverse = (inverse+inverse')/2;
        logdet = 2*sum(log(diag(L)));
    end
end

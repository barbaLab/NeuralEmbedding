function invR = regInv(R, K)
%REGINV PCA regularized inverse of square symmetric positive definite matrix R.
%
%   DESCRIPTION
%       Compute a regularized inverse by truncating the SVD to the first
%       K singular values. Useful for ill-conditioned or rank-deficient
%       covariance matrices.
%
%   INPUTS:
%       R — square symmetric positive definite matrix
%       K — (optional) number of singular values to keep; defaults to size(R,1)
%
%   OUTPUTS:
%       invR — regularized inverse of R
%
%   USAGE:
%       invR = regInv(R);
%       invR = regInv(R, K);

    if nargin < 2
        K = size(R, 1);
    end

    if ~ismatrix(R)
        error('JD: R must have two dimensions');
    end

    if size(R, 1) ~= size(R, 2)
        error('JD: R must be a square matrix');
    end

    [U, S, V] = svd(R, 0);
    diagS = diag(S);
    invR = U(:, 1:K) * diag(1 ./ diagS(1:K)) * V(:, 1:K)';
end


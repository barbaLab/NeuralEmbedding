function [V, rho, A, rhotest] = mcca(X, d, Xtest, k)
%MCCA Multiset Canonical Correlation Analysis.
%
%   DESCRIPTION
%       Compute canonical correlations between multiple data sets
%       concatenated along the dimension axis. Returns component vectors,
%       inter-set correlations, and optional forward models.
%
%   INPUTS:
%       X      — data matrix (samples x concatenated dimensions)
%       d      — vector of dimensions for each set
%       Xtest  — (optional) test data for cross-set correlation
%       k      — (optional) within-set dimension reduction before inversion
%
%   OUTPUTS:
%       V       — component vectors (concatenated)
%       rho     — inter-set canonical correlations
%       A       — forward models (one per set, if nargout > 2)
%       rhotest — test-set correlations (if Xtest provided)
%
%   USAGE:
%       [V, rho, A] = mcca(X, d);
%       [V, rho, A, rhotest] = mcca(X, d, Xtest);

    % --- Default dimension reduction ---
    if ~exist('k', 'var') || isempty(k)
        k = d;
    end

    N = length(d);
    R = cov(X);

    for i = N:-1:1
        j = (1:d(i)) + sum(d(1:i-1));
        D(j, j) = R(j, j);
        k(i) = min(k(i), rank(D(j, j)));  % check rank for oblivious users
    end

    if sum(d) == sum(k)  % simple case
        [V, lambda] = eig(R, D);
    else  % if rank deficient, or if regularization requested
        for i = N:-1:1
            j = (1:d(i)) + sum(d(1:i-1));
            Dinv(j, j) = embedding.CCA.regInv(D(j, j), k(i));
        end
        [V, lambda] = eigs(Dinv * R, sum(k));
    end

    rho = (diag(lambda) - 1) / (N - 1);
    [~, indx] = sort(rho, 'descend');
    rho = rho(indx);
    V = V(:, indx);

    % --- Compute forward models ---
    if nargout > 2
        for i = N:-1:1
            j = (1:d(i)) + sum(d(1:i-1));
            W = V(j, 1:k(i));
            Rw = R(j, j);
            if k(i) == d(i)
                A{i} = Rw * W / (W' * Rw * W);        % original formula, but wont work for rank deficient Rw
            else
                A{i} = Rw * W * diag(1 ./ diag(W' * Rw * W)); end % ignores correlation of components but robust to ill conditioned Rw
        end
    end

    % --- Compute rho for test data ---
    if exist('Xtest') && ~isempty(Xtest)
        R = cov(Xtest);
        for i = N:-1:1
            j = (1:d(i)) + sum(d(1:i-1));
            D(j, j) = R(j, j);
        end
        lambda = diag(V' * R * V) ./ diag(V' * D * V);
        rhotest = (lambda - 1) / (N - 1);
    end
end



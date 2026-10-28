function [PR, out] = ParticipationRatio(Z, pars)
% PARTICIPATIONRATIO Effective covariance dimension; zero variance is undefined.
% Observations are neurons x time (numeric or trial cells), matching readers.
% All bins receive equal weight. Versioned metrics retain their own trial/time
% weighting before passing covariance to this shared numerical routine.
    if nargin < 2
        pars = struct();
    end
    pars = diagnostics.options('participationRatio', pars);
    if strcmpi(pars.input, 'observations')
        Z = datareader.trials(Z, 'continuous');
        X = cat(2, Z{:})';
        validateattributes(X, {'numeric'}, {'2d', 'real', 'finite', 'nonempty'});
        assert(size(X, 1) >= 2, 'diagnostics:Samples', 'Need at least two observations.');
        X = double(X);
        X = X-mean(X, 1);
        a = max(abs(X), [], 'all');
        if a == 0
            PR = NaN;
            out = struct('status', 'zero_variance');
            return;
        end
        X = X/a;
        if pars.standardize
            sd = std(X, 1, 1);
            X = X(:, sd > 0)./sd(sd > 0);
        end
        C = (X'*X)/size(X, 1);
    else
        assert(strcmpi(pars.input, 'covariance'), 'diagnostics:Input', 'Unknown input type.');
        validateattributes(Z, {'numeric'}, {'2d', 'square', 'real', 'finite', 'nonempty'});
        assert(~pars.standardize, 'diagnostics:Scaling', 'Standardize observations before providing covariance.');
        a = max(abs(Z), [], 'all');
        if a == 0
            PR = NaN;
            out = struct('status', 'zero_variance');
            return;
        end
        C = double(Z)/a;
        assert(norm(C-C', 'fro') <= 1e-10*max(1, norm(C, 'fro')), 'diagnostics:Covariance', ...
            'Covariance must be symmetric.');
        C = (C+C')/2;
        ev = eig(C);
        tol = 1e-10*max(1, norm(C, 2));
        assert(min(ev) >= -tol, 'diagnostics:Covariance', 'Covariance must be positive semidefinite.');
        if any(ev < 0)
            [U, E] = eig(C);
            C = U*diag(max(diag(E), 0))*U';
        end
    end
    den = sum(C.^2, 'all');
    if den == 0
        PR = NaN;
        status = 'zero_variance';
    else
        PR = trace(C)^2/den;
        status = 'ok';
    end
    out = struct('status', status, 'input', pars.input, 'standardize', pars.standardize, ...
        'nVariables', size(C, 1), 'definition', 'trace(C)^2 / trace(C*C)');
end

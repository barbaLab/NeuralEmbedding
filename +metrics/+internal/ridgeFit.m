function model = ridgeFit(X, Y, w, lambda)
% RIDGEFIT Weighted squared loss; training scaling; unpenalized intercept.
    assert(~isempty(X) && all(isfinite(X), 'all') && all(isfinite(Y), 'all'), 'metrics:Insufficient', ...
        'Invalid or empty supervised training rows.');
    w = w(:)/sum(w);
    mu = sum(X.*w, 1);
    centered = X-mu;
    sd = sqrt(sum(centered.^2.*w, 1));
    sd(sd == 0) = 1;
    A = [centered./sd ones(size(X, 1), 1)];
    penalty = diag([ones(1, size(X, 2)) 0]);
    G = A'*(A.*w)+lambda*penalty;
    B = pinv(G)*(A'*(Y.*w));
    model = struct('coefficients', B, 'mean', mu, 'scale', sd, 'lambda', lambda, ...
        'loss', 'equalTrial weighted squared loss', 'interceptPenalized', false);
end

function q = quantile(x, w, p)
% QUANTILE Inverse weighted empirical CDF; exact ties use stable sort.
    x = x(:);
    w = w(:);
    assert(numel(x) == numel(w) && all(isfinite(x)) && all(isfinite(w) & w >= 0), 'metrics:Numerical', ...
        'Invalid weighted quantile input.');
    if isempty(x) || sum(w) == 0
        q = NaN;
        return;
    end
    [x, ix] = sort(x);
    w = w(ix);
    ix = w > 0;
    x = x(ix);
    w = w(ix);
    c = cumsum(w)/sum(w);
    j = find(c >= p-8*eps, 1);
    if isempty(j)
        j = numel(x);
    end
    q = x(j);
end

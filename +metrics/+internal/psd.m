function [C, ev] = psd(C)
    assert(isnumeric(C) && ismatrix(C) && size(C, 1) == size(C, 2) && all(isfinite(C), 'all') && isreal(C), ...
        'metrics:Numerical', 'Covariance must be a finite real square matrix.');
    scale = max(abs(C), [], 'all');
    if isempty(scale) || scale == 0
        ev = zeros(size(C, 1), 1);
        return;
    end
    A = C/scale;
    tol = 1e-10*max(1, norm(A, 'fro'));
    assert(norm(A-A', 'fro') <= tol, 'metrics:Numerical', 'Covariance is not symmetric.');
    [U, E] = eig((A+A')/2);
    e = real(diag(E));
    assert(min(e) >= -tol, 'metrics:Numerical', 'Covariance is materially indefinite.');
    e = max(e, 0);
    C = (U*diag(e)*U')*scale;
    ev = sort(e*scale, 'descend');
end

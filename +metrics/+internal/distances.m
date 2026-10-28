function D = distances(A, B, backend)
% DISTANCES Pairwise squared distances with an explicit kernel experiment.
%   D = distances(A,B) uses dimension-wise subtraction, the scientific
%   reference. distances(A,B,'gemmGuarded') is a benchmark candidate: unsafe
%   cancellation/overflow pairs are recomputed by the reference arithmetic.
%
%   The GEMM candidate can differ in final rounding. Endpoint code retains
%   the reference kernel until exact maximizer/neighbor identity gates pass.
%   No Nquery-by-Ncandidate-by-Ndimension tensor is allocated.
    if nargin < 3
        backend = 'reference';
    end
    backend = validatestring(backend, {'reference', 'gemmGuarded'});
    if strcmp(backend, 'reference')
        D = reference(A, B);
    else
        a = sum(A.^2, 2);
        b = sum(B.^2, 2)';
        product = A*B';
        D = a+b-2*product;
        bound = 8*max(1, size(A, 2))*eps*(a+b+2*abs(product));
        unsafe = ~isfinite(D) | D <= bound;
        [i, j] = find(unsafe);
        if ~isempty(i)
            exact = zeros(numel(i), 1);
            for d = 1:size(A, 2)
                exact = exact+(A(i, d)-B(j, d)).^2;
            end
            D(unsafe) = exact;
        end
    end
    assert(all(isfinite(D), 'all'), 'metrics:Numerical', 'Pairwise distance overflow.');
end
function D = reference(A, B)
    D = zeros(size(A, 1), size(B, 1));
    for d = 1:size(A, 2)
        D = D+(A(:, d)-B(:, d)').^2;
    end
end

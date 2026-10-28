function D = trials(D, kind)
% TRIALS Validate neuron x time trials without binning, scaling or reordering.
% Numeric 2-D/3-D arrays and trial-cell vectors are supported. The default
% kind 'counts' requires nonnegative integer counts. 'continuous' permits
% signed observations for diagnostics, never for count-model fitting.
    if nargin < 2
        kind = 'counts';
    end
    kind = validatestring(kind, {'counts', 'continuous'});
    if isnumeric(D) || islogical(D)
        assert(ndims(D) <= 3, 'datareader:Dimensions', ...
            'Use neurons x bins x trials, not higher-dimensional arrays.');
        if ismatrix(D)
            D = {D};
        else
            D = reshape(num2cell(D, [1 2]), [], 1);
        end
    end
    assert(iscell(D) && isvector(D) && ~isempty(D), 'datareader:Trials', ...
        'Provide a nonempty vector of trial matrices.');
    D = D(:);
    n = size(D{1}, 1);
    assert(n > 0, 'datareader:Units', 'No neurons supplied.');
    for j = 1:numel(D)
        validateattributes(D{j}, {'numeric', 'logical'}, {'2d', 'real', 'finite', 'nonempty'});
        assert(size(D{j}, 1) == n && size(D{j}, 2) >= 2, 'datareader:TrialSize', ...
            'Every trial requires the same neurons and at least two time bins.');
        D{j} = full(double(D{j}));
        if strcmp(kind, 'counts')
            v = D{j}(:);
            assert(all(v >= 0 & abs(v-round(v)) < 1e-9), 'datareader:Counts', ...
                'Supply raw integer spike counts, not rates, transformed or smoothed observations.');
        end
    end
end

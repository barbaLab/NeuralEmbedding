function p = cvOptions(p)
% CVOPTIONS Shared explicit defaults for nested CV and dimension selection.
% Outer-fold fields apply only to crossValidate. selectDimension uses the
% inner-fold fields for training-only tuning, not performance estimation.
    if nargin < 1
        p = struct();
    end
    d = struct('outerFolds', 5, 'innerFolds', 3, 'seed', 1, 'foldMode', 'blocked', ...
        'groupIds', [], 'fitOptions', struct(), 'useParallel', false, 'outerFoldId', [], ...
        'splitRegistry', [], 'trialKeys', strings(0, 1));
    assert(isstruct(p) && isscalar(p), 'embedding:CVOptions', 'Options must be a scalar struct.');
    unknown = setdiff(fieldnames(p), [fieldnames(d);{'performance'}]);
    assert(isempty(unknown), 'embedding:CVOptions', 'Unknown CV options: %s', strjoin(unknown, ', '));
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    for f = ["outerFolds", "innerFolds"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'real', 'finite', 'integer', '>=', 2});
    end
    validateattributes(p.seed, {'numeric'}, {'scalar', 'real', 'finite', 'integer', 'nonnegative', '<=', 2^32-1});
    p.foldMode = validatestring(p.foldMode, {'blocked', 'random'});
    assert((isnumeric(p.useParallel) || islogical(p.useParallel)) && isscalar(p.useParallel) && ...
        isreal(p.useParallel) && ismember(p.useParallel, ...
            [0 1]), 'embedding:CVOptions', 'useParallel must be scalar true/false.');
    if isfield(p, 'performance')
        p.performance = performance.backends(p.performance);
    end
    p.useParallel = logical(p.useParallel);
    p.fitOptions = embedding.options(p.fitOptions);
end

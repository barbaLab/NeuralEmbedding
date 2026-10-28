function id = folds(n, k, seed, mode, groups)
%FOLDS Assign whole-trial groups to cross-validation folds.
%
%   DESCRIPTION
%       Ensures that trials belonging to the same group always land in
%       the same fold. Blocked folds respect the natural trial ordering
%       (e.g., interleaved blocks of conditions).
%
%   INPUTS:
%       n      — number of trials
%       k      — number of folds (integer >= 2)
%       seed   — random seed for 'random' mode
%       mode   — 'random' or 'blocked'
%       groups — (optional) group ID for each trial; defaults to 1:n
%
%   OUTPUTS:
%       id — vector of fold assignments (length n)
%
%   DETAILS
%       - 'random' : random permutation of groups into folds.
%       - 'blocked': groups are split in their natural order.
%       - Requires at least k independent groups.
%
%   USAGE:
%       id = folds(n, k, seed, mode, groups);

scope=performance.recordStage('fold generation'); %#ok<NASGU>
    if nargin < 5 || isempty(groups)
        groups = (1:n)';
    end

    assert(numel(groups) == n, ...
        'embedding:Groups', 'One group ID is required per trial.');

    if isnumeric(groups), assert(isreal(groups) && all(isfinite(groups(:))),'embedding:Groups','Group IDs must be finite.'); end
    groups=string(groups(:));
    assert(~any(ismissing(groups) | strlength(strtrim(groups))==0),'embedding:Groups','Group IDs must be nonmissing.');
    [~, ~, g] = unique(groups, 'stable');
    ng = max(g);

    assert(k >= 2 && k <= ng && k == fix(k), ...
        'embedding:Folds', 'Need at least k independent trial groups.');

    switch lower(mode)
        case 'random'
            stream   = RandStream('mt19937ar', 'Seed', seed);
            order    = randperm(stream, ng);
            fold     = zeros(ng, 1);
            fold(order) = mod(0:ng - 1, k) + 1;

        case 'blocked'
            fold = min(k, ceil((1:ng)' * k / ng));

        otherwise
            error('embedding:Folds', 'foldMode must be random or blocked.');
    end

    id = fold(g);
end

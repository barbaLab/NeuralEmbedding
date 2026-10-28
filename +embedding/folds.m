function id = folds(n, k, seed, mode, groups)
% FOLDS Assign whole trial groups to one of K validation folds.
%   id = embedding.folds(n, k, seed, mode, groups) returns an n-by-1
%   assignment. Omitted or empty groups defaults to one group per trial.
%   There must be at least k distinct groups, and k must be an integer >= 2.
%
%   'blocked' partitions groups by their first appearance in the input.
%   It does not verify chronology. 'random' permutes groups using a local
%   seeded stream, without changing the caller's global random stream.

    scope = performance.recordStage('fold generation');  %#ok<NASGU>
    if nargin < 5 || isempty(groups)
        groups = (1:n)';
    end

    assert(numel(groups) == n, ...
        'embedding:Groups', 'One group ID is required per trial.');

    if isnumeric(groups)
        assert(isreal(groups) && all(isfinite(groups(:))), 'embedding:Groups', 'Group IDs must be finite.');
    end
    groups = string(groups(:));
    assert(~any(ismissing(groups) | strlength(strtrim(groups)) == 0), 'embedding:Groups', ...
        'Group IDs must be nonmissing.');
    [~, ~, g] = unique(groups, 'stable');
    ng = max(g);

    assert(k >= 2 && k <= ng && k == fix(k), ...
        'embedding:Folds', 'Need at least k independent trial groups.');

    switch lower(mode)
        case 'random'
            stream = RandStream('mt19937ar', 'Seed', seed);
            order = randperm(stream, ng);
            fold = zeros(ng, 1);
            fold(order) = mod(0:ng - 1, k) + 1;

        case 'blocked'
            fold = min(k, ceil((1:ng)' * k / ng));

        otherwise
            error('embedding:Folds', 'foldMode must be random or blocked.');
    end

    id = fold(g);
end

function [indices, selectedDistances] = exactNeighbors(distances, originalTrialIDs, K, policy)
% EXACTNEIGHBORS Exact bounded top-K with the reference stable tie convention.
%   Input order is canonical point-ID order. Equal distances retain that
%   order. 'distinctTrial' first retains the closest point from each original
%   trial, resolving within-trial ties by the same canonical point order.
%
%   Candidate eligibility and CandidateCount are computed by the caller
%   before reduction; this helper must not change either scientific policy.
    distances = distances(:);
    source = (1:numel(distances))';
    policy = validatestring(policy, {'point', 'distinctTrial'});
    if strcmp(policy, 'distinctTrial') && ~isempty(source)
        [~, ~, group] = unique(string(originalTrialIDs(:)), 'stable');
        minimum = accumarray(group, distances, [], @min);
        tied = find(distances == minimum(group));
        winners = accumarray(group(tied), tied, [], @min);
        source = sort(winners);  % original order is the reference tie-breaker
    end
    if numel(source) < K
        indices = [];
        selectedDistances = [];
        return
    end
    values = distances(source);
    smallest = mink(values, K);
    boundary = max(smallest);
    below = find(values < boundary);
    ties = find(values == boundary);
    keep = [below;ties(1:K-numel(below))];
    ordered = sortrows([values(keep), source(keep)], [1 2]);
    selectedDistances = ordered(:, 1);
    indices = ordered(:, 2);
end

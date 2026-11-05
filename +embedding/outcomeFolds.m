function [id, K] = outcomeFolds(T, groups, requested, seed, options)
% OUTCOMEFOLDS Allocate independent groups with explicit outcome coverage.
%   Success/Failure describe attempted reaches. Single-condition CV is valid
%   but distinct. Mixed sessions with fewer than two minority groups are
%   unsupported unless OutcomeFallback explicitly permits grouped CV.
    labels = unique(T.trial_outcome);
    assert(all(ismember(labels, ["Success", "Failure"])), ...
        'embedding:Outcome', 'Outcome CV requires known attempted-reach outcomes.');
    [keys, ~, g] = unique(groups);
    ng = numel(keys);
    present = false(ng, numel(labels));
    for j = 1:ng
        present(j, :) = ismember(labels, T.trial_outcome(g == j));
    end
    K = min(requested, floor(ng/options.MinTestGroups));
    mixed = numel(labels) == 2;
    if mixed
        K = min(K, min(sum(present, 1)));
    end
    id = zeros(height(T), 1);
    stream = RandStream('mt19937ar', 'Seed', seed);
    while K >= 2
        % Mixed groups seed both outcomes; each pure class then fills gaps.
        fold = zeros(ng, 1);
        sizes = zeros(K, 1);
        coverage = zeros(K, numel(labels));
        order = find(sum(present, 2) == numel(labels));
        order = order(randperm(stream, numel(order)));
        remaining = setdiff((1:ng)', order, 'stable');
        remaining = remaining(randperm(stream, numel(remaining)));
        order = [order; remaining];
        for j = order'
            deficit = sum(coverage(:, present(j, :)) == 0, 2);
            candidates = find(deficit == max(deficit));
            candidates = candidates(sizes(candidates) == min(sizes(candidates)));
            f = candidates(randi(stream, numel(candidates)));
            fold(j) = f;
            sizes(f) = sizes(f)+1;
            coverage(f, :) = coverage(f, :)+present(j, :);
        end
        if all(sizes >= options.MinTestGroups & ng-sizes >= options.MinTrainGroups) && ...
                all(coverage > 0, 'all') && all(sum(present, 1)-coverage > 0, 'all')
            id = fold(g);
            return;
        end
        K = K-1;
    end
    K = 0;
    if strcmp(options.OutcomeFallback, 'grouped')
        K = min(requested, floor(ng/options.MinTestGroups));
        while K >= 2
            fold = zeros(ng, 1);
            fold(randperm(stream, ng)) = mod((0:ng-1)', K)+1;
            sizes = accumarray(fold, 1, [K 1]);
            if all(sizes >= options.MinTestGroups & ng-sizes >= options.MinTrainGroups)
                id = fold(g);
                return;
            end
            K = K-1;
        end
        K = 0;
    end
end

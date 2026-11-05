function T = mergeOverlapGroups(T)
% MERGEOVERLAPGROUPS Union trial identities, declared groups and actual overlaps.
%   Known absolute half-open windows define dependence, never extra samples.
%   Missing times leave supplied groups intact; verification flags persist.
    n = height(T);
    labels = (1:n)';
    for j = 1:n
        overlap = T.window_start_time < T.window_end_time(j) & ...
            T.window_end_time > T.window_start_time(j);
        linked = T.original_trial_id == T.original_trial_id(j) | ...
            T.trial_group_id == T.trial_group_id(j) | overlap;
        old = unique(labels(linked));
        labels(ismember(labels, old)) = min(old);
    end
    T.trial_group_id = T.sample_id(labels);
end

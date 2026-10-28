function shifted = eventShift(view, seed)
% EVENTSHIFT Task-locking null: one circular time offset per trial group.
%   All neurons/areas in a group share its offset, preserving instantaneous
%   population structure and dependence between repeated windows. This is
%   distinct from a cross-area trial-pair permutation. Zero offset is part
%   of the uniform null; no outcome sorting or phase-dependent tuning occurs.
    r = embedding.splitRegistry(view.manifest, struct('AllowProvisional', true, 'Seed', seed));
    assert(r.outerFolds >= 2, 'metrics:NullSupport', 'Independent trial groups are required.');
    [~, ix] = ismember(view.trialKeys, r.manifest.sample_id);
    group = r.groups(ix);
    stream = RandStream('mt19937ar', 'Seed', seed);
    shifted = view;
    for g = unique(group)'
        rows = find(group == g);
        bins = size(view.counts{rows(1)}, 2);
        offset = randi(stream, bins)-1;
        for j = rows'
            shifted.counts{j} = circshift(view.counts{j}, [0 offset]);
        end
    end
    shifted.nullId = "event_shift_preserve_population";
    shifted.nullSeed = seed;
end

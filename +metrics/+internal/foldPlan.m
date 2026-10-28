function [id, manifest, groups] = foldPlan(in, k, seed, mode, explicit)
% FOLDPLAN Union original identity and supplied dependence groups.
    if nargin < 5
        explicit = [];
    end
    n = numel(in.trials);
    tab = metrics.internal.idTable(in, (1:n)');
    original = tab.AnimalID+"/"+tab.SessionID+"/"+tab.OriginalTrialID;
    acquisition = tab.AnimalID+"/"+tab.SessionID+"/"+string({in.trials.GroupID})';
    parent = 1:n;
    for a = 1:n
        for b = a+1:n
            if original(a) == original(b) || acquisition(a) == acquisition(b)
                ra = root(parent, a);
                rb = root(parent, b);
                parent(rb) = ra;
            end
        end
    end
    for a = 1:n
        parent(a) = root(parent, a);
    end
    [~, ~, groups] = unique(parent, 'stable');
    if isempty(explicit)
        order = (1:n)';
        if strcmp(mode, 'random')
            [~, order] = sort(original+"/"+tab.TrialID);
        end
        z = embedding.folds(n, k, seed, mode, groups(order));
        id = zeros(n, 1);
        id(order) = z;
    elseif istable(explicit)
        required = {'AnimalID', 'SessionID', 'TrialID', 'Fold'};
        assert(all(ismember(required, explicit.Properties.VariableNames)), 'metrics:Folds', ...
            'Fold table is incomplete.');
        keys = string(explicit.AnimalID)+"/"+string(explicit.SessionID)+"/"+string(explicit.TrialID);
        assert(numel(unique(keys)) == numel(keys), 'metrics:Folds', 'Duplicate fold-manifest keys.');
        [ok, ix] = ismember(tab.AnimalID+"/"+tab.SessionID+"/"+tab.TrialID, keys);
        assert(all(ok), 'metrics:Folds', 'Fold table omits selected trials.');
        id = explicit.Fold(ix);
    else
        id = explicit(:);
        assert(numel(id) == n, 'metrics:Folds', 'One fold ID per selected trial required.');
    end
    assert(all(ismember(id, 1:k)) && numel(unique(id)) == k, 'metrics:Folds', ...
        'Fold IDs must cover all requested folds.');
    for g = unique(groups)'
        assert(numel(unique(id(groups == g))) == 1, 'metrics:Folds', ...
            'Original trials or dependent windows cross fold boundaries.');
    end
    manifest = tab;
    manifest.Group = groups;
    manifest.Fold = id;
    manifest.Seed = repmat(seed, n, 1);
    v = arrayfun(@(x)x.timeSeconds(1), in.trials);
    manifest.TimeStartSeconds = v(:);
    v = arrayfun(@(x)x.timeSeconds(end), in.trials);
    manifest.TimeEndSeconds = v(:);
end
function r = root(parent, r)
    while parent(r) ~= r
        r = parent(r);
    end
end

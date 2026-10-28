function [in, selection] = select(in, p)
    original = in.trials;
    keep = true(numel(original), 1);
    if strlength(string(p.ConditionID)) > 0
        keep = string({original.ConditionID})' == string(p.ConditionID);
    end
    assert(any(keep), 'metrics:Insufficient', 'No trials in requested condition.');
    in.trials = in.trials(keep);
    for f = ["rawCounts", "observations"]
        if isfield(in, f)
            in.(f) = in.(f)(keep);
        end
    end
    if ~isempty(p.Dimensions)
        validateattributes(p.Dimensions, {'numeric'}, {'integer', 'positive', 'vector'});
        assert(max(p.Dimensions) <= size(in.trials(1).Z, 2) && numel(unique(p.Dimensions)) == numel(p.Dimensions), ...
            'metrics:Dimensions', 'Invalid retained dimensions.');
        for j = 1:numel(in.trials)
            in.trials(j).Z = in.trials(j).Z(:, p.Dimensions);
        end
    end
    selection = struct('includedTrialIDs', string({in.trials.TrialID})', 'excludedTrialIDs', string({original(~keep).TrialID})', ...
        'OriginalTrialIDs', string({in.trials.OriginalTrialID})', 'Window', p.Window, 'Dimensions', p.Dimensions, ...
        'ConditionID', p.ConditionID, 'PoolConditions', p.PoolConditions, 'inputSelection', in.selection);
    in.selection = selection;
end

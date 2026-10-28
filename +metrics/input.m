function in = input(Z, timeSeconds, meta)
% INPUT Canonical trajectories: cells of TIME x DIMENSION, seconds per trial.
% Required metadata: AnimalID, SessionID, Phase, Area, ConditionID, TrialID.
% OriginalTrialID defaults explicitly to TrialID (no bootstrap duplication).
    if nargin < 3
        meta = struct();
    end
    assert(iscell(Z) && ~isempty(Z), 'metrics:Input', 'Z must be nonempty time x dimension trial cells.');
    Z = Z(:);
    n = numel(Z);
    required = {'AnimalID', 'SessionID', 'Phase', 'Area', 'ConditionID', 'TrialID', 'coordinates', ...
        'preprocessing'};
    assert(all(isfield(meta, required)), 'metrics:Metadata', ...
        'Supply IDs, Phase, Area, coordinates and preprocessing explicitly.');
    if ~iscell(timeSeconds)
        timeSeconds = repmat({timeSeconds(:)}, n, 1);
    end
    assert(numel(timeSeconds) == n, 'metrics:Time', 'One time vector per trial is required.');
    in = struct('schemaVersion', 1, 'trials', struct([]), 'unitIDs', strings(0, 1), 'model', [], ...
        'preprocessing', meta.preprocessing, 'coordinates', meta.coordinates, 'selection', struct(), ...
        'fitTrialIDs', strings(0, 1), 'metadata', rmfield(meta, intersect(fieldnames(meta), ...
        {'coordinates', 'preprocessing', 'model', 'rawCounts', 'observations', 'valid', 'TaskEpoch', ...
            'events', 'selection'})));
    ids = {'AnimalID', 'SessionID', 'Phase', 'ConditionID', 'TrialID', 'OriginalTrialID', 'GroupID', 'Outcome'};
    for k = 1:numel(ids)
        f = ids{k};
        if ~isfield(meta, f)
            if ismember(f, {'OriginalTrialID', 'GroupID'})
                meta.(f) = meta.TrialID;
            else
                meta.(f) = repmat("unspecified", n, 1);
            end
        end
        v = string(meta.(f));
        if isscalar(v)
            v = repmat(v, n, 1);
        end
        assert(numel(v) == n, 'metrics:Metadata', '%s must be scalar or one ID per trial.', f);
        meta.(f) = v(:);
    end
    for r = 1:n
        tr = struct('Z', double(Z{r}), 'timeSeconds', double(timeSeconds{r}(:)), ...
            'valid', true(size(Z{r}, 1), 1), 'events', struct([]), 'TaskEpoch', strings(0, 1));
        for k = 1:numel(ids)
            tr.(ids{k}) = meta.(ids{k})(r);
        end
        if isfield(meta, 'valid')
            tr.valid = meta.valid{r}(:);
        end
        if isfield(meta, 'TaskEpoch')
            tr.TaskEpoch = string(meta.TaskEpoch{r}(:));
        end
        if isfield(meta, 'events')
            tr.events = meta.events{r};
        end
        if r == 1
            in.trials = tr;
        else
            in.trials(r, 1) = tr;
        end
    end
    for f = ["unitIDs", "model", "fitTrialIDs", "rawCounts", "observations", "selection"]
        if isfield(meta, f)
            in.(f) = meta.(f);
        end
    end
    in = metrics.internal.validateInput(in);
end

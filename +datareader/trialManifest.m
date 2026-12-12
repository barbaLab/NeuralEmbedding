function T = trialManifest(T)
% TRIALMANIFEST Validate the full source population, without selecting rows.
%   T = datareader.trialManifest(T) accepts a table, one row per source
%   trial/window. SAMPLE_ID distinguishes multiple windows of one physical
%   ORIGINAL_TRIAL_ID; dependence groups will union both identities. Missing
%   provenance is the string "unknown", never an implicit assertion of truth.
%   SOURCE_INDEX is the exact saved tensor index (NaN for unavailable rows).
%   PHASE is any nonempty label, constant within a session. When areas were
%   recorded as separate tensors, column <area>_source_trial_key (lower-case
%   area label, made a valid name) gives each sample's key in that area's
%   tensor; see datareader.sessionAreas.
%
%   Verified flags require evidence. Source adapters own outcome mapping;
%   this generic validator never guesses Success from an arbitrary label.
%   See also datareader.auditProvenance, embedding.splitRegistry.
    assert(istable(T) && height(T) > 0, 'datareader:Manifest', 'Supply a nonempty trial table.');
    required = ["animal_id", "session_id", "phase", "original_trial_id", ...
        "trial_group_id", "trial_outcome", "selected_for_neural", "source_index"];
    assert(all(ismember(required, string(T.Properties.VariableNames))), ...
        'datareader:Manifest', 'Required trial identity/selection columns are missing.');
    n = height(T);
    for f = ["animal_id", "session_id", "phase", "original_trial_id", "trial_group_id", "trial_outcome"]
        T.(f) = string(T.(f));
        assert(iscolumn(T.(f)) && all(~ismissing(T.(f)) & strlength(strtrim(T.(f))) > 0), ...
            'datareader:Manifest', 'Missing or malformed %s.', f);
    end
    assert(all(ismember(T.trial_outcome, ["Success", "Failure", "NoAttempt", "Unknown"])), ...
        'datareader:Outcome', 'Map outcomes explicitly to Success/Failure/NoAttempt/Unknown.');
    assert(islogical(T.selected_for_neural) && iscolumn(T.selected_for_neural), ...
        'datareader:Selection', 'selected_for_neural must be a logical column.');
    assert(isnumeric(T.source_index) && iscolumn(T.source_index) && ...
        all(isnan(T.source_index) | (isfinite(T.source_index) & T.source_index >= 1 & T.source_index == fix(T.source_index))), ...
        'datareader:SourceIndex', 'Source indices are positive integers or explicit NaN.');
    assert(all(isfinite(T.source_index(T.selected_for_neural))), 'datareader:SourceIndex', ...
        'Selected tensors need exact source indices.');
    assert(~any(T.selected_for_neural & T.trial_outcome == "NoAttempt"), ...
        'datareader:NoAttempt', 'NoAttempt cannot enter a grasp-aligned tensor.');
    % Missing evidence stays explicit; filling metadata does not validate it.
    defaults = struct('sample_id', T.original_trial_id, 'selection_reason', repmat("unspecified", n, 1), ...
        'identity_verified', repmat("unknown", n, 1), 'identity_evidence', repmat("", n, 1), ...
        'chronology_verified', repmat("unknown", n, 1), 'chronology_evidence', repmat("", n, 1), ...
        'overlap_verified', repmat("unknown", n, 1), 'overlap_evidence', repmat("", n, 1), ...
        'sync_verified', repmat("unknown", n, 1), 'sync_evidence', repmat("", n, 1), ...
        'acquisition_index', nan(n, 1), 'absolute_start_time', nan(n, 1), ...
        'window_start_time', nan(n, 1), 'window_end_time', nan(n, 1), ...
        'grasp_time', nan(n, 1), 'reach_onset', nan(n, 1), 'contact_time', nan(n, 1), ...
        'retraction_time', nan(n, 1), 'event_evidence', repmat("", n, 1), ...
        'acquisition_batch', repmat("unknown", n, 1), 'alignment_event', repmat("unknown", n, 1), ...
        'sampling_rate', nan(n, 1), 'bin_edges', {repmat({[]}, n, 1)}, 'source', repmat("unknown", n, 1));
    for f = string(fieldnames(defaults))'
        if ~ismember(f, string(T.Properties.VariableNames))
            T.(f) = defaults.(f);
        end
    end
    names = string(T.Properties.VariableNames);
    keyColumns = names(endsWith(names, "_source_trial_key"));
    for f = ["sample_id", "selection_reason", "identity_evidence", "chronology_evidence", ...
        "overlap_evidence", "sync_evidence", keyColumns, ...
        "acquisition_batch", "alignment_event", "source", "event_evidence"]
        T.(f) = string(T.(f));
        assert(iscolumn(T.(f)) && ~any(ismissing(T.(f))), 'datareader:Manifest', 'Malformed %s.', f);
    end
    assert(all(strlength(T.sample_id) > 0), 'datareader:Manifest', 'Empty sample key.');
    scope = T.animal_id+"/"+T.session_id;
    keys = scope+"/"+T.sample_id;
    assert(numel(unique(keys)) == n, 'datareader:DuplicateTrial', 'Duplicate source sample keys.');
    for s = unique(scope)'
        z = scope == s;
        assert(isscalar(unique(T.phase(z))), 'datareader:Phase', 'A session has multiple phases.');
        finite = z & isfinite(T.source_index);
        assert(numel(unique(T.source_index(finite))) == sum(finite), ...
            'datareader:DuplicateTrial', 'Source tensor indices must be unique per session.');
        for f = keyColumns
            mapped = z & strlength(T.(f)) > 0;
            assert(numel(unique(T.(f)(mapped))) == sum(mapped), ...
                'datareader:DuplicateTrial', 'An area tensor cannot map to two source sample keys.');
        end
    end
    for key = unique(scope+"/"+T.original_trial_id)'
        z = (scope+"/"+T.original_trial_id) == key;
        assert(isscalar(unique(T.trial_outcome(z))), 'datareader:Outcome', ...
            'Windows from one physical trial have contradictory outcomes.');
    end
    for f = ["identity", "chronology", "overlap", "sync"]
        flag = f+"_verified";
        evidence = f+"_evidence";
        v = T.(flag);
        if islogical(v)
            v = string(v);
        end
        v = lower(string(v));
        assert(iscolumn(v) && all(ismember(v, ["true", "false", "unknown"])), ...
            'datareader:Provenance', '%s must be true, false or unknown.', flag);
        assert(all(strlength(strtrim(T.(evidence)(v == "true"))) > 0), ...
            'datareader:Evidence', 'Verified %s requires explicit evidence.', f);
        T.(flag) = v;
    end
    for f = ["acquisition_index", "absolute_start_time", "window_start_time", "window_end_time", ...
        "grasp_time", "reach_onset", "contact_time", "retraction_time", "sampling_rate"]
        assert(isnumeric(T.(f)) && iscolumn(T.(f)) && all(isfinite(T.(f)) | isnan(T.(f))), ...
            'datareader:Manifest', '%s must be numeric with explicit NaN for missing.', f);
    end
    assert(all(isfinite(T.acquisition_index(T.chronology_verified == "true"))), ...
        'datareader:Chronology', 'Verified chronology requires actual acquisition indices.');
    assert(iscell(T.bin_edges) && iscolumn(T.bin_edges), 'datareader:Bins', 'bin_edges must be a cell column.');
end

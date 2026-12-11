function sessions = splitSessions(sessions, cfg)
% splitSessions Map explicit per-session splits onto the selected trial order.
%   Registry populations must match exactly; sampling never edits or rebuilds
%   an audited registry. Plain group labels remain provisional provenance.
    splits = cfg.splits;
    if ~isempty(splits)
        allowed = {'animal', 'session', 'trialIds', 'trialKeys', 'splitRegistry', 'outerFoldId'};
        assert(all(isfield(splits, {'animal', 'session'})) && ...
            isempty(setdiff(fieldnames(splits), allowed)), ...
            'execution:Splits', 'Use keyed animal/session split records; see help execution.config.');
        keys = table(string({splits.animal})', string({splits.session})');
        assert(height(unique(keys)) == numel(splits), ...
            'execution:Splits', 'Duplicate animal/session split records.');
    end
    used = false(numel(splits), 1);
    for ii = 1:numel(sessions)
        s = sessions(ii);
        opt = struct('outerFoldId', [], 'splitRegistry', [], 'trialKeys', strings(0, 1));
        match = [];
        if ~isempty(splits)
            match = find(string({splits.animal}) == string(s.animal) & ...
                string({splits.session}) == string(s.session));
        end
        if ~isempty(match)
            used(match) = true;
            row = splits(match);
            sourceIds = s.trialIds;
            if isfield(row, 'trialIds') && ~isempty(row.trialIds)
                sourceIds = string(row.trialIds(:));
            end
            [found, positions] = ismember(string(s.trialIds(:)), string(sourceIds(:)));
            assert(all(found) && numel(unique(sourceIds)) == numel(sourceIds), ...
                'execution:Splits', 'Unmapped or duplicate split trial IDs.');
            for field = ["outerFoldId", "trialKeys"]
                if isfield(row, field) && ~isempty(row.(field))
                    assert(numel(row.(field)) == numel(sourceIds), ...
                        'execution:Splits', 'Split arrays must match their trialIds.');
                    values = row.(field);
                    opt.(field) = reshape(values(positions), [], 1);
                end
            end
            if isfield(row, 'splitRegistry')
                opt.splitRegistry = row.splitRegistry;
            end
        end
        status = "provisional";
        caveat = "Acquisition overlap and chronological order are unverified; row IDs do not establish independence.";
        if ~isempty(opt.splitRegistry)
            assert(isempty(opt.outerFoldId), 'execution:Splits', 'Use a registry or explicit outer IDs, not both.');
            if isempty(opt.trialKeys)
                opt.trialKeys = string(s.trialIds(:));
            end
            embedding.internal.registryFolds(opt.splitRegistry, opt.trialKeys);
            manifest = opt.splitRegistry.manifest;
            assert(all(string(manifest.animal_id) == string(s.animal)) && ...
                all(string(manifest.session_id) == string(s.session)), ...
                'execution:Splits', 'Registry animal/session identity differs from this session.');
            % Preserve source group labels in population identity. The registry's
            % audited groups remain the CV grouping, retained in cv.options.
            status = string(opt.splitRegistry.status);
            caveat = string(opt.splitRegistry.reason);
            if status == "validated"
                caveat = "";
            end
        else
            assert(strlength(cfg.foldMode) > 0 || ~isempty(opt.outerFoldId), ...
                'execution:SplitPolicy', 'Specify random/blocked folds or a split record for every session.');
            if ~isempty(opt.outerFoldId)
                id = opt.outerFoldId(:);
                assert(isnumeric(id) && all(isfinite(id)) && ...
                    all(ismember(id, 1:cfg.outerFolds)) && numel(unique(id)) == cfg.outerFolds, ...
                    'execution:Splits', 'Explicit outer IDs must contain all configured folds.');
                groups = string(s.groupIds(:));
                for group = unique(groups)'
                    assert(numel(unique(id(groups == group))) == 1, ...
                        'execution:Splits', 'Dependent trials cross explicit outer folds.');
                end
            end
        end
        assert(~strcmp(cfg.provenancePolicy, 'verified') || status == "validated", ...
            'execution:Provenance', 'Verified mode requires a validated split registry for every session.');
        % embedding.crossValidate names registry keys trialIds.
        sessions(ii).cv = struct('outerFoldId', opt.outerFoldId, 'splitRegistry', {opt.splitRegistry}, ...
            'trialIds', opt.trialKeys);
        sessions(ii).provenanceStatus = status;
        sessions(ii).validationCaveat = caveat;
    end
    assert(all(used), 'execution:Splits', 'Some split records do not match a selected session.');
end

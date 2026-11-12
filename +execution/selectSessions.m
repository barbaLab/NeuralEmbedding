function [sessions, audit] = selectSessions(sessions, cfg)
% selectSessions Validate sessions, then record explicit unit/trial sampling.
%   Matching is within animals only and is disabled by generic defaults.
%   IDs retain first-session unit order and original trial order. A local
%   seeded stream selects trials; no fitted state or global RNG is used.
    required = {'animal', 'session', 'phase', 'counts', 'time', 'binWidthMs', ...
        'unitIds', 'area', 'trialIds', 'groupIds'};
    assert(isstruct(sessions) && ~isempty(sessions) && all(isfield(sessions, required)), ...
        'execution:Sessions', 'Provide count sessions with explicit time, animal/session and unit/trial/group IDs.');
    sessions = sessions(:);
    if ~isempty(cfg.animals)
        sessions = sessions(ismember(string({sessions.animal}), cfg.animals));
    end
    assert(~isempty(sessions), 'execution:Sessions', 'No selected sessions.');
    for ii = 1:numel(sessions)
        s = sessions(ii);
        assert(abs(s.binWidthMs-cfg.binWidthMs) < 1e-8, ...
            'execution:BinWidth', 'Session and configuration bin widths differ.');
        p = struct('time', {s.time}, 'fs', 1000/s.binWidthMs, ...
            'unitIds', s.unitIds, 'area', s.area, 'trialIds', s.trialIds, ...
            'groupIds', s.groupIds, 'animal', s.animal, 'session', s.session);
        if isfield(s, 'conditions') && ~isempty(s.conditions)
            p.condition = s.conditions;
        end
        normalized = datareader.read(s.counts, p);
        for field = ["animal", "session", "unitIds", "area", "trialIds", "groupIds", "counts", "time"]
            sessions(ii).(field) = normalized.(field);
        end
        sessions(ii).conditions = normalized.condition;
        phase = string(s.phase);
        assert(isscalar(phase) && ~ismissing(phase), ...
            'execution:Phase', 'Session phase must be scalar text.');
        sessions(ii).phase = phase;
    end
    keys = table(string({sessions.animal})', string({sessions.session})');
    assert(height(unique(keys)) == numel(sessions), ...
        'execution:Sessions', 'Duplicate animal/session keys.');
    assert(cfg.seed+numel(sessions) <= 2^32-1, ...
        'execution:Seed', 'Seed plus session offsets exceeds the supported stream range.');

    audit = repmat(struct('animal', "", 'session', "", 'originalTrialIds', [], ...
        'selectedTrialIds', [], 'originalUnitIds', [], 'selectedUnitIds', []), numel(sessions), 1);
    stream = RandStream('mt19937ar', 'Seed', cfg.seed);
    animals = unique(string({sessions.animal}), 'stable');
    for animal = animals
        indices = find(string({sessions.animal}) == animal);
        ids = sessions(indices(1)).unitIds;
        if cfg.matchUnits
            for ii = indices(2:end)
                ids = intersect(ids, sessions(ii).unitIds, 'stable');
            end
            assert(~isempty(ids), 'execution:MatchedUnits', 'No common unit IDs for %s.', animal);
        end
        eligible = cell(numel(indices), 1);
        for kk = 1:numel(indices)
            s = sessions(indices(kk));
            eligible{kk} = true(numel(s.counts), 1);
            if ~isempty(cfg.conditions)
                eligible{kk} = ismember(s.conditions, cfg.conditions);
            end
            assert(any(eligible{kk}), 'execution:Trials', ...
                'No requested conditions in %s/%s.', s.animal, s.session);
        end
        nMatched = min(cellfun(@nnz, eligible));
        referenceAreas = strings(0, 1);
        for kk = 1:numel(indices)
            ii = indices(kk);
            s = sessions(ii);
            originalTrials = s.trialIds;
            originalUnits = s.unitIds;
            if cfg.matchUnits
                [~, units] = ismember(ids, s.unitIds);
                s.counts = cellfun(@(x)x(units, :), s.counts, 'UniformOutput', false);
                s.unitIds = ids;
                s.area = s.area(units);
                if kk == 1
                    referenceAreas = s.area;
                end
                assert(isequal(s.area, referenceAreas), ...
                    'execution:UnitArea', 'Matched unit areas differ across sessions for %s.', animal);
            end
            candidates = find(eligible{kk});
            nTrials = min(numel(candidates), cfg.maxTrials);
            if cfg.matchTrialCounts
                nTrials = min(nTrials, nMatched);
            end
            chosen = sort(randperm(stream, numel(candidates), nTrials));
            selected = candidates(chosen);
            s.counts = s.counts(selected);
            s.time = s.time(selected);
            s.trialIds = s.trialIds(selected);
            s.groupIds = s.groupIds(selected);
            s.conditions = s.conditions(selected);
            if isfield(s, 'alignmentTimes') && ~isempty(s.alignmentTimes)
                s.alignmentTimes = s.alignmentTimes(selected);
            end
            sessions(ii) = s;
            audit(ii) = struct('animal', s.animal, 'session', s.session, ...
                'originalTrialIds', originalTrials, 'selectedTrialIds', s.trialIds, ...
                'originalUnitIds', originalUnits, 'selectedUnitIds', s.unitIds);
        end
    end
    execution.internal.assertValues(sessions);
end

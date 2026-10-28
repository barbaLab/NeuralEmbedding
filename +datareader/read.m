function out = read(input, p)
% READ Normalize count trials and metadata to one explicit input record.
% Numeric/cell input uses p for metadata. Struct input accepts counts OR
% data, plus canonical metadata names from datareader.options. A struct
% array represents trials; a scalar record may contain trial cells/3-D data.
% Conflicting metadata are rejected. Unit order is preserved, never inferred
% from labels or silently sorted. This function does not preprocess counts.
    if nargin < 2
        p = struct();
    end
    p = datareader.options(p);
    embedded = struct();
    if isstruct(input)
        assert(~isempty(input) && isvector(input), 'datareader:Input', ...
            'Use a nonempty vector of trial structs or one record.');
        known = [fieldnames(p); {'counts';'data';'schemaVersion';'sampleWidthMs';'nUnits';'nTrials';'trialLengths';'homogeneous';'provenance'}];
        unknown = setdiff(fieldnames(input), known);
        assert(isempty(unknown), 'datareader:InputFields', ...
            'Map acquisition-specific fields explicitly before reading: %s', strjoin(unknown, ', '));
        hasCounts = isfield(input, 'counts');
        hasData = isfield(input, 'data');
        assert(xor(hasCounts, hasData), 'datareader:Input', ...
            'Struct input requires exactly one of counts or data.');
        field = 'counts';
        if hasData
            field = 'data';
        end
        if isscalar(input)
            D = input.(field);
            for f = string(fieldnames(p))'
                if isfield(input, f)
                    embedded.(f) = input.(f);
                end
            end
        else
            D = {input.(field)}';
            for f = string(fieldnames(p))'
                if ~isfield(input, f)
                    continue;
                end
                values = {input.(f)};
                if f == "time"
                    embedded.time = values(:);
                elseif ismember(f, ["condition", "trialIds", "groupIds"])
                    for j = 1:numel(values)
                        assert(numel(string(values{j})) == 1, 'datareader:Metadata', ...
                            'One %s per trial is required.', f);
                    end
                    embedded.(f) = string(values(:));
                else
                    for j = 2:numel(values)
                        assert(equivalent(values{1}, values{j}, f), 'datareader:Metadata', ...
                            'Per-trial %s must agree in value and order.', f);
                    end
                    embedded.(f) = values{1};
                end
            end
        end
    else
        D = input;
    end
    D = datareader.trials(D);
    lengths = cellfun(@(x)size(x, 2), D);
    nt = numel(D);
    nu = size(D{1}, 1);
    for f = string(fieldnames(embedded))'
        value = embedded.(f);
        if ~provided(value)
            continue;
        end
        if provided(p.(f))
            if f == "time"
                same = isequal(timeCells(p.time, lengths), timeCells(value, lengths));
            else
                same = equivalent(p.(f), value, f);
            end
            assert(same, 'datareader:Conflict', 'Input and reader options disagree for %s.', f);
        else
            p.(f) = value;
        end
    end
    info = struct('timeSource', 'provided', 'sampleRateSource', 'provided', ...
        'unitIdsProvided', provided(p.unitIds), 'trialIdsProvided', provided(p.trialIds), ...
        'groupIdsProvided', provided(p.groupIds), 'areaProvided', provided(p.area), ...
        'conditionProvided', provided(p.condition), 'unitOrderPolicy', 'preserved input rows; matching not inferred');
    if isempty(p.time)
        if isempty(p.fs)
            p.fs = 1000;
            info.sampleRateSource = 'default1000Hz';
        end
        time = cellfun(@(x)(0:size(x, 2)-1)/p.fs, D, 'UniformOutput', false);
        info.timeSource = 'generatedFirstSampleAtZero';
    else
        time = timeCells(p.time, lengths);
        if isempty(p.fs)
            p.fs = 1/(time{1}(2)-time{1}(1));
            info.sampleRateSource = 'inferredFromTime';
        end
    end
    validateattributes(p.fs, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    step = 1/p.fs;
    for j = 1:nt
        assert(all(abs(diff(time{j})-step) <= max(1e-12, step*1e-8)), ...
            'datareader:Time', 'All trial time grids must have one uniform spacing consistent with fs.');
    end
    if ~provided(p.unitIds)
        p.unitIds = string((1:nu)');
    end
    if ~provided(p.trialIds)
        p.trialIds = "row"+string((1:nt)');
    end
    if ~provided(p.groupIds)
        p.groupIds = p.trialIds;
    end
    if ~provided(p.area)
        p.area = repmat("unspecified", nu, 1);
    end
    if ~provided(p.condition)
        p.condition = repmat("unspecified", nt, 1);
    end
    unitIds = labels(p.unitIds, nu, true, 'unitIds');
    trialIds = labels(p.trialIds, nt, true, 'trialIds');
    groupIds = labels(p.groupIds, nt, false, 'groupIds');
    area = labels(p.area, nu, false, 'area');
    condition = labels(p.condition, nt, false, 'condition');
    animal = string(p.animal);
    session = string(p.session);
    assert(isscalar(animal) && isscalar(session) && ~ismissing(animal) && ~ismissing(session), ...
        'datareader:Metadata', 'animal and session must be scalar text.');
    out = struct('schemaVersion', 1, 'counts', {D}, 'time', {time}, 'fs', p.fs, ...
        'sampleWidthMs', 1000/p.fs, 'unitIds', unitIds, 'area', area, 'condition', condition, ...
        'trialIds', trialIds, 'groupIds', groupIds, 'animal', animal, 'session', session, ...
        'nUnits', nu, 'nTrials', nt, 'trialLengths', lengths, ...
        'homogeneous', all(lengths == lengths(1)), 'provenance', info);
end
function tf = provided(v)
    tf = ~isempty(v);
    if tf && (isstring(v) || ischar(v)) && isscalar(string(v))
        tf = strlength(string(v)) > 0;
    end
end
function tf = equivalent(a, b, field)
    if field == "fs"
        tf = isequal(a, b);
        return;
    end
    a = string(a);
    b = string(b);
    tf = isequal(a(:), b(:));
end
function t = timeCells(t, lengths)
    if isnumeric(t)
        assert(isvector(t) && all(lengths == numel(t)), 'datareader:Time', ...
            'A shared time vector must match every trial; use cells for unequal lengths.');
        t = repmat({double(t(:)')}, numel(lengths), 1);
    else
        assert(iscell(t) && isvector(t) && numel(t) == numel(lengths), 'datareader:Time', ...
            'Provide one time vector per trial.');
        t = t(:);
    end
    for j = 1:numel(t)
        validateattributes(t{j}, {'numeric'}, {'vector', 'real', 'finite', 'nonempty'});
        assert(numel(t{j}) == lengths(j) && all(diff(t{j}(:)) > 0), 'datareader:Time', ...
            'Time must increase strictly and match the count columns.');
        t{j} = double(t{j}(:)');
    end
end
function v = labels(v, n, uniqueRequired, name)
    if isnumeric(v)
        assert(isreal(v) && all(isfinite(v(:))), 'datareader:Metadata', '%s must be finite.', name);
    end
    v = string(v);
    v = v(:);
    assert(numel(v) == n && ~any(ismissing(v) | strlength(strtrim(v)) == 0), ...
        'datareader:Metadata', 'Provide one nonmissing %s per corresponding row/trial.', name);
    if uniqueRequired
        assert(numel(unique(v)) == n, 'datareader:IDs', 'Duplicate %s.', name);
    end
end

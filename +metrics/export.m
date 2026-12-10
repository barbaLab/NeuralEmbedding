function manifest = export(results, directory)
% EXPORT Locked numerical results: MAT, standard JSON and long-form CSV.
% An existing nonempty directory is never silently overwritten.
    if ~iscell(results)
        results = {results};
    end
    directory = char(directory);
    if isfolder(directory)
        entries = dir(directory);
        entries = entries(~ismember({entries.name}, {'.', '..'}));
        assert(isempty(entries), 'metrics:LockedOutput', ...
            'Choose a new output directory; existing exports are locked.');
    else
        mkdir(directory);
    end
    manifest = struct('schemaVersion', 1, 'createdUTC', char(datetime('now', 'TimeZone', 'UTC')), ...
        'matlabVersion', version, 'platform', computer, 'sourceRevision', performance.sourceRevision(), ...
        'results', struct([]), 'nonfiniteJSONPolicy', 'NaN and Infinity serialize as standard JSON null; status explains undefined values');
    save(fullfile(directory, 'results.mat'), 'results', '-v7.3');
    summaries = {};
    for k = 1:numel(results)
        r = results{k};
        prefix = sprintf('%02d_%s', k, r.name);
        s = table(r.name, r.metricVersion, r.status, r.valid, r.value, r.primarySummary, r.units, r.evaluationScope, ...
            r.counts.animals, r.counts.sessions, r.counts.originalTrials, r.counts.trialCopies, r.counts.units, r.counts.dimensions, ...
            r.ConfigHash, r.FitHash, r.SourceDataHash, r.CacheKey, ...
            'VariableNames', {'Metric', 'MetricVersion', 'Status', 'Valid', 'Value', 'PrimarySummary', 'Units', 'EvaluationScope', ...
            'NAnimals', 'NSessions', 'NOriginalTrials', 'NTrialCopies', 'NUnits', 'NDimensions', 'ConfigHash', 'FitHash', 'SourceDataHash', 'CacheKey'});
        s.TrialPopulation = "selectedTrials";
        if isfield(r.metadata, 'TrialPopulation')
            s.TrialPopulation = string(r.metadata.TrialPopulation);
        end
        s.Variant = "";
        if isfield(r.parameters, 'Variant')
            s.Variant = string(r.parameters.Variant);
        end
        s.Target = "";
        if isfield(r.parameters, 'Target')
            s.Target = string(r.parameters.Target);
        end
        s.CoordinateSystem = string(r.coordinates.name);
        s.Summary = r.primarySummary;
        s.WindowStartSeconds = r.parameters.Window(1);
        s.WindowEndSeconds = r.parameters.Window(2);
        s.Normalization = string(r.parameters.Normalize);
        if r.name == "taskReliability"
            s.Normalization = string(r.normalization.mode);
        end
        summaries{k} = identify(s, r);  %#ok<AGROW>
        for field = ["byTrial", "byTime", "byUnit", "byFold", "byResample"]
            tab = identify(r.(field), r);
            tab.Metric = repmat(r.name, height(tab), 1);
            tab.MetricVersion = repmat(r.metricVersion, height(tab), 1);
            tab.Status = repmat(r.status, height(tab), 1);
            tab.CacheKey = repmat(r.CacheKey, height(tab), 1);
            writetable(flatten(tab), fullfile(directory, [prefix '_' char(field) '.csv']));
        end
        configuration = struct('parameters', r.parameters, 'coordinates', r.coordinates, 'normalization', r.normalization, ...
            'selection', r.selection, 'randomness', r.randomness, 'fitProvenance', r.fitProvenance, ...
            'metadata', r.metadata, 'counts', r.counts, 'diagnostics', r.diagnostics, 'warnings', r.warnings, ...
            'implementation', r.implementation, 'CacheKey', r.CacheKey);
        writeJSON(fullfile(directory, [prefix '_configuration.json']), configuration);
        item = struct('name', r.name, 'version', r.metricVersion, 'status', r.status, 'CacheKey', r.CacheKey);
        if k == 1
            manifest.results = item;
        else
            manifest.results(k) = item;
        end
    end
    writetable(vertcat(summaries{:}), fullfile(directory, 'summary.csv'));
    writeJSON(fullfile(directory, 'manifest.json'), manifest);
end
function tab = identify(tab, r)
    for field = ["AnimalID", "SessionID", "Phase", "Area", "ConditionID"]
        if ismember(field, string(tab.Properties.VariableNames))
            continue;
        end
        value = "unspecified";
        if isfield(r.metadata, field)
            value = join(unique(string(r.metadata.(field)(:))), "|");
        end
        tab.(field) = repmat(value, height(tab), 1);
    end
end
function t = flatten(t)
    for j = 1:width(t)
        x = t.(j);
        if iscell(x)
            t.(j) = string(cellfun(@(v)jsonencode(clean(v), 'ConvertInfAndNaN', true), x, 'UniformOutput', false));
        elseif isnumeric(x) && size(x, 2) > 1
            t.(j) = string(arrayfun(@(k)jsonencode(x(k, :), 'ConvertInfAndNaN', true), (1:size(x, 1))', ...
                'UniformOutput', false));
        end
    end
end
function writeJSON(path, value)
    text = jsonencode(clean(value), 'ConvertInfAndNaN', true, 'PrettyPrint', true);
    fid = fopen(path, 'w', 'n', 'UTF-8');
    assert(fid >= 0, 'metrics:Export', 'Cannot open output file.');
    c = onCleanup(@()fclose(fid)); fwrite(fid, text, 'char');  %#ok<NASGU>
end
function x = clean(x)
    if istable(x)
        x = table2struct(x);
    end
    if isstruct(x)
        fields = fieldnames(x);
        for k = 1:numel(x)
            for j = 1:numel(fields)
                x(k).(fields{j}) = clean(x(k).(fields{j}));
            end
        end
    elseif iscell(x)
        x = cellfun(@clean, x, 'UniformOutput', false);
    elseif isa(x, 'function_handle')
        x = func2str(x);
    end
end

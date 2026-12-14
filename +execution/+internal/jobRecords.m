function records = jobRecords(analysis, job, cfg)
% jobRecords The execution.record structs one count-population job produced.
%   RECORDS = jobRecords(ANALYSIS, JOB, CFG) turns the output of
%   execution.analyzeSessionArea into a cell column of records: one "cv"
%   record (payload: the full validation struct), one "model" record per
%   final fit (payload: struct with model and error; parent: the cv record)
%   and, when count diagnostics ran, one "metric" record (payload:
%   participationRatio and parallelAnalysis). A job that produced no
%   validation produces no records; its error stays in the job status.
%   Record options hold the configuration fields that are set, so a bare
%   configuration (no execution.config defaults) gives the same records as
%   one where those fields are absent.
    records = cell(0, 1);
    if ~isstruct(analysis.validation) || ~isfield(analysis.validation, 'summary')
        return;
    end
    source = struct('revision', job.SourceRevision, 'manifestHash', job.SourceHash);
    inputs = struct('population', analysis.population);
    selection = pick(cfg, ["window", "conditions"]);
    selection.phase = string(job.Phase);
    selection.trialIds = analysis.validation.trialIds;
    identity = {'Animal', string(job.Animal), 'Session', string(job.Session), 'Area', string(job.Area), ...
        'Inputs', inputs, 'Selection', selection, 'Seed', job.BaseSeed, 'Source', source};
    cvOptions = pick(cfg, ["methods", "dimensions", "outerFolds", "innerFolds", "foldMode", ...
        "fitOptions", "engineOptions"]);
    cvOptions.engine = string(analysis.engine);
    cv = execution.record("cv", analysis.validation, identity{:}, 'Options', cvOptions);
    records{end+1, 1} = cv;
    for method = string(fieldnames(analysis.models))'
        options = pick(cfg, "fitOptions");
        options.method = method;
        options.engine = string(analysis.engine);
        final = analysis.models.(method);
        if isfield(final, 'selection') && isfield(final.selection, 'dimension')
            options.dimension = final.selection.dimension;  % chosen by the flat CV run
        end
        records{end+1, 1} = execution.record("model", final, identity{:}, ...
            'Options', options, 'Parents', cv.id); %#ok<AGROW>
    end
    if ~isfield(cfg, 'diagnostics') || cfg.diagnostics  % the rule execution.countModels applies
        payload = struct('participationRatio', analysis.participationRatio, ...
            'parallelAnalysis', analysis.parallelAnalysis);
        options = pick(cfg, ["nShuffle", "null"]);
        options.metric = "countDiagnostics";
        records{end+1, 1} = execution.record("metric", payload, identity{:}, 'Options', options); %#ok<AGROW>
    end
end

function out = pick(cfg, names)
% The fields of CFG named in NAMES that are set, as a struct.
    out = struct();
    for name = names(isfield(cfg, names))
        out.(name) = cfg.(name);
    end
end

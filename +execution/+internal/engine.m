function e = engine(cfg)
% engine What one validateNE engine does at each step of a run.
%   E = engine(CFG) reads CFG.engine and returns a struct of handles:
%     prepare(input, cfg)        -> [sessions, audit, cfg]: the sessions the
%                                   jobs read, their selection audit and the
%                                   configuration with discovered defaults
%     jobs(session, j, cfg)      -> struct array (Area, Selection, MissingArea),
%                                   the jobs of session j in a fixed order
%     input(session, job)        -> the value a worker receives for the job
%     memory(session, cfg)       -> conservative bytes for one job
%     run(job, input, cfg)       -> [records, message, state, errorInfo]:
%                                   execution.record structs, error text and
%                                   'complete', 'failed' or 'skipped'
%     assemble(run, plan, sessions, cfg, outDir) -> run with engine outputs
%   E.label names a job's index within its session in job ids.
%
%   Engines:
%     a count callback (default execution.countModels): one job per session
%       and area; records "cv", "model" and "metric" (execution.internal.jobRecords);
%     "epochs": one job per session, population and fitting epoch; one
%       "epoch" record (execution.internal.epochJob);
%     "taskStructure": one job per session; one "taskStructure" record
%       (execution.internal.taskStructureJob) and the task-structure CSV tables.
%
%   See also validateNE, execution.config, execution.planJobs, execution.runOne.
    name = "execution.countModels";
    if isfield(cfg, 'engine')
        name = string(cfg.engine);
    end
    switch name
        case "epochs"
            e = struct('name', name, 'label', "job", 'prepare', @prepareManifests, ...
                'jobs', @epochJobs, 'input', @(session, ~)session, 'memory', @epochMemory, ...
                'run', @runEpoch, 'assemble', @(run, varargin)run);
        case "taskStructure"
            e = struct('name', name, 'label', "job", 'prepare', @prepareManifests, ...
                'jobs', @taskJobs, 'input', @(session, ~)session, 'memory', @performance.estimateMemory, ...
                'run', @runTask, 'assemble', @exportTaskTables);
        otherwise
            e = struct('name', name, 'label', "area", 'prepare', @prepareCounts, ...
                'jobs', @countJobs, 'input', @(session, job)execution.internal.areaSession(session, job.Area), ...
                'memory', @performance.estimateMemory, 'run', @runCount, 'assemble', @(run, varargin)run);
    end
end

%% Count callbacks: one job per session and area

function [sessions, audit, cfg] = prepareCounts(input, cfg)
% prepareCounts Extract raw counts, record explicit sampling and discover areas.
    if isa(input, 'NeuralEmbedding') || iscell(input)
        sessions = extract.fromNE(input, struct('binWidthMs', cfg.binWidthMs, ...
            'window', cfg.window, 'animals', cfg.animals));
    else
        assert(isstruct(input), 'execution:Input', 'Supply NeuralEmbedding objects or normalized sessions.');
        assert(isempty(cfg.window), 'execution:Window', ...
            'Normalized sessions already carry their time window; set cfg.window=[] before validation.');
        sessions = input;
    end
    [sessions, audit] = execution.selectSessions(sessions, cfg);
    sessions = execution.splitSessions(sessions, cfg);
    if isempty(cfg.areas)
        cfg.areas = unique(vertcat(sessions.area), 'stable')';
    end
end

function specs = countJobs(session, ~, cfg)
    specs = struct('Area', {}, 'Selection', {}, 'MissingArea', {});
    for area = string(cfg.areas)
        units = string(session.area) == area;
        if any(strcmpi(area, ["All", "AllNeurons"]))
            units = true(size(units));
        end
        specs(end+1) = struct('Area', area, 'Selection', struct(), 'MissingArea', ~any(units)); %#ok<AGROW>
    end
end

function [records, message, state, errorInfo] = runCount(job, session, cfg)
    [analysis, errorInfo] = execution.analyzeSessionArea(session, job.Area, cfg, job);
    records = execution.internal.jobRecords(analysis, job, cfg);
    message = string(analysis.error);
    state = 'complete';
    if job.MissingArea
        state = 'skipped';
    elseif strlength(message) > 0 || hasFitFailure(analysis)
        state = 'failed';
    end
end

function bad = hasFitFailure(analysis)
    bad = false;
    if isstruct(analysis.validation) && isfield(analysis.validation, 'summary')
        evaluated = analysis.validation.summary(analysis.validation.summary.stage ~= "inner", :);
        bad = any(strlength(evaluated.error) > 0 | ~evaluated.fitConverged);
    end
    for f = string(fieldnames(analysis.models))'
        bad = bad || ~isempty(analysis.models.(f).error);
    end
end

%% Manifest engines: epochs and task structure

function [sessions, audit, cfg] = prepareManifests(input, cfg)
% prepareManifests Normalize trial and unit manifests; sessions must be unique.
    assert(isstruct(input) && ~isempty(input) && all(isfield(input, {'trialManifest', 'unitManifest'})), ...
        'execution:Sessions', 'Engine %s needs normalized sessions with trial and unit manifests.', cfg.engine);
    sessions = input(:);
    for j = 1:numel(sessions)
        sessions(j).trialManifest = datareader.trialManifest(sessions(j).trialManifest);
        sessions(j).unitManifest = datareader.unitManifest(sessions(j).unitManifest);
    end
    ids = string({sessions.animal})+"/"+string({sessions.session});
    assert(numel(unique(ids)) == numel(ids), 'execution:Sessions', 'Duplicate session identity.');
    audit = struct([]);
end

function specs = epochJobs(session, ~, cfg)
% epochJobs One job per population and fitting epoch; "auto" means each area
% with QC units in the session, then "all".
    o = cfg.engineOptions;
    specs = struct('Area', {}, 'Selection', {}, 'MissingArea', {});
    for population = expandPopulations(o.populations, session)
        for epoch = o.fitEpochs(:)'
            selection = struct('population', population{1}, 'fitEpoch', epoch);
            specs(end+1) = struct('Area', populationName(population{1}), ...
                'Selection', selection, 'MissingArea', false); %#ok<AGROW>
        end
    end
end

function list = expandPopulations(populations, session)
% expandPopulations One cell per population; "auto" becomes each area with QC units, then "all".
    if isstruct(populations)
        populations = num2cell(populations(:)');
    elseif ~iscell(populations)
        populations = num2cell(string(populations(:)'));
    end
    list = {};
    for k = 1:numel(populations)
        if ~isstruct(populations{k}) && lower(string(populations{k})) == "auto"
            U = datareader.unitManifest(session.unitManifest);
            list = [list, num2cell(unique(U.area(U.qc_valid))'), {"all"}]; %#ok<AGROW>
        else
            list{end+1} = populations{k}; %#ok<AGROW>
        end
    end
end

function name = populationName(population)
% populationName Label stored with a record: the struct name or the given string.
    if isstruct(population)
        name = string(population.name);
    else
        name = string(population);
    end
end

function bytes = epochMemory(session, cfg)
    cfg.dimensions = cfg.engineOptions.dimensions;
    bytes = performance.estimateMemory(session, cfg);
end

function [records, message, state, errorInfo] = runEpoch(job, session, cfg)
    result = execution.internal.epochJob(job, session, cfg);
    shared = identity(job);
    records = {execution.record("epoch", result, shared{:}, ...
        'Options', cfg.engineOptions, 'Seed', cfg.engineOptions.cv.Seed)};
    message = string(result.error);
    state = 'complete';
    if result.status == "unavailable"
        state = 'failed';
    end
    errorInfo = struct('identifier', '', 'message', '', 'stack', []);
end

function specs = taskJobs(~, j, cfg)
% taskJobs One job per session; validation_smoke keeps the first MaxSmokeSessions.
    o = cfg.engineOptions;
    specs = struct('Area', {}, 'Selection', {}, 'MissingArea', {});
    if ~strcmp(o.Profile, 'validation_smoke') || j <= o.MaxSmokeSessions
        specs(1).Area = "all";
        specs(1).Selection = struct();
        specs(1).MissingArea = false;
    end
end

function [records, message, state, errorInfo] = runTask(job, session, cfg)
    result = execution.internal.taskStructureJob(session, cfg.engineOptions);
    shared = identity(job);
    records = {execution.record("taskStructure", result, shared{:}, ...
        'Options', cfg.engineOptions, 'Seed', cfg.engineOptions.CV.Seed)};
    message = string(result.error);
    state = 'complete';
    if ismember(result.status, ["blocked", "failed"])
        state = 'failed';
    end
    errorInfo = struct('identifier', '', 'message', '', 'stack', []);
end

function args = identity(job)
% identity execution.record name-values shared by the records of a manifest job.
%   The inputs fingerprint is the hash of the whole session the job read.
    args = {'Animal', string(job.Animal), 'Session', string(job.Session), 'Area', string(job.Area), ...
        'Inputs', struct('sessionHash', string(job.TaskDataHash)), 'Selection', job.Selection, ...
        'Source', struct('revision', job.SourceRevision, 'manifestHash', job.SourceHash)};
end

function run = exportTaskTables(run, plan, sessions, ~, directory)
% exportTaskTables Write the task-structure CSV tables, derived from the job records only.
%   Every table gains run_hash, the run id (the plan hash), next to the
%   input, configuration and code hashes metrics.taskReliability records.
    trial = {};
    unit = {};
    coverage = {};
    unitCoverage = {};
    support = {};
    provenance = {};
    alignment = {};
    folds = {};
    summary = {};
    details = {};
    area = {};
    nulls = {};
    byTrial = {};
    byTime = {};
    byUnit = {};
    halves = {};
    runHash = string(performance.hash(plan));
    status = strings(height(run.jobs), 1);
    for k = 1:height(run.jobs)
        j = run.jobs.SessionIndex(k);
        s = sessions(j);
        T = s.trialManifest;
        U = s.unitManifest;
        records = run.results{j, run.jobs.AreaIndex(k)};
        if isempty(records)
            continue;  % the job artifact did not verify; see run.execution.integrity
        end
        r = records{1}.payload;
        status(k) = r.status;
        trial{end+1} = T;
        unit{end+1} = U;
        provenance{end+1} = r.provenance;
        provenance{end}.animal_id = repmat(string(s.animal), height(r.provenance), 1);
        provenance{end}.session_id = repmat(string(s.session), height(r.provenance), 1);
        coverage{end+1} = table(string(s.animal), string(s.session), string(s.phase), height(T), sum(T.selected_for_neural), ...
            sum(U.area == "UNKNOWN"), sum(T.selected_for_neural & T.trial_outcome == "Success"), ...
            sum(T.selected_for_neural & T.trial_outcome == "Failure"), ...
            'VariableNames', {'animal_id', 'session_id', 'phase', 'n_source', 'n_selected', ...
                'n_units_unassigned', 'n_success', 'n_failure'});
        [unitArea, ~, ix] = unique(string(U.area));
        unitCoverage{end+1} = table(repmat(string(s.animal), numel(unitArea), 1), repmat(string(s.session), numel(unitArea), 1), ...
            unitArea, accumarray(ix, 1), 'VariableNames', {'animal_id', 'session_id', 'area', 'n_units'});
        for condition = ["Success", "Failure", "NoAttempt", "Unknown"]
            z = T.trial_outcome == condition;
            support{end+1} = table(string(s.animal), string(s.session), string(s.phase), condition, sum(z), sum(z & T.selected_for_neural), ...
                'VariableNames', {'animal_id', 'session_id', 'phase', 'condition', 'n_source', 'n_selected'});  %#ok<AGROW>
        end
        if ~isempty(r.alignment), alignment{end+1} = r.alignment; end  %#ok<AGROW>
        if ~isempty(r.registry) && ~isempty(r.registry.folds), folds{end+1} = r.registry.folds; end  %#ok<AGROW>
        for m = 1:numel(r.metrics)
            q = r.metrics{m}; summary{end+1} = q.session; details{end+1} = q.byFold; area{end+1} = q.byArea;  %#ok<AGROW>
            byTrial{end+1} = q.byTrial; byTime{end+1} = q.byTime; byUnit{end+1} = q.byUnit; halves{end+1} = q.halves;  %#ok<AGROW>
        end
        if ~isempty(r.eventNulls), nulls{end+1} = r.eventNulls; end  %#ok<AGROW>
    end
    index = run.jobs;
    index.task_status = status;
    writeCSV(index, fullfile(directory, 'run_index.csv'));
    writeCSV(concat(trial), fullfile(directory, 'source_provenance', 'trial_manifest.csv'));
    writeCSV(concat(unit), fullfile(directory, 'source_provenance', 'unit_manifest.csv'));
    writeCSV(concat(coverage), fullfile(directory, 'source_provenance', 'coverage.csv'));
    writeCSV(concat(unitCoverage), fullfile(directory, 'source_provenance', 'unit_coverage.csv'));
    writeCSV(concat(support), fullfile(directory, 'source_provenance', 'condition_support.csv'));
    writeCSV(concat(provenance), fullfile(directory, 'source_provenance', 'provenance_gates.csv'));
    writeCSV(concat(alignment), fullfile(directory, 'source_provenance', 'trial_alignment_audit.csv'));
    writeCSV(concat(folds), fullfile(directory, 'splits', 'folds.csv'));
    writeCSV(withRunHash(concat(summary), runHash), fullfile(directory, 'metrics', 'task_structure_session.csv'));
    writeCSV(withRunHash(concat(details), runHash), fullfile(directory, 'metrics', 'task_structure_fold.csv'));
    writeCSV(withRunHash(concat(area), runHash), fullfile(directory, 'metrics', 'ensemble_comparison.csv'));
    writeCSV(withRunHash(concat(byTrial), runHash), fullfile(directory, 'metrics', 'task_structure_trial.csv'));
    writeCSV(withRunHash(concat(byTime), runHash), fullfile(directory, 'metrics', 'task_structure_time.csv'));
    writeCSV(withRunHash(concat(byUnit), runHash), fullfile(directory, 'metrics', 'task_structure_unit.csv'));
    writeCSV(withRunHash(concat(halves), runHash), fullfile(directory, 'splits', 'task_signal_halves.csv'));
    writeCSV(withRunHash(concat(nulls), runHash), fullfile(directory, 'metrics', 'task_event_shift_null.csv'));
end
function T = withRunHash(T, runHash)
% withRunHash Label every row of a metric table with the run id.
    if height(T) > 0
        T.run_hash = repmat(runHash, height(T), 1);
    end
end
function out = concat(rows)
    out = table();
    if ~isempty(rows)
        out = vertcat(rows{:});
    end
end
function writeCSV(T, path)
    parent = fileparts(path);
    if ~isfolder(parent)
        mkdir(parent);
    end
    if width(T) == 0
        T = table(strings(0, 1), strings(0, 1), 'VariableNames', {'eligibility_status', 'reason'});
    end
    for f = string(T.Properties.VariableNames)
        if iscell(T.(f))
            T.(f) = string(cellfun(@jsonencode, T.(f), 'UniformOutput', false));
        end
    end
    tmp = [tempname(parent) '.csv']; cleanup = onCleanup(@()remove(tmp));  %#ok<NASGU>
    writetable(T, tmp);
    [ok, msg] = movefile(tmp, path, 'f');
    assert(ok, 'execution:CSV', '%s', msg);
end
function remove(path)
    if isfile(path)
        delete(path);
    end
end

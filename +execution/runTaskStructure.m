function run = runTaskStructure(sessions, directory, options)
% RUNTASKSTRUCTURE Audited, resumable P0/P1 observation-space execution.
%   RUN = execution.runTaskStructure(SESSIONS,DIRECTORY,OPTIONS) accepts
%   normalized sessions with trialManifest/unitManifest. Results are a new
%   release: existing embedding runs are never read as replacement inputs
%   or overwritten. No latent refits, phase contrasts or inference occur.
%
%   Profiles: audit_only, validation_smoke (first MaxSmokeSessions), and
%   task_structure (all supplied sessions). The full NeuralDynamics release
%   still requires the later numerical/transfer/residual-prediction gates.
%   Resume validates source/config/input and per-job SHA-256. A completed
%   record is immutable; CSVs are derived from these records only.
%
%   Simultaneous views use common keys and one nested registry. Area-only
%   maximal coverage is audited separately. Equal-count controls also score
%   each selected native area on the SAME trials and fold registry.
    if nargin < 3
        options = struct();
    end
    o = defaults(options);
    directory = char(directory);
    sessions = sessions(:);
    assert(~isempty(sessions), 'execution:Sessions', 'No sessions supplied.');
    if strcmp(o.Profile, 'validation_smoke')
        sessions = sessions(1:min(o.MaxSmokeSessions, numel(sessions)));
    end
    for j = 1:numel(sessions)
        sessions(j).trialManifest = datareader.trialManifest(sessions(j).trialManifest);
        sessions(j).unitManifest = datareader.unitManifest(sessions(j).unitManifest);
    end
    ids = string({sessions.animal})+"/"+string({sessions.session});
    assert(numel(unique(ids)) == numel(ids), 'execution:Sessions', 'Duplicate session identity.');
    config = rmfield(o, 'Resume');
    sourceHash = performance.sourceRevision();
    inputHash = performance.hash(sessions, FieldOrder="asGiven");
    runHash = performance.hash({config, sourceHash, inputHash}, FieldOrder="asGiven");
    exists = isfolder(directory);
    if exists
        assert(o.Resume, 'execution:LockedArtifact', 'Choose a new directory or explicitly resume.');
        m = jsondecode(fileread(fullfile(directory, 'manifest.json')));
        assert(string(m.run_hash) == runHash, 'execution:ResumeMismatch', ...
            'Input/config/source changed; use a new release directory.');
    else
        assert(~isfile(directory), 'execution:Output', 'Output path is a file.');
        mkdir(directory);
        m = struct('schemaVersion', 1, 'specVersion', "task-structure/1.0", ...
            'implementedTickets', {{'P0.1', 'P0.2', 'P0.3', 'P1.1', 'P1.3'}}, ...
            'scope', "Observation-space validation only; no biological inference", ...
            'run_hash', runHash, 'input_hash', inputHash, ...
            'config_hash', performance.hash(config, FieldOrder="asGiven"), ...
            'code_hash', sourceHash, 'matlab_version', version, 'hardware', performance.environment(), ...
            'created_utc', char(datetime('now', 'TimeZone', 'UTC')));
        execution.writeAtomic(fullfile(directory, 'manifest.json'), m);
        execution.writeAtomic(fullfile(directory, 'configuration_resolved.json'), config);
        execution.writeAtomic(fullfile(directory, 'inputs.mat'), struct('sessions', sessions, 'options', o));
        snapshot(directory);
    end
    records = cell(numel(sessions), 1);
    index = cell(numel(sessions), 1);
    for j = 1:numel(sessions)
        s = sessions(j);
        key = sprintf('session%03d', j);
        folder = fullfile(directory, 'jobs', key);
        recordFile = fullfile(folder, 'record.mat');
        marker = fullfile(folder, 'completion.json');
        jobHash = performance.hash({runHash, j, string(s.animal), string(s.session)}, FieldOrder="asGiven");
        reused = false;
        if isfile(recordFile)
            if isfile(marker)
                state = jsondecode(fileread(marker));
                assert(string(state.sha256) == performance.fileHash(recordFile), ...
                    'execution:CorruptArtifact', 'Completed job digest differs: %s', recordFile);
            end
            q = load(recordFile, 'record');
            record = q.record;
            assert(record.jobHash == jobHash, 'execution:ResumeMismatch', 'Job identity differs.');
            reused = true;
        else
            record = struct('jobHash', jobHash, 'sessionKey', string(s.animal)+"/"+string(s.session), ...
                'status', "blocked", 'error', "", 'metrics', {{}}, 'alignment', table(), ...
                'provenance', datareader.auditProvenance(s.trialManifest, s.unitManifest), ...
                'registry', [], 'unitSelections', table(), 'eventNulls', table());
            try
                payloads = datareader.sessionAreas(s);
                [views, record.alignment] = datareader.ensembleViews(payloads, s.trialManifest, ...
                    struct('AllowProvisional', o.AllowProvisional));
                common = s.trialManifest(ismember(s.trialManifest.sample_id, ...
                    record.alignment.sample_id(record.alignment.common)), :);
                split = o.CV;
                split.AllowProvisional = o.AllowProvisional;
                record.registry = embedding.splitRegistry(common, split);
                if strcmp(o.Profile, 'audit_only')
                    record.status = "audit_complete";
                elseif record.registry.outerFolds < 2
                    record.error = record.registry.reason;
                else
                    task = o.Task;
                    task.AllowProvisional = o.AllowProvisional;
                    if ~isfield(task, 'Seed')
                        task.Seed = o.CV.Seed;
                    end
                    for v = 1:numel(views)
                        V = views{v};
                        [V, selection] = metrics.ensembleControl(V, 'natural', o.CV.Seed);
                        record.metrics{end+1} = scoreView(V, record.registry, task, runHash);
                        record.unitSelections = [record.unitSelections;selection];
                    end
                    hasJoint = ~isempty(views) && string(views{end}.ensembleView) == "JOINT";
                    if hasJoint
                        for mode = string(o.JointControls)
                            repeats = 1;
                            if mode == "equalCount"
                                repeats = o.CountRepeats;
                            end
                            for rep = 1:repeats
                                [V, selection] = metrics.ensembleControl(views{end}, mode, o.CV.Seed+rep);
                                selection.repetition = repmat(rep, height(selection), 1);
                                % Store a separate selection table in each result;
                                % native identities survive both count controls.
                                candidates = {};
                                for a = unique(V.unitManifest.area)'
                                    candidates{end+1} = datareader.areaView(V, a); %#ok<AGROW>
                                end
                                candidates{end+1} = V; %#ok<AGROW>
                                for c = 1:numel(candidates)
                                    result = scoreView(candidates{c}, record.registry, task, runHash);
                                    result.unitSelection = selection;
                                    record.metrics{end+1} = result;
                                end
                            end
                        end
                    end
                    nulls = {};
                    for v = 1:numel(views)
                        for rep = 1:o.EventShifts
                            V = metrics.eventShift(views{v}, o.CV.Seed+1000+rep);
                            q = scoreView(V, record.registry, task, runHash);
                            z = q.session;
                            z.null_id = repmat("event_shift_preserve_population", height(z), 1);
                            z.null_seed = repmat(o.CV.Seed+1000+rep, height(z), 1); nulls{end+1} = z;  %#ok<AGROW>
                        end
                    end
                    if ~isempty(nulls)
                        record.eventNulls = vertcat(nulls{:});
                    end
                    states = string(cellfun(@(x)x.status, record.metrics, 'UniformOutput', false));
                    record.status = "complete";
                    if any(states ~= "validated")
                        record.status = "provisional";
                    end
                    if any(~cellfun(@(x)x.valid, record.metrics)) && record.status == "complete"
                        record.status = "partial";
                        record.error = "UNSUPPORTED_NATURAL_POPULATION_METRIC";
                    end
                    if ~hasJoint
                        record.status = "partial";
                        record.error = "JOINT_PROVENANCE_NOT_VALIDATED";
                    end
                end
            catch ex
                record.status = "failed";
                record.error = string(ex.identifier)+": "+string(ex.message);
            end
            execution.writeAtomic(recordFile, struct('record', record));
        end
        if ~isfile(marker)
            execution.writeAtomic(marker, struct('job_hash', jobHash, 'sha256', ...
                performance.fileHash(recordFile), 'status', record.status));
        end
        records{j} = record;
        index{j} = table(string(s.animal), string(s.session), string(s.phase), record.status, record.error, reused, ...
            jobHash, performance.fileHash(recordFile), 'VariableNames', ...
            {'animal_id', 'session_id', 'phase', 'status', 'reason', 'reused', 'job_hash', 'artifact_sha256'});
    end
    run = struct('manifest', m, 'options', o, 'records', {records}, 'index', vertcat(index{:}));
    exportTables(run, sessions, directory);
end
function o = defaults(o)
    d = struct('Profile', 'audit_only', 'Resume', false, 'AllowProvisional', false, 'MaxSmokeSessions', 2, ...
        'CV', struct('OuterFolds', 3, 'InnerFolds', 3, 'Seed', 1), ...
        'Task', struct(), 'JointControls', ["equalCount", ...
            "trainingAreaBalance"], 'CountRepeats', 8, 'EventShifts', 0);
    assert(isstruct(o) && isscalar(o) && isempty(setdiff(fieldnames(o), fieldnames(d))), ...
        'execution:TaskOptions', 'Unknown task execution option.');
    for f = string(fieldnames(d))'
        if ~isfield(o, f)
            o.(f) = d.(f);
        end
    end
    o.Profile = validatestring(o.Profile, {'audit_only', 'validation_smoke', 'task_structure'});
    for f = ["MaxSmokeSessions", "CountRepeats"]
        validateattributes(o.(f), {'numeric'}, {'scalar', 'integer', 'positive'});
    end
    validateattributes(o.EventShifts, {'numeric'}, {'scalar', 'integer', 'nonnegative'});
    assert(all(ismember(string(o.JointControls), ["equalCount", "trainingAreaBalance"])), ...
        'execution:TaskOptions', 'Unknown joint control.');
    assert(isfield(o.CV, 'Seed'), 'execution:TaskOptions', 'Declare a shared CV seed.');
end
function q = scoreView(V, R, o, runHash)
    q = metrics.taskReliability(V, R, o);
    control = "natural";
    seed = o.Seed;
    if isfield(V, 'controlId')
        control = V.controlId;
        seed = V.controlSeed;
    end
    for name = ["session", "byFold", "byTrial", "byTime", "byUnit", "byArea", "halves"]
        z = q.(name);
        n = height(z);
        z.ensemble_view = repmat(string(V.ensembleView), n, 1);
        z.control_id = repmat(control, n, 1);
        z.control_seed = repmat(seed, n, 1);
        z.input_hash = repmat(q.inputHash, n, 1);
        z.config_hash = repmat(q.configHash, n, 1);
        z.code_hash = repmat(q.codeHash, n, 1);
        z.run_hash = repmat(runHash, n, 1);
        q.(name) = z;
    end
end
function snapshot(directory)
    root = fileparts(fileparts(mfilename('fullpath')));
    files = struct([]);
    for folder = ["+datareader", "+embedding", "+metrics", "+execution", "+performance", "+diagnostics", ...
        "@NeuralEmbedding", "custom"]
        files = [files;dir(fullfile(root, folder, '**', '*.m'));dir(fullfile(root, folder, '**', ['*.' mexext]))];  %#ok<AGROW>
    end
    rows = cell(numel(files), 1);
    for j = 1:numel(files)
        p = fullfile(files(j).folder, files(j).name);
        rel = erase(string(p), string(root)+filesep);
        rows{j} = table(rel, performance.fileHash(p), files(j).bytes, 'VariableNames', {'path', 'sha256', ...
            'bytes'});
        target = fullfile(directory, 'source_snapshot', rel);
        parent = fileparts(target);
        if ~isfolder(parent)
            mkdir(parent);
        end
        copyfile(p, target);
    end
    writeCSV(vertcat(rows{:}), fullfile(directory, 'code_manifest.csv'));
end
function exportTables(run, sessions, directory)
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
    for j = 1:numel(sessions)
        s = sessions(j);
        T = s.trialManifest;
        U = s.unitManifest;
        r = run.records{j};
        trial{j} = T;
        unit{j} = U;
        provenance{j} = r.provenance;
        provenance{j}.animal_id = repmat(string(s.animal), height(r.provenance), 1);
        provenance{j}.session_id = repmat(string(s.session), height(r.provenance), 1);
        coverage{j} = table(string(s.animal), string(s.session), string(s.phase), height(T), sum(T.selected_for_neural), ...
            sum(U.area == "UNKNOWN"), sum(T.selected_for_neural & T.trial_outcome == "Success"), ...
            sum(T.selected_for_neural & T.trial_outcome == "Failure"), ...
            'VariableNames', {'animal_id', 'session_id', 'phase', 'n_source', 'n_selected', ...
                'n_units_unassigned', 'n_success', 'n_failure'});
        [unitArea, ~, ix] = unique(string(U.area));
        unitCoverage{j} = table(repmat(string(s.animal), numel(unitArea), 1), repmat(string(s.session), numel(unitArea), 1), ...
            unitArea, accumarray(ix, 1), 'VariableNames', {'animal_id', 'session_id', 'area', 'n_units'});
        for condition = ["Success", "Failure", "NoAttempt", "Unknown"]
            z = T.trial_outcome == condition;
            support{end+1} = table(string(s.animal), string(s.session), string(s.phase), condition, sum(z), sum(z & T.selected_for_neural), ...
                'VariableNames', {'animal_id', 'session_id', 'phase', 'condition', 'n_source', 'n_selected'});  %#ok<AGROW>
        end
        if ~isempty(r.alignment), alignment{end+1} = r.alignment; end  %#ok<AGROW>
        if ~isempty(r.registry) && ~isempty(r.registry.folds), folds{end+1} = r.registry.folds; end  %#ok<AGROW>
        for k = 1:numel(r.metrics)
            q = r.metrics{k}; summary{end+1} = q.session; details{end+1} = q.byFold; area{end+1} = q.byArea;  %#ok<AGROW>
            byTrial{end+1} = q.byTrial; byTime{end+1} = q.byTime; byUnit{end+1} = q.byUnit; halves{end+1} = q.halves;  %#ok<AGROW>
        end
        if ~isempty(r.eventNulls), nulls{end+1} = r.eventNulls; end  %#ok<AGROW>
    end
    writeCSV(run.index, fullfile(directory, 'run_index.csv'));
    writeCSV(concat(trial), fullfile(directory, 'source_provenance', 'trial_manifest.csv'));
    writeCSV(concat(unit), fullfile(directory, 'source_provenance', 'unit_manifest.csv'));
    writeCSV(concat(coverage), fullfile(directory, 'source_provenance', 'coverage.csv'));
    writeCSV(concat(unitCoverage), fullfile(directory, 'source_provenance', 'unit_coverage.csv'));
    writeCSV(concat(support), fullfile(directory, 'source_provenance', 'condition_support.csv'));
    writeCSV(concat(provenance), fullfile(directory, 'source_provenance', 'provenance_gates.csv'));
    writeCSV(concat(alignment), fullfile(directory, 'source_provenance', 'trial_alignment_audit.csv'));
    writeCSV(concat(folds), fullfile(directory, 'splits', 'folds.csv'));
    writeCSV(concat(summary), fullfile(directory, 'metrics', 'task_structure_session.csv'));
    writeCSV(concat(details), fullfile(directory, 'metrics', 'task_structure_fold.csv'));
    writeCSV(concat(area), fullfile(directory, 'metrics', 'ensemble_comparison.csv'));
    writeCSV(concat(byTrial), fullfile(directory, 'metrics', 'task_structure_trial.csv'));
    writeCSV(concat(byTime), fullfile(directory, 'metrics', 'task_structure_time.csv'));
    writeCSV(concat(byUnit), fullfile(directory, 'metrics', 'task_structure_unit.csv'));
    writeCSV(concat(halves), fullfile(directory, 'splits', 'task_signal_halves.csv'));
    writeCSV(concat(nulls), fullfile(directory, 'metrics', 'task_event_shift_null.csv'));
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

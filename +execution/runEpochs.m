function run = runEpochs(sessions, outputDirectory, cfg)
% RUNEPOCHS Nested validation on fitting epochs, frozen held-out inference.
%   Sessions require aligned counts, a common time axis, trial/unit manifests
%   and events: a cell per source tensor with event times on that time axis.
%   Every combination and outer fold is archived, including unavailable cases.
%   cfg.populations lists the populations of datareader.populationView; the
%   default "auto" means each area with QC units in the session, then "all".
    if nargin < 3
        cfg = struct();
    end
    cfg = execution.options(cfg, "epoch");
    assert(~isfolder(outputDirectory) && ~isfile(outputDirectory), ...
        'execution:Output', 'Choose a new output directory; historical runs are immutable.');
    mkdir(outputDirectory);
    [gitStatus, gitCommit] = system(sprintf('git -C "%s" rev-parse HEAD', ...
        fileparts(fileparts(mfilename('fullpath')))));
    if gitStatus ~= 0
        gitCommit = 'unavailable';
    end
    run = struct('schemaVersion', 1, 'status', "exploratory", 'config', cfg, ...
        'gitCommit', strtrim(gitCommit), 'sourceRevision', performance.sourceRevision(), 'matlabVersion', version, ...
        'inputHash', performance.hash(sessions, FieldOrder="asGiven"), ...
        'configHash', performance.hash(cfg, FieldOrder="asGiven"), ...
        'codeManifest', performance.sourceManifest(), 'records', {{}}, 'errors', {{}});
    execution.writeAtomic(fullfile(outputDirectory, 'inputs.mat'), struct('sessions', sessions, 'cfg', cfg));
    for j = 1:numel(sessions)
        for population = expandPopulations(cfg.populations, sessions(j))
            for e = 1:numel(cfg.fitEpochs)
                record = struct('animal', sessions(j).animal, 'session', sessions(j).session, ...
                    'population', populationName(population{1}), 'fitEpoch', cfg.fitEpochs(e), 'status', "unavailable", ...
                    'error', "", 'validation', [], 'heldout', {{}}, 'exclusions', table());
                try
                    selectedSession = sessions(j);
                    if strcmp(cfg.unitCountMode, 'equalCount')
                        joint = datareader.populationView(selectedSession, 'all');
                        [joint, selection] = metrics.ensembleControl(joint, 'equalCount', cfg.unitCountSeed);
                        U = datareader.unitManifest(selectedSession.unitManifest);
                        U.qc_valid = U.qc_valid & ismember(U.compound_unit_id, joint.unitManifest.compound_unit_id);
                        selectedSession.unitManifest = U;
                        record.unitSelection = selection;
                    end
                    view = datareader.populationView(selectedSession, population{1});
                    record = analyze(record, view, sessions(j), cfg);
                catch ex
                    record.error = string(ex.identifier)+": "+string(ex.message);
                end
                run.records{end+1, 1} = record;
                artifact = sprintf('record_%04d.mat', numel(run.records));
                execution.writeAtomic(fullfile(outputDirectory, artifact), struct('record', record));
                execution.writeAtomic(fullfile(outputDirectory, 'run.mat'), struct('run', run), true);
            end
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

function record = analyze(record, view, session, cfg)
    try
        T = view.manifest;
        assert(isfield(session, 'events') && numel(session.events) == numel(session.counts), ...
            'execution:Events', 'Supply one event struct per tensor on the trial-relative time axis.');
        n = height(T);
        fitCounts = cell(n, 1);
        fitInfo = cell(n, 1);
        keep = true(n, 1);
        reasons = strings(n, 1);
        for k = 1:n
            [mask, fitInfo{k}] = datareader.epochMask(view.time, session.events{T.source_index(k)}, record.fitEpoch);
            keep(k) = any(mask);
            reasons(k) = fitInfo{k}.reason;
            fitCounts{k} = view.counts{k}(:, mask);
        end
        if strcmp(cfg.missingWindow, 'error')
            assert(all(keep), 'execution:MissingWindow', 'A fitting window is unavailable.');
        end
        if ~strcmp(cfg.condition, 'all')
            other = T.trial_outcome ~= string(cfg.condition);
            keep(other) = false;
            reasons(other) = "OUTSIDE_REQUESTED_CONDITION";
        end
        record.exclusions = table(T.sample_id(~keep), reasons(~keep), 'VariableNames', {'sample_id', 'reason'});
        T = T(keep, :);
        fitCounts = fitCounts(keep);
        D = view.counts(keep);
        record.fitIntervals = fitInfo(keep);
        record.unitManifest = view.unitManifest;
        record.unitCounts = view.unitCounts;
        record.nTrials = height(T);
        registry = embedding.splitRegistry(T, cfg.cv);
        record.registry = registry;
        if registry.outerFolds < 2
            record.error = registry.reason;
            return;
        end
        p = cfg.fitOptions;
        p.unitIds = view.unitManifest.compound_unit_id;
        p.binWidthMs = median(diff(view.time))*1000;
        opt = struct('splitRegistry', registry, 'trialIds', T.sample_id, ...
            'fitOptions', p, 'seed', cfg.cv.Seed, ...
            'quality', struct('gate', false, 'refit', struct('maxAttempts', 1)));
        cv = embedding.crossValidate(fitCounts, cfg.methods, cfg.dimensions, opt);
        record.validation = cv;
        record.trialManifest = T;
        record.eventAnnotations = session.events(T.source_index);
        record.splitReuseIdentity = performance.hash({T.sample_id, registry.outerFoldId, ...
            registry.innerFoldId}, FieldOrder="asGiven");
        outerRecords = find(cv.summary.stage == "outer")';
        record.heldout = cell(numel(outerRecords), 1);
        for ii = 1:numel(outerRecords)
            f = outerRecords(ii);
            q = cv.folds{f};
            if ~isempty(q.model)
                q.model.fittingContext = struct('epoch', record.fitEpoch, ...
                    'trialIDs', T.sample_id(cv.outerFoldId ~= q.fold), ...
                    'intervals', {record.fitIntervals(cv.outerFoldId ~= q.fold)}, ...
                    'population', record.population, 'registryHash', registry.registryHash);
                record.validation.folds{f}.model = q.model;
            end
            h = struct('method', q.method, 'fold', q.fold, 'status', "unavailable", ...
                'error', string(q.error), 'model', q.model, 'inference', [], 'metrics', {{}});
            if q.fitConverged && strlength(h.error) == 0
                test = find(cv.outerFoldId == q.fold);
                try
                    input = cell(numel(test), 1);
                    time = cell(size(input));
                    events = session.events(T.source_index(test));
                    for k = 1:numel(test)
                        [mask, info] = datareader.epochMask(view.time, events{k}, cfg.inferenceEpoch);
                        assert(any(mask), 'execution:InferenceWindow', '%s', info.reason);
                        input{k} = D{test(k)}(:, mask);
                        time{k} = view.time(mask);
                    end
                    frozen = performance.hash(q.model, FieldOrder="asGiven");
                    inference = embedding.infer(q.model, input, [], p.unitIds);
                    assert(performance.hash(q.model, FieldOrder="asGiven") == frozen, ...
                        'execution:FrozenModel', 'Inference changed parameters.');
                    h.trialManifest = T(test, :);
                    h.fitTrialIDs = T.sample_id(cv.outerFoldId ~= q.fold);
                    h.numericalDiagnostics = embedding.internal.epochDiagnostics(q.model, ...
                        cellfun(@(x)x.durationSec, record.fitIntervals(cv.outerFoldId ~= q.fold)));
                    h.noGroupLeakage = isempty(intersect(registry.groups(cv.outerFoldId == q.fold), ...
                        registry.groups(cv.outerFoldId ~= q.fold)));
                    assert(h.noGroupLeakage, 'execution:Leakage', 'A group crosses the outer partition.');
                    h.time = time;
                    h.events = events;
                    h.inferenceEpoch = cfg.inferenceEpoch;
                    for ee = 1:numel(cfg.metricEpochs)
                        h.metrics{ee} = metrics.epochSummary(q.model, inference, input, time, events, cfg.metricEpochs(ee));
                        h.geometry{ee} = metrics.epochGeometry(q.model, inference, input, time, events, ...
                            cfg.metricEpochs(ee), T(test, :), record.population, h.fitTrialIDs);
                    end
                    if cfg.saveTrajectories
                        h.inference = inference;
                    end
                    h.status = "computed";
                catch ex
                    h.error = string(ex.identifier)+": "+string(ex.message);
                end
            end
            record.heldout{ii, 1} = h;
        end
        record.status = "computed";
        if any(cellfun(@(x)x.status ~= "computed", record.heldout))
            record.status = "partial";
        end
    catch ex
        record.status = "unavailable";
        record.error = string(ex.identifier)+": "+string(ex.message);
    end
end

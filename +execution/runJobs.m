function run = runJobs(plan, sessions, cfg, outDir, opts, audit)
% RUNJOBS Execute and resume a frozen session-area plan at one parallel level.
%   run = execution.runJobs(plan,sessions,cfg,outDir,options,audit) verifies
%   the current input/config/source against PLAN before writing any job.
%
%   OPTIONS is a scalar struct validated by execution.options:
%     ExecutionMode - 'serial', 'cohort' (dynamic parfeval), or 'inner'.
%     MaxWorkers/MaxInFlight - bounded process concurrency.
%     MaxEstimatedRAMFraction - conservative fraction of available memory.
%     Resume - verify and reuse matching completed artifacts; recover damaged
%              or interrupted artifacts in preserved diagnostic namespaces.
%     OnError - 'record' continues independent jobs; 'stop' preserves outputs
%               and raises an error after reporting the incomplete run.
%     ForceRecompute - requires a new output namespace.
%
%   Cohort workers receive one area's counts, disable inner parallelism and
%   own one atomic record/status directory. Only the coordinator writes the
%   run manifest, combined validation table and compatible run.mat output.
%   Numerical failures and missing areas remain visible in run.execution.
%   A process pool created here is left available for subsequent warm runs.
%
%   See also execution.options, execution.readJob, execution.assembleRun.
    if nargin < 5
        opts = struct();
    end
    if nargin < 6
        audit = struct([]);
    end
    opts = execution.options(opts);
    assert(~isempty(plan), 'execution:Plan', 'Empty job plan.');
    task = [];
    try
        task = getCurrentTask();
    catch
    end
    assert(isempty(task) || strcmp(opts.ExecutionMode, 'serial'), 'execution:NestedPool', ...
        'Only one parallel scheduling layer is allowed.');
    expected = execution.planJobs(sessions, cfg, audit);
    assert(isequaln(plan, expected), 'execution:Plan', 'Input/config/source no longer matches the frozen plan.');
    planHash = performance.hash(plan);
    if ~isfolder(outDir)
        mkdir(outDir);
    end
    planPath = fullfile(outDir, 'plan.mat');
    assert(~opts.ForceRecompute || ~isfile(planPath), 'execution:LockedRun', ...
        'ForceRecompute requires a new run directory.');
    if isfile(planPath)
        assert(opts.Resume, 'execution:LockedRun', 'Use Resume=true with an identical immutable plan.');
        saved = load(planPath, 'planHash');
        assert(strcmp(saved.planHash, planHash), 'execution:ResumeMismatch', ...
            'Changed input, options or source; choose a new run directory.');
    else
        execution.writeAtomic(planPath, struct('plan', plan, 'planHash', planHash));
        if ~isfile(fullfile(outDir, 'inputs.mat'))
            execution.writeAtomic(fullfile(outDir, 'inputs.mat'), struct('sessions', sessions, 'cfg', ...
                cfg, 'audit', audit));
        end
    end
    manifest = struct('schemaVersion', 1, 'specVersion', 'NE-PERF-001/1.0', ...
        'runId', planHash, 'createdUTC', char(datetime('now', 'TimeZone', 'UTC')), 'status', 'running', ...
        'jobPlanHash', planHash, 'sourceManifestHash', plan(1).SourceHash, ...
        'configHash', plan(1).ConfigHash, 'selectionAuditHash', plan(1).SelectionAuditHash, ...
        'scientificOutputSchemaVersion', 1, 'executionManifestSchemaVersion', 1, ...
        'options', opts, 'environment', performance.environment(), 'nPlanned', numel(plan), ...
        'jobStatus', {cell(numel(plan), 1)}, 'infrastructureErrors', {cell(numel(plan), 1)}, ...
        'poolStartupSeconds', 0, 'activeJobSeconds', 0, 'wallSeconds', NaN, 'actualMaxInFlight', 0, ...
        'actualWorkerCount', 1, 'reusedJobs', false(numel(plan), 1));
    pending = [];
    for k = 1:numel(plan)
        [~, status, valid] = execution.readJob(plan(k), outDir);
        if valid
            assert(opts.Resume, 'execution:LockedArtifact', 'Completed job already exists.');
            manifest.jobStatus{k} = status;
            manifest.reusedJobs(k) = true;
        else
            % Preserve partial/corrupt data for diagnosis before deterministic retry.
            folder = fileparts(fullfile(outDir, plan(k).RelativeArtifactPath));
            if isfolder(folder)
                [parent, name] = fileparts(folder);
                [~, suffix] = fileparts(tempname(parent));
                target = fullfile(parent, [name '_invalid_' suffix]);
                assert(strcmp(fileparts(target), parent), 'execution:Path', 'Invalid quarantine path.');
                [ok, message] = movefile(folder, target);
                assert(ok, 'execution:Recovery', '%s', message);
            end
            pending(end+1) = k;  %#ok<AGROW>
        end
    end
    writeManifest();
    started = tic;
    futures = [];
    guard = execution.internal.FutureGuard();
    cleanup = onCleanup(@()guard.cancel());  %#ok<NASGU>
    if strcmp(opts.ExecutionMode, 'inner') && ~isempty(pending)
        assert(license('test', 'Distrib_Computing_Toolbox'), 'execution:Parallel', ...
            'Inner mode requires Parallel Computing Toolbox.');
        pool = gcp('nocreate');
        if isempty(pool)
            available = opts.AvailableRAMBytes;
            if isempty(available)
                available = manifest.environment.availableRAMBytes;
            end
            assert(isfinite(available) && opts.MaxWorkers*min([plan(pending).EstimatedBytes]) <= available*opts.MaxEstimatedRAMFraction, ...
                'execution:Memory', 'Requested inner workers exceed the conservative RAM budget.');
            start = tic;
            pool = execution.internal.startPool(opts.MaxWorkers);
            manifest.poolStartupSeconds = toc(start);
        end
        assert(~isa(pool, 'parallel.ThreadPool') && pool.NumWorkers <= opts.MaxWorkers, ...
            'execution:Pool', 'Inner mode requires a compatible process pool within MaxWorkers.');
        manifest.actualWorkerCount = pool.NumWorkers;
        manifest.environment.workerCount = pool.NumWorkers;
        manifest.environment.poolType = class(pool);
    end
    if strcmp(opts.ExecutionMode, 'cohort') && ~isempty(pending)
        assert(license('test', 'Distrib_Computing_Toolbox'), 'execution:Parallel', ...
            'Cohort mode requires Parallel Computing Toolbox.');
        pool = gcp('nocreate');
        available = opts.AvailableRAMBytes;
        if isempty(available)
            available = manifest.environment.availableRAMBytes;
        end
        assert(isfinite(available) && available > 0, 'execution:Memory', ...
            'Supply AvailableRAMBytes when memory cannot be measured.');
        budget = available*opts.MaxEstimatedRAMFraction;
        if isempty(pool)
            assert(opts.MaxWorkers*min([plan(pending).EstimatedBytes]) <= budget, ...
                'execution:Memory', 'Requested workers exceed the conservative RAM budget; reduce MaxWorkers.');
        end
        if isempty(pool)
            start = tic;
            pool = execution.internal.startPool(opts.MaxWorkers);
            manifest.poolStartupSeconds = toc(start);
        end
        assert(~isa(pool, 'parallel.ThreadPool'), 'execution:Pool', 'Process workers are required.');
        assert(pool.NumWorkers <= opts.MaxWorkers, 'execution:Pool', ...
            'Existing pool exceeds MaxWorkers; choose a compatible pool explicitly.');
        manifest.actualWorkerCount = pool.NumWorkers;
        manifest.environment.workerCount = pool.NumWorkers;
        manifest.environment.poolType = class(pool);
        cap = min([pool.NumWorkers opts.MaxWorkers opts.MaxInFlight]);
        assert(all([plan(pending).EstimatedBytes] <= budget), 'execution:Memory', ...
            'A job exceeds the estimated RAM budget; reduce its size or change the explicit budget.');
        active = [];
        waiting = pending;
        maxActive = 0;
        while ~isempty(waiting) || ~isempty(active)
            while ~isempty(waiting) && numel(active) < cap
                % Backfill a smaller task when the next large one cannot fit.
                position = find([plan(waiting).EstimatedBytes] <= budget-sum([plan(active).EstimatedBytes]), 1);
                if isempty(position)
                    break
                end
                k = waiting(position);
                waiting(position) = [];
                session = execution.internal.areaSession(sessions(plan(k).SessionIndex), plan(k).Area);
                future = parfeval(pool, @execution.runOne, 1, plan(k), session, cfg, outDir, opts);
                if isempty(futures), futures = future; else, futures(end+1) = future; end  %#ok<AGROW>
                guard.Futures = futures;
                active(end+1) = k; maxActive = max(maxActive, numel(active));  %#ok<AGROW>
            end
            % Fetch only a finished future, so infrastructure errors have a known job ID.
            finished = find(arrayfun(@(f)strcmp(f.State, 'finished'), futures), 1);
            if isempty(finished)
                pause(0.05);
                continue
            end
            k = active(finished);
            try
                [~, status] = fetchNext(futures(finished));
                manifest.jobStatus{k} = status;
            catch ex
                manifest.infrastructureErrors{k} = getReport(ex, 'extended', 'hyperlinks', 'off');
            end
            futures(finished) = [];
            guard.Futures = futures;
            active(finished) = [];
            writeManifest();
            if strcmp(opts.OnError, 'stop') && jobFailed(k)
                break
            end
        end
        manifest.actualMaxInFlight = maxActive;
    else
        if ~isempty(pending)
            manifest.actualMaxInFlight = 1;
        end
        for k = pending
            try
                session = execution.internal.areaSession(sessions(plan(k).SessionIndex), plan(k).Area);
                manifest.jobStatus{k} = execution.runOne(plan(k), session, cfg, outDir, opts);
            catch ex
                manifest.infrastructureErrors{k} = getReport(ex, 'extended', 'hyperlinks', 'off');
            end
            writeManifest();
            if strcmp(opts.OnError, 'stop') && jobFailed(k)
                break
            end
        end
    end
    guard.cancel();
    run = execution.assembleRun(plan, sessions, cfg, audit, outDir, opts);
    manifest.wallSeconds = toc(started);
    manifest.status = run.execution.status;
    manifest.nVerified = sum(run.execution.integrity.Verified);
    manifest.nCompleted = sum(run.execution.integrity.Status == "complete");
    manifest.nFailed = sum(run.execution.integrity.Status == "failed");
    manifest.nSkipped = sum(run.execution.integrity.Status == "skipped");
    manifest.nMissing = sum(~run.execution.integrity.Verified);
    for k = 1:numel(plan)
        s = manifest.jobStatus{k};
        if ~isempty(s) && ~manifest.reusedJobs(k)
            manifest.activeJobSeconds = manifest.activeJobSeconds+s.Seconds;
        end
    end
    writeManifest();
    run.execution.manifest = manifest;
    if opts.PreserveLegacyRun
        execution.writeAtomic(fullfile(outDir, 'run.mat'), struct('run', run), true);
    end
    if strcmp(opts.OnError, 'stop') && ~strcmp(manifest.status, 'complete')
        error('execution:FailedRun', 'Run incomplete. Verified artifacts and error records were preserved.');
    end
    function writeManifest()
        execution.writeAtomic(fullfile(outDir, 'manifest.json'), manifest, true);
    end
    function bad = jobFailed(k)
        s = manifest.jobStatus{k};
        bad = ~isempty(manifest.infrastructureErrors{k}) || isempty(s) || ~strcmp(s.Status, 'complete');
    end
end

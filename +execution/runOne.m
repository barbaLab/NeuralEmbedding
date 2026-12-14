function status = runOne(job, session, cfg, outDir, opts)
% RUNONE Own exactly one job directory; completion is published after data.
%   The engine named by cfg.engine runs the job (execution.internal.engine).
%   The artifact holds the job's execution.record structs, its error text
%   and the job identity.
    opts = execution.options(opts);
    assert(strcmp(performance.hash(execution.source(cfg)), job.SourceHash), ...
        'execution:SourceChanged', 'Worker source differs from the frozen plan.');
    assert(strcmp(performance.hash(session), job.TaskDataHash), ...
        'execution:InputChanged', 'Worker input differs from the planned session-area data.');
    performance.recordStage('reset', opts.Profile);
    cleanup = onCleanup(@()performance.recordStage('reset', false));  %#ok<NASGU>
    cfg.useParallel = strcmp(opts.ExecutionMode, 'inner');
    % Inner parallel CV uses the same worker and host-RAM limits as the job.
    cfg.parallelExecution = struct('MaxWorkers', opts.MaxWorkers, 'MaxInFlight', opts.MaxInFlight, ...
        'AvailableRAMBytes', opts.AvailableRAMBytes, 'MaxEstimatedRAMFraction', opts.MaxEstimatedRAMFraction);
    started = datetime('now', 'TimeZone', 'UTC');
    clock = tic;
    engine = execution.internal.engine(cfg);
    [records, message, state, errorInfo] = engine.run(job, session, cfg);
    task = [];
    try
        task = getCurrentTask();
    catch
    end
    worker = 0;
    if ~isempty(task)
        worker = task.ID;
    end
    status = struct('JobID', job.JobID, 'InputHash', job.InputHash, 'ConfigHash', job.ConfigHash, ...
        'SourceHash', job.SourceHash, 'Status', state, 'StartUTC', char(started), ...
        'EndUTC', char(datetime('now', 'TimeZone', 'UTC')), 'Seconds', toc(clock), ...
        'Seed', job.BaseSeed, 'Worker', worker, 'MatlabVersion', version, 'Error', errorInfo, ...
        'ArtifactHash', '', 'ArtifactBytes', 0);
    path = fullfile(outDir, job.RelativeArtifactPath);
    status.ArtifactHash = execution.writeAtomic(path, struct('records', {records}, ...
        'error', message, 'jobIdentity', job));
    file = dir(path);
    status.ArtifactBytes = file.bytes;
    stages = performance.recordStage('get');
    execution.writeAtomic(fullfile(fileparts(path), 'timing.json'), struct('stages', stages, 'inclusive', true));
    status.Seconds = toc(clock);
    status.EndUTC = char(datetime('now', 'TimeZone', 'UTC'));
    execution.writeAtomic(fullfile(fileparts(path), 'status.json'), status);
end

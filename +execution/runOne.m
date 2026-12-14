function status = runOne(job, session, cfg, outDir, opts)
% RUNONE Own exactly one job directory; completion is published after data.
%   The artifact holds the job's execution.record structs (see
%   execution.internal.jobRecords), its error text and the job identity.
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
    [analysis, errorInfo] = execution.analyzeSessionArea(session, job.Area, cfg, job);
    records = execution.internal.jobRecords(analysis, job, cfg);
    state = 'complete';
    if job.MissingArea
        state = 'skipped';
    elseif ~isempty(analysis.error) || hasFitFailure(analysis)
        state = 'failed';
    end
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
        'error', string(analysis.error), 'jobIdentity', job));
    file = dir(path);
    status.ArtifactBytes = file.bytes;
    stages = performance.recordStage('get');
    execution.writeAtomic(fullfile(fileparts(path), 'timing.json'), struct('stages', stages, 'inclusive', true));
    status.Seconds = toc(clock);
    status.EndUTC = char(datetime('now', 'TimeZone', 'UTC'));
    execution.writeAtomic(fullfile(fileparts(path), 'status.json'), status);
end
function bad = hasFitFailure(record)
    bad = false;
    if isstruct(record.validation) && isfield(record.validation, 'summary')
        evaluated = record.validation.summary(record.validation.summary.stage ~= "inner", :);
        bad = any(strlength(evaluated.error) > 0 | ~evaluated.fitConverged);
    end
    for f = string(fieldnames(record.models))'
        bad = bad || ~isempty(record.models.(f).error);
    end
end

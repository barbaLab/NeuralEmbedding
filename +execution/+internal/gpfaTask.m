function record = gpfaTask(task, runtime)
% GPFATASK Execute one value-only task on one process, preserving failures.
    started = datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX');
    timer = tic;
    record = struct('id', task.id, 'status', 'failed', 'value', [], ...
        'error', struct('identifier', '', 'message', '', 'report', ''), ...
        'execution', struct('startedUTC', string(started), 'finishedUTC', "", 'seconds', NaN, ...
        'worker', 0, 'device', string(task.fitOptions.gpfaBackend.device), ...
        'operationStartedUTC', "", 'operationFinishedUTC', "", ...
        'pythonExecutable', "", 'pythonPID', NaN, 'gpuMemoryAfterCleanup', struct(), 'cleanupError', ""));
    worker = [];
    try
        worker = getCurrentTask();
    catch
        % Parallel Computing Toolbox is optional for serial native tasks.
    end
    if ~isempty(worker), record.execution.worker = worker.ID; end
    if isfield(task.parameters, 'metadata'), record.metadata = task.parameters.metadata; end
    try
        info = struct('pythonExecutable', "", 'pythonPID', NaN);
        if ~isempty(worker) || ismember(string(task.method), ["GPFA_BLOCKINV", "GPFA_MGPLVM"])
            info = execution.internal.configureGPFAWorker(runtime, task.method);
        end
        record.execution.pythonExecutable = info.pythonExecutable;
        record.execution.pythonPID = info.pythonPID;
        record.execution.operationStartedUTC = string(datetime('now', 'TimeZone', 'UTC', ...
            'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX'));
        switch task.kind
            case 'fit'
                [model, inferred] = embedding.fit(task.counts, task.method, task.fitOptions);
                record.value = struct('model', model, 'inferred', inferred);
            case 'fold'
                record.value = embedding.internal.cvTask(task);
                assert(record.value.fitStatus == "ok" && record.value.inferenceStatus == "ok", ...
                    'execution:GPFAFold', '%s', record.value.error);
            otherwise
                error('execution:GPFATask', 'Unknown GPFA task kind.');
        end
        execution.internal.assertValues(record.value);
        record.status = 'complete';
    catch ex
        record.error = struct('identifier', ex.identifier, 'message', ex.message, ...
            'report', getReport(ex, 'extended', 'hyperlinks', 'off'));
    end
    record.execution.operationFinishedUTC = string(datetime('now', 'TimeZone', 'UTC', ...
        'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX'));
    if startsWith(record.execution.device, 'cuda:') && isfinite(record.execution.pythonPID)
        try
            bridge = embedding.internal.gpfaPythonModule();
            record.execution.gpuMemoryAfterCleanup = jsondecode(char( ...
                bridge.release_cuda_cache_json(char(record.execution.device))));
        catch ex
            record.execution.cleanupError = string(ex.message);
            if strcmp(record.status, 'complete')
                record.status = 'failed';
                record.error = struct('identifier', ex.identifier, 'message', ex.message, ...
                    'report', getReport(ex, 'extended', 'hyperlinks', 'off'));
            end
        end
    end
    record.execution.seconds = toc(timer);
    record.execution.finishedUTC = string(datetime('now', 'TimeZone', 'UTC', ...
        'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX'));
end

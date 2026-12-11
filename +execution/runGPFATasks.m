function run = runGPFATasks(tasks, options)
% RUNGPFATASKS Bounded process scheduling with coordinator-owned checkpoints.
%   Internal value-task boundary used by execution.fitGPFABatch and
%   embedding.crossValidate, for every method. Results retain input order, independent of
%   completion order. Admission covers this coordinator, not other programs.
%   No dependency installation, GPU fallback or numerical retry takes place.
    if nargin < 2, options = struct(); end
    opts = execution.options(options, "gpfa");
    assert(isstruct(tasks) && ~isempty(tasks) && all(isfield(tasks, ...
        {'id', 'kind', 'method', 'counts', 'fitOptions', 'parameters'})), ...
        'execution:GPFATask', 'Expected nonempty GPFA value tasks.');
    tasks = tasks(:);
    execution.internal.assertValues(tasks);
    ids = string({tasks.id});
    assert(all(strlength(ids) > 0) && ~any(ismissing(ids)) && numel(unique(ids)) == numel(ids), ...
        'execution:GPFATask', 'Task IDs must be distinct and nonempty.');
    for k = 1:numel(tasks)
        tasks(k).method = upper(string(tasks(k).method));
        assert(isscalar(tasks(k).method) && ismember(tasks(k).method, string(embedding.methods())), ...
            'execution:GPFATask', 'Unsupported method.');
        assert(ismember(string(tasks(k).kind), ["fit", "fold"]), 'execution:GPFATask', 'Unknown task kind.');
        tasks(k).counts = datareader.trials(tasks(k).counts);
        tasks(k).fitOptions = embedding.options(tasks(k).fitOptions);
    end
    current = [];
    try
        current = getCurrentTask();
    catch
        % Serial native backends do not require Parallel Computing Toolbox.
    end
    assert(isempty(current) || strcmp(opts.ExecutionMode, 'serial'), 'execution:NestedPool', ...
        'Use one scheduling layer: parallel sessions OR parallel folds.');
    [tasks, runtime, estimates] = gpfaResources(tasks, opts);
    identityOptions = rmfield(opts, {'Resume', 'RetryFailed', 'OnError', 'CheckpointDirectory'});
    sourceHash = "";
    planHash = "";
    if strlength(opts.CheckpointDirectory) > 0
        % Identity hashes guard resumed checkpoints; without one they only cost time.
        sourceHash = performance.hash(performance.sourceManifest());
        planHash = performance.hash({tasks, sourceHash, identityOptions, runtime});
    end
    records = cell(numel(tasks), 1);
    reused = false(numel(tasks), 1);
    entries = cell(numel(tasks), 1);
    checkpoint = opts.CheckpointDirectory;
    header = struct('schemaVersion', 1, 'planHash', planHash, 'sourceHash', sourceHash, ...
        'ids', ids, 'options', identityOptions, 'runtime', runtime);
    if strlength(checkpoint) > 0
        planFile = fullfile(checkpoint, 'plan.mat');
        manifestFile = fullfile(checkpoint, 'manifest.mat');
        if opts.Resume
            assert(isfile(planFile) && isfile(manifestFile), 'execution:GPFAResume', 'Checkpoint plan/manifest is missing.');
            previous = load(planFile, 'header');
            assert(isequaln(previous.header, header), 'execution:GPFAResume', ...
                'Input, source, Python environment or execution settings changed. Use a new checkpoint directory.');
            previous = load(manifestFile, 'entries');
            entries = previous.entries;
            assert(iscell(entries) && numel(entries) == numel(tasks), 'execution:GPFAResume', 'Invalid checkpoint manifest.');
            for k = 1:numel(tasks)
                if isempty(entries{k}), continue; end
                entry = entries{k};
                file = fullfile(checkpoint, entry.file);
                assert(isfile(file) && strcmp(performance.fileHash(file), entry.sha256), ...
                    'execution:GPFACheckpointCorrupt', 'Missing/corrupt task artifact %d. Preserve it and use a new directory.', k);
                saved = load(file, 'record', 'taskIndex', 'taskPlanHash');
                assert(saved.taskIndex == k && strcmp(saved.taskPlanHash, planHash) && ...
                    strcmp(string(saved.record.id), ids(k)), 'execution:GPFAResume', 'Checkpoint task identity differs.');
                records{k} = saved.record;
                reused(k) = strcmp(saved.record.status, 'complete') || ~opts.RetryFailed;
            end
        else
            contents = dir(checkpoint);
            contents = contents(~ismember(string({contents.name}), [".", ".."]));
            assert(~isfolder(checkpoint) || isempty(contents), ...
                'execution:GPFACheckpoint', 'CheckpointDirectory must be new or empty; use Resume=true for a prior run.');
            if ~isfolder(checkpoint), mkdir(checkpoint); end
            execution.writeAtomic(planFile, struct('header', header));
            writeProgress('running');
        end
    end
    waiting = find(~reused)';
    pool = [];
    cap = 1;
    ramBudget = inf;
    if strcmp(opts.ExecutionMode, 'cohort') && ~isempty(waiting)
        assert(license('test', 'Distrib_Computing_Toolbox'), 'execution:Parallel', ...
            'Parallel Computing Toolbox is required.');
        available = opts.AvailableRAMBytes;
        if isempty(available), environment = performance.environment(); available = environment.availableRAMBytes; end
        assert(isscalar(available) && isfinite(available) && available > 0, 'execution:Memory', ...
            'Supply AvailableRAMBytes when available host RAM cannot be measured.');
        ramBudget = available*opts.MaxEstimatedRAMFraction;
        assert(all(estimates(waiting) <= ramBudget), 'execution:Memory', ...
            'A GPFA task exceeds the conservative host RAM estimate. This is not a VRAM estimate.');
        pool = gcp('nocreate');
        if isempty(pool), pool = execution.internal.startPool(opts.MaxWorkers); end
        assert(~isa(pool, 'parallel.ThreadPool') && pool.NumWorkers <= opts.MaxWorkers, ...
            'execution:Pool', 'Use a process pool with no more than MaxWorkers workers.');
        assert(isempty(pool.FevalQueue.RunningFutures) && isempty(pool.FevalQueue.QueuedFutures), ...
            'execution:GPFABusyPool', 'The process pool has other work. Wait for it or recreate the pool.');
        cap = min([pool.NumWorkers, opts.MaxWorkers, opts.MaxInFlight]);
    end
    started = tic;
    maxActive = 0;
    futures = [];
    guard = execution.internal.FutureGuard();
    cleanup = onCleanup(@()guard.cancel()); %#ok<NASGU>
    if isempty(pool)
        for k = waiting
            record = execution.internal.gpfaTask(tasks(k), runtime);
            maxActive = 1;
            publish(k, record);
            if strcmp(opts.OnError, 'stop') && strcmp(record.status, 'failed'), break; end
        end
    else
        active = [];
        while ~isempty(waiting) || ~isempty(active)
            while ~isempty(waiting) && numel(active) < cap
                position = execution.internal.gpfaAdmission(waiting, active, runtime.devices, ...
                    estimates, ramBudget, opts.MaxFitsPerGPU);
                if isempty(position), break; end
                k = waiting(position);
                waiting(position) = [];
                future = parfeval(pool, @execution.internal.gpfaTask, 1, tasks(k), runtime);
                if isempty(futures), futures = future; else, futures(end+1) = future; end %#ok<AGROW>
                active(end+1) = k; %#ok<AGROW>
                guard.Futures = futures;
                maxActive = max(maxActive, numel(active));
            end
            finished = find(arrayfun(@(f)strcmp(f.State, 'finished'), futures), 1);
            if isempty(finished), pause(.05); continue; end
            k = active(finished);
            try
                record = fetchOutputs(futures(finished));
            catch ex
                record = struct('id', tasks(k).id, 'status', 'failed', 'value', [], ...
                    'error', struct('identifier', ex.identifier, 'message', ex.message, ...
                    'report', getReport(ex, 'extended', 'hyperlinks', 'off')), ...
                    'execution', struct('device', runtime.devices(k), 'worker', NaN));
            end
            futures(finished) = [];
            active(finished) = [];
            guard.Futures = futures;
            publish(k, record);
            if strcmp(opts.OnError, 'stop') && strcmp(record.status, 'failed'), break; end
        end
    end
    guard.cancel();
    statuses = repmat("not-run", numel(tasks), 1);
    for k = 1:numel(tasks)
        if ~isempty(records{k}), statuses(k) = string(records{k}.status); end
    end
    status = 'complete';
    if any(statuses ~= "complete"), status = 'partial'; end
    run = struct('schemaVersion', 1, 'records', {records}, 'status', status, ...
        'summary', table(ids(:), string({tasks.method})', statuses, runtime.devices, reused, ...
        'VariableNames', {'id', 'method', 'status', 'device', 'reused'}), ...
        'execution', struct('options', opts, 'runtime', runtime, 'planHash', planHash, ...
        'sourceHash', sourceHash, 'actualMaxInFlight', maxActive, 'wallSeconds', toc(started), ...
        'scope', 'Admission within this coordinator only; not a VRAM reservation'), ...
        'acceptance', 'Completed operations do not establish model convergence or scientific acceptance');
    writeProgress(status);
    if strlength(checkpoint) > 0
        execution.writeAtomic(fullfile(checkpoint, 'summary.mat'), struct('run', run), true);
    end
    assert(~strcmp(opts.OnError, 'stop') || strcmp(status, 'complete'), 'execution:GPFAFailedRun', ...
        'Run incomplete. Completed checkpoints and failed task records were retained.');

    function publish(index, record)
        records{index} = record;
        if strlength(checkpoint) == 0, return; end
        [~, suffix] = fileparts(tempname(checkpoint));
        relative = fullfile('tasks', sprintf('%06d_%s.mat', index, suffix));
        digest = execution.writeAtomic(fullfile(checkpoint, relative), ...
            struct('record', record, 'taskIndex', index, 'taskPlanHash', planHash));
        entries{index} = struct('file', relative, 'sha256', digest);
        writeProgress('running');
    end

    function writeProgress(state)
        if strlength(checkpoint) == 0, return; end
        execution.writeAtomic(fullfile(checkpoint, 'manifest.mat'), ...
            struct('planHash', planHash, 'status', state, 'entries', {entries}), true);
    end
end

function [tasks, runtime, estimates] = gpfaResources(tasks, opts)
% gpfaResources Resolve devices once on the coordinator, without loading pyenv.
    root = fileparts(fileparts(mfilename('fullpath')));
    runtime = struct('pythonExecutable', opts.PythonExecutable, 'environment', struct(), ...
        'cudaVisibleDevices', string(getenv('CUDA_VISIBLE_DEVICES')), ...
        'cudaDeviceOrder', string(getenv('CUDA_DEVICE_ORDER')), ...
        'matlabRelease', string(version('-release')), 'devices', strings(numel(tasks), 1));
    needsPython = any(ismember(string({tasks.method}), ["GPFA_BLOCKINV", "GPFA_MGPLVM"]));
    if needsPython
        if strlength(runtime.pythonExecutable) == 0
            configured = pyenv;
            runtime.pythonExecutable = string(configured.Executable);
        end
        assert(isfile(runtime.pythonExecutable), 'execution:GPFAPython', ...
            'Supply PythonExecutable for the installed MATLAB-compatible GPFA environment.');
        [found, attributes] = fileattrib(runtime.pythonExecutable);
        assert(found, 'execution:GPFAPython', 'Cannot locate the Python executable.');
        runtime.pythonExecutable = string(attributes.Name);
        info = installation.pythonProbe(runtime.pythonExecutable, root, ["verify", ...
            "--requirements", fullfile(root, 'python', 'requirements-gpfa.txt'), ...
            "--backend-dir", fullfile(root, 'python'), "--verify-gpfa"]);
        policy = installation.compatiblePython(version('-release'));
        [valid, reason] = installation.validPython(info.interpreter, policy);
        assert(valid, 'execution:GPFAPython', '%s', reason);
        runtime.environment = info;
        % Retain the venv entry point. probe().executable resolves Unix symlinks
        % and can identify the base interpreter instead of its virtual environment.
    end
    estimates = zeros(numel(tasks), 1);
    gpuTask = 0;
    for k = 1:numel(tasks)
        p = embedding.options(tasks(k).fitOptions);
        requested = string(p.gpfaBackend.device);
        device = "cpu";
        if string(tasks(k).method) == "GPFA_MGPLVM"
            available = runtime.environment.backends.cudaAvailable;
            if requested == "auto" && available
                gpuTask = gpuTask+1;
                device = "cuda:"+opts.GPUDevices(mod(gpuTask-1, numel(opts.GPUDevices))+1);
            elseif startsWith(requested, 'cuda')
                assert(available, 'execution:GPFACUDA', 'CUDA was requested but is unavailable.');
                if requested == "cuda", requested = "cuda:0"; end
                ordinal = str2double(extractAfter(requested, 'cuda:'));
                assert(ismember(ordinal, opts.GPUDevices), 'execution:GPFACUDA', ...
                    'Requested %s is excluded by GPUDevices.', requested);
                device = requested;
            end
            if startsWith(device, 'cuda')
                ordinal = str2double(extractAfter(device, 'cuda:'));
                assert(ordinal < runtime.environment.backends.cudaDeviceCount, 'execution:GPFACUDA', ...
                    'Requested %s does not exist in this Python environment.', device);
            end
        else
            assert(ismember(requested, ["auto", "cpu"]), 'execution:GPFACUDA', ...
                '%s is a CPU backend; use device auto or cpu.', tasks(k).method);
        end
        p.gpfaBackend.device = char(device);
        tasks(k).fitOptions = p;
        runtime.devices(k) = device;
        estimates(k) = performance.estimateMemory(struct('counts', {tasks(k).counts}), ...
            struct('dimensions', p.dimension));
    end
end

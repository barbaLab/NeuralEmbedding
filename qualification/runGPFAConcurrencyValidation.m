function report = runGPFAConcurrencyValidation(outputDir, pythonExe, options)
% RUNGPFACONCURRENCYVALIDATION Explicit workstation-only concurrency checks.
%   No installation. Requires all GPFA backends and a two-worker process pool.
%   RequireCUDA=true checks exclusive GPU admission. SharedGPU=true also
%   requires overlapping backend fit intervals on the first selected GPU. GPUDevices=[0 1]
%   adds explicit multi-GPU assignment checks. Nothing silently skips a check
%   selected by these flags. No claim of simultaneous CUDA kernel execution.
    arguments
        outputDir (1,1) string
        pythonExe (1,1) string
        options.RequireCUDA (1,1) logical = false
        options.SharedGPU (1,1) logical = false
        options.GPUDevices (1,:) double = 0
        options.MaxIterations (1,1) double {mustBeInteger, mustBePositive} = 100
        options.RequireAccepted (1,1) logical = false
        options.AvailableRAMBytes (1,1) double {mustBePositive} = 16*1024^3
    end
    root = fileparts(fileparts(mfilename('fullpath')));
    execution.options(struct('GPUDevices', options.GPUDevices), "gpfa");
    setupNeuralEmbedding;
    addpath(fullfile(root, 'tests', 'fixtures'));
    assert(~isfolder(outputDir) && ~isfile(outputDir), 'validation:Output', 'Use a new output directory.');
    assert(~options.SharedGPU || options.RequireCUDA, 'validation:Options', 'SharedGPU requires RequireCUDA=true.');
    mkdir(outputDir);
    report = struct('status', 'running', 'matlabRelease', string(version('-release')), ...
        'options', options, 'pythonExe', pythonExe, 'checks', struct(), ...
        'scope', 'Process admission/parity; RequireAccepted additionally gates every compared fit and CV fold; no simultaneous-kernel or biological claim');
    writeReport();
    try
        [counts, ~, p] = gpfaBackendFixture(10, 4, 32, 2);
        p.maxIterations = options.MaxIterations;
        p.gpfaBackend.device = 'cpu';
        jobs = repmat(struct('id', "", 'counts', {counts}, 'method', "", 'fitOptions', p), 2, 1);
        jobs(1).id = "session-a";
        jobs(2).id = "session-b";
        jobs(2).fitOptions.seed = p.seed+1;
        serialOptions = struct('PythonExecutable', pythonExe);
        parallelOptions = struct('ExecutionMode', 'cohort', 'MaxWorkers', 2, 'MaxInFlight', 2, ...
            'PythonExecutable', pythonExe, 'AvailableRAMBytes', options.AvailableRAMBytes);
        methods = ["GPFA", "GPFA_BLOCKINV", "GPFA_MGPLVM", "GPFA_FREQUENCY"];
        for method = methods
            [jobs.method] = deal(method);
            for k = 1:numel(jobs)
                jobs(k).fitOptions.gpfaBackend = p.gpfaBackend;
                if method == "GPFA_MGPLVM"
                    jobs(k).fitOptions.gpfaBackend.inferMaxSteps = options.MaxIterations;
                end
            end
            reference = embedding.fitGPFABatch(jobs, serialOptions);
            parallelOptions.CheckpointDirectory = fullfile(outputDir, method+"-cpu");
            concurrent = embedding.fitGPFABatch(jobs, parallelOptions);
            compareFits(reference, concurrent, options.RequireAccepted);
            if method == "GPFA_MGPLVM"
                assert(concurrent.records{1}.execution.pythonPID ~= concurrent.records{2}.execution.pythonPID, ...
                    'validation:PythonIsolation', 'Independent concurrent fits shared a Python host.');
                assert(backendOverlap(concurrent), 'validation:CPUOverlap', ...
                    'No overlapping CPU backend fits were demonstrated; inspect timings or increase the explicit budget.');
            end
            assert(concurrent.execution.actualMaxInFlight == 2, 'validation:Concurrency', 'Two tasks were not admitted.');
            report.checks.(method) = struct('serialProcessParity', true, ...
                'workerOperationOverlap', operationOverlap(concurrent), 'checkpoint', parallelOptions.CheckpointDirectory);
            resumedOptions = parallelOptions;
            resumedOptions.Resume = true;
            resumed = embedding.fitGPFABatch(jobs, resumedOptions);
            assert(all(resumed.summary.reused) && resumed.execution.actualMaxInFlight == 0, ...
                'validation:Resume', 'Verified completed tasks were rerun.');
            report.checks.(method).resume = true;
            writeReport();
        end
        % Failure stays visible and successful records survive an explicit retry.
        [jobs.method] = deal("GPFA_FREQUENCY");
        jobs(2).fitOptions.dimension = 99;
        parallelOptions.CheckpointDirectory = fullfile(outputDir, 'failure-recovery');
        failed = embedding.fitGPFABatch(jobs, parallelOptions);
        assert(failed.summary.status(1) == "complete" && failed.summary.status(2) == "failed", ...
            'validation:Failure', 'An invalid fit was hidden or destroyed an independent successful result.');
        parallelOptions.Resume = true;
        parallelOptions.RetryFailed = true;
        retried = embedding.fitGPFABatch(jobs, parallelOptions);
        assert(retried.summary.reused(1) && ~retried.summary.reused(2) && retried.summary.status(2) == "failed", ...
            'validation:Retry', 'Explicit retry did not preserve the successful task.');
        report.checks.failureRecovery = true;
        % Wrong inputs must not reuse an old checkpoint.
        jobs(2).fitOptions.dimension = 2;
        try
            embedding.fitGPFABatch(jobs, parallelOptions);
            error('validation:ResumeAccepted', 'Changed input unexpectedly reused a checkpoint.');
        catch ex
            assert(strcmp(ex.identifier, 'execution:GPFAResume'), 'validation:ResumeIdentity', '%s', ex.message);
        end
        report.checks.changedInputRejected = true;
        % Exercise the new fold dispatch, including held-out contracts and order.
        foldOptions = struct('design', "flat", 'folds', 2, 'seed', 13, 'fitOptions', p, ...
            'score', "prediction", 'targets', .2);
        foldOptions.execution = serialOptions;
        serialFolds = embedding.crossValidate(counts, 'GPFA_FREQUENCY', [1 2], foldOptions);
        foldOptions.execution = rmfield(parallelOptions, {'CheckpointDirectory', 'Resume', 'RetryFailed'});
        parallelFolds = embedding.crossValidate(counts, 'GPFA_FREQUENCY', [1 2], foldOptions);
        assert(isequal(serialFolds.outerFoldId, parallelFolds.outerFoldId), 'validation:Folds', 'Partitions changed.');
        serialSeeds = cellfun(@(r)r.seed, serialFolds.folds);
        parallelSeeds = cellfun(@(r)r.seed, parallelFolds.folds);
        assert(isequal(serialSeeds, parallelSeeds), 'validation:Folds', 'Seeds changed.');
        assert(isequal(serialFolds.summary.fitAccepted, parallelFolds.summary.fitAccepted) && ...
            isequal(isfinite(serialFolds.summary.score), isfinite(parallelFolds.summary.score)), ...
            'validation:Folds', 'Parallel fold acceptance/score availability changed.');
        finiteScores = isfinite(serialFolds.summary.score);
        assert(all(abs(serialFolds.summary.score(finiteScores)-parallelFolds.summary.score(finiteScores)) < 1e-7), ...
            'validation:Folds', 'Parallel held-out scores changed.');
        if options.RequireAccepted
            assert(all(serialFolds.summary.fitAccepted) && all(finiteScores), ...
                'validation:FoldAcceptance', 'A fold was rejected or unscored.');
        end
        report.checks.foldParity = true;
        if options.RequireCUDA
            [jobs.method] = deal("GPFA_MGPLVM");
            firstGPU = options.GPUDevices(1);
            for k = 1:2
                jobs(k).fitOptions.gpfaBackend.device = char("cuda:"+firstGPU);
                jobs(k).fitOptions.gpfaBackend.inferMaxSteps = options.MaxIterations;
            end
            serialOptions.GPUDevices = firstGPU;
            reference = embedding.fitGPFABatch(jobs, serialOptions);
            gpuOptions = rmfield(parallelOptions, {'Resume', 'RetryFailed'});
            gpuOptions.GPUDevices = firstGPU;
            gpuOptions.MaxFitsPerGPU = 1;
            gpuOptions.CheckpointDirectory = fullfile(outputDir, 'gpu-exclusive');
            exclusive = embedding.fitGPFABatch(jobs, gpuOptions);
            compareFits(reference, exclusive, options.RequireAccepted);
            assert(exclusive.execution.actualMaxInFlight == 1 && ~backendOverlap(exclusive), ...
                'validation:GPUAdmission', 'Default GPU admission allowed overlapping fits.');
            report.checks.gpuExclusive = true;
            if options.SharedGPU
                gpuOptions.MaxFitsPerGPU = 2;
                gpuOptions.CheckpointDirectory = fullfile(outputDir, 'gpu-shared');
                shared = embedding.fitGPFABatch(jobs, gpuOptions);
                compareFits(reference, shared, options.RequireAccepted);
                assert(shared.execution.actualMaxInFlight == 2 && backendOverlap(shared), ...
                    'validation:GPUOverlap', 'No overlapping GPU backend fits were demonstrated; inspect timings or increase the explicit budget.');
                assert(shared.records{1}.execution.pythonPID ~= shared.records{2}.execution.pythonPID, ...
                    'validation:PythonIsolation', 'GPU jobs shared a Python host.');
                report.checks.gpuShared = true;
            end
            if numel(options.GPUDevices) > 1
                for k = 1:2, jobs(k).fitOptions.gpfaBackend.device = 'auto'; end
                gpuOptions.GPUDevices = options.GPUDevices;
                gpuOptions.MaxFitsPerGPU = 1;
                gpuOptions.CheckpointDirectory = fullfile(outputDir, 'gpu-multiple');
                multi = embedding.fitGPFABatch(jobs, gpuOptions);
                compareFits(reference, multi, options.RequireAccepted);
                expected = "cuda:"+options.GPUDevices(1:2)';
                assert(isequal(multi.summary.device, expected), 'validation:GPUAssignment', 'GPU assignment changed.');
                report.checks.gpuMultiple = true;
            end
        end
        report.status = 'passed';
        writeReport();
    catch ex
        report.status = 'failed';
        report.error = getReport(ex, 'extended', 'hyperlinks', 'off');
        writeReport();
        rethrow(ex);
    end

    function writeReport()
        execution.writeAtomic(fullfile(outputDir, 'concurrency-report.mat'), struct('report', report), true);
    end
end

function compareFits(reference, actual, requireAccepted)
    assert(strcmp(reference.status, 'complete') && strcmp(actual.status, 'complete'), ...
        'validation:FitFailure', 'Inspect per-task errors; a requested fit did not complete.');
    for k = 1:numel(reference.records)
        gateA = embedding.fitAcceptance(reference.records{k}.value.model);
        gateB = embedding.fitAcceptance(actual.records{k}.value.model);
        assert(gateA.accepted == gateB.accepted, 'validation:AcceptanceParity', ...
            'Serial and worker fits disagreed about fit acceptance.');
        if requireAccepted
            assert(gateA.accepted && gateB.accepted, 'validation:FitAcceptance', ...
                'A required serial/concurrent fit was rejected: %s / %s.', gateA.reason, gateB.reason);
        end
        a = cat(2, reference.records{k}.value.inferred.latent{:});
        b = cat(2, actual.records{k}.value.inferred.latent{:});
        assert(isequal(size(a), size(b)) && all(isfinite(b), 'all'), 'validation:Latents', 'Invalid latent output.');
        % Same device/seed/budget should agree numerically. Tolerate library
        % reduction differences, but never accept an arbitrary subspace match.
        difference = norm(a-b, 'fro')/max(1, norm(a, 'fro'));
        assert(difference < 1e-6, 'validation:Parity', 'Serial/process relative latent difference is %g.', difference);
    end
end

function overlaps = operationOverlap(run)
    first = run.records{1}.execution;
    second = run.records{2}.execution;
    format = 'yyyy-MM-dd''T''HH:mm:ss.SSSXXX';
    a = datetime(first.operationStartedUTC, 'InputFormat', format, 'TimeZone', 'UTC');
    b = datetime(first.operationFinishedUTC, 'InputFormat', format, 'TimeZone', 'UTC');
    c = datetime(second.operationStartedUTC, 'InputFormat', format, 'TimeZone', 'UTC');
    d = datetime(second.operationFinishedUTC, 'InputFormat', format, 'TimeZone', 'UTC');
    overlaps = max(a,c) < min(b,d);
end

function overlaps = backendOverlap(run)
    a = run.records{1}.value.model.backendInfo;
    b = run.records{2}.value.model.backendInfo;
    overlaps = max(a.fitStartedUnix, b.fitStartedUnix) < min(a.fitFinishedUnix, b.fitFinishedUnix);
end

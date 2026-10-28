function report = run_scaling(sessions, cfg, audit, outDir, p)
% RUN_SCALING Repeated fixed-plan throughput across process-worker counts.
%   report = run_scaling(sessions,cfg,audit,newDirectory,options) locks the
%   source/input/job plan, obtains a serial oracle, then randomizes the order
%   of the requested 1/2/4/8-worker configurations. Each has one warmup and
%   three timed repetitions by default. Existing pools must be closed first.
%
%   Pool startup is measured separately. Every scientific record is compared
%   with the same serial oracle; failed and skipped jobs remain in the report.
%   Configurations exceeding the conservative available-RAM bound are marked
%   resourceLimited with NaN timings, never assigned an invented speedup.
%
%   CSV/MAT outputs record wall time, actual maximum in-flight jobs, active
%   fraction, verified/failing jobs, speedup, efficiency and session-areas/hour.
%   Only pools created by this benchmark are closed on exit.
%
%   See also syntheticFixture, execution.runJobs, performance.environment.
    if nargin < 5
        p = struct();
    end
    d = struct('WorkerCounts', [1 2 4 8], 'Repetitions', 3, 'Warmups', 1, 'Seed', 432);
    assert(isempty(setdiff(fieldnames(p), fieldnames(d))), 'performance:Options', 'Unknown scaling option.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f)
            p.(f) = d.(f);
        end
    end
    validateattributes(p.WorkerCounts, {'numeric'}, {'vector', 'integer', 'positive', 'finite', 'nonempty'});
    assert(numel(unique(p.WorkerCounts)) == numel(p.WorkerCounts) && ismember(1, p.WorkerCounts), ...
        'performance:Options', 'WorkerCounts must be unique and include the serial timing baseline.');
    validateattributes(p.Repetitions, {'numeric'}, {'scalar', 'integer', 'positive', 'finite'});
    validateattributes(p.Warmups, {'numeric'}, {'scalar', 'integer', 'nonnegative', 'finite'});
    assert(~isfolder(outDir), 'performance:LockedOutput', 'Choose a new benchmark directory.');
    assert(isempty(gcp('nocreate')), 'performance:Pool', 'Close the existing pool before a scaling experiment.');
    mkdir(outDir);
    plan = execution.planJobs(sessions, cfg, audit);
    save(fullfile(outDir, 'fixture.mat'), 'sessions', 'cfg', 'audit', 'plan', 'p', '-v7.3');
    stream = RandStream('Threefry', 'Seed', p.Seed);
    order = p.WorkerCounts(randperm(stream, numel(p.WorkerCounts)));
    % Freeze the numerical serial reference before randomized timing order.
    reference = execution.runJobs(plan, sessions, cfg, fullfile(outDir, 'oracle'), struct(), audit);
    rows = {};
    environment = performance.environment();
    for workers = order
        pool = [];
        startup = 0;
        resource = performance.environment();
        required = workers*max([plan.EstimatedBytes]);
        if workers > 1 && isfinite(resource.availableRAMBytes) && required > resource.availableRAMBytes*.6
            for rep = 1:p.Repetitions
                rows{end+1} = table(workers, rep, NaN, 0, 0, NaN, NaN, NaN, 0, "resourceLimited", ...
                    'VariableNames', {'Workers', 'Repetition', 'Seconds', 'PoolStartupSeconds', ...
                    'MaxInFlight', 'ActiveFraction', 'FailedJobs', 'SkippedJobs', 'VerifiedJobs', 'Status'});  %#ok<AGROW>
            end
            continue
        end
        if workers > 1
            began = tic;
            pool = execution.internal.startPool(workers);
            startup = toc(began);
        end
        cleanup = onCleanup(@()closePool(pool));
        mode = 'serial';
        if workers > 1
            mode = 'cohort';
        end
        % EstimatedBytes includes process residency. Freeze the available-RAM
        % budget BEFORE pool startup so warm runs do not count those workers twice.
        opts = execution.options(struct('ExecutionMode', mode, 'MaxWorkers', workers, 'MaxInFlight', workers, ...
            'AvailableRAMBytes', resource.availableRAMBytes));
        for rep = 1:(p.Warmups+p.Repetitions)
            path = fullfile(outDir, sprintf('workers%02d_repeat%02d', workers, rep));
            began = tic;
            result = execution.runJobs(plan, sessions, cfg, path, opts, audit);
            seconds = toc(began);
            parity = performance.compareResults(result.results, reference.results, struct('AbsTol', 1e-7, ...
                'RelTol', 1e-6));
            assert(parity.passed, 'performance:Parity', 'Worker-count parity failed.');
            if rep > p.Warmups
                m = result.execution.manifest;
                rows{end+1} = table(workers, rep-p.Warmups, seconds, startup, m.actualMaxInFlight, ...
                    m.activeJobSeconds/(max(1, m.actualMaxInFlight)*seconds), m.nFailed, m.nSkipped, ...
                    m.nVerified, string(m.status), 'VariableNames', {'Workers', 'Repetition', 'Seconds', 'PoolStartupSeconds', ...
                    'MaxInFlight', 'ActiveFraction', 'FailedJobs', 'SkippedJobs', 'VerifiedJobs', 'Status'});  %#ok<AGROW>
            end
        end
        clear cleanup;
    end
    report = struct('results', vertcat(rows{:}), 'options', p, 'environment', environment, 'planHash', ...
        performance.hash(plan));
    serial = median(report.results.Seconds(report.results.Workers == 1));
    report.results.Speedup = serial./report.results.Seconds;
    report.results.Efficiency = report.results.Speedup./report.results.Workers;
    report.results.SessionAreasPerHour = numel(plan)*3600./report.results.Seconds;
    save(fullfile(outDir, 'results.mat'), 'report', '-v7.3');
    writetable(report.results, fullfile(outDir, 'scaling.csv'));
end
function closePool(pool)
    if ~isempty(pool) && isvalid(pool)
        delete(pool);
    end
end

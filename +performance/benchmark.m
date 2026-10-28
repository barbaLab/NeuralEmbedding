function report = benchmark(fixture, p)
% BENCHMARK Lock inputs and collect repeated serial timings with parity checks.
%   report = performance.benchmark(fixture,options) requires FIXTURE fields
%   id, input, options and run (function handle accepting input/options).
%   OPTIONS specifies a new OutputDirectory, Warmups (1), Repetitions (3),
%   fixed Seed, optional saved Reference, and an optional separate Profile pass.
%
%   Warmups are excluded. Each repetition uses identical inputs/seeds and is
%   checked against the supplied/frozen reference. Failures remain in jobs.
%   Outputs include the environment/source manifest, input/config hashes,
%   job/stage timings, raw results and a locked parity_reference.mat.
%
%   Stage timers are inclusive: parent and nested stage totals overlap.
%   Profile overhead is excluded from production timing. Process-lifetime
%   working-set peaks are labeled and never described as per-kernel peaks.
%
%   See also performance.options, performance.report, run_scaling.
    if nargin < 2
        p = struct();
    end
    p = performance.options(p);
    profiler = profile('status');
    assert(strcmpi(profiler.ProfilerStatus, 'off'), 'performance:Profiler', ...
        'Stop the existing profiler before collecting production timings.');
    assert(all(isfield(fixture, {'id', 'input', 'options', 'run'})), 'performance:Fixture', 'Incomplete fixture.');
    assert(~isempty(p.OutputDirectory) && ~isfolder(p.OutputDirectory) && ~isfile(p.OutputDirectory), ...
        'performance:LockedOutput', 'Choose a new output directory.');
    assert(strcmp(p.Mode, 'serial'), 'performance:Mode', 'Use benchmarks/run_scaling for cohort scaling.');
    mkdir(p.OutputDirectory);
    env = performance.environment();
    manifest = struct('schemaVersion', 1, 'specVersion', 'NE-PERF-001/1.0', 'fixtureId', fixture.id, ...
        'inputHash', performance.hash(fixture.input), 'configHash', performance.hash(fixture.options), ...
        'sourceManifestHash', env.sourceManifestHash, 'seed', p.Seed, ...
        'runner', func2str(fixture.run), 'createdUTC', char(datetime('now', 'TimeZone', 'UTC')));
    save(fullfile(p.OutputDirectory, 'fixture.mat'), 'fixture', '-v7.3');
    writeJSON(fullfile(p.OutputDirectory, 'manifest.json'), manifest);
    jsonEnvironment = rmfield(env, 'sourceManifest');
    writeJSON(fullfile(p.OutputDirectory, 'environment.json'), jsonEnvironment);
    writetable(env.sourceManifest, fullfile(p.OutputDirectory, 'code_manifest.csv'));
    old = rng; restore = onCleanup(@()rng(old));  %#ok<NASGU>
    performance.recordStage('reset', false);
    stopTimer = onCleanup(@()performance.recordStage('reset', false));  %#ok<NASGU>
    for j = 1:p.Warmups
        rng(p.Seed);
        fixture.run(fixture.input, fixture.options);
    end
    outputs = cell(p.Repetitions, 1);
    seconds = zeros(p.Repetitions, 1);
    passed = false(p.Repetitions, 1);
    errors = strings(p.Repetitions, 1);
    stages = {};
    scientificFailures = nan(p.Repetitions, 1);
    oracle = p.Reference;
    for j = 1:p.Repetitions
        rng(p.Seed);
        performance.recordStage('reset', true);
        started = tic;
        try
            outputs{j} = fixture.run(fixture.input, fixture.options);
            scientificFailures(j) = performance.failureCount(outputs{j});
            if isempty(oracle)
                oracle = outputs{j};
            end
            parity = performance.compareResults(outputs{j}, oracle, struct('AbsTol', 1e-7, 'RelTol', 1e-6));
            passed(j) = parity.passed;
            if ~passed(j)
                errors(j) = strjoin(parity.issues, '; ');
            end
        catch ex
            errors(j) = string(getReport(ex, 'extended', 'hyperlinks', 'off'));
        end
        seconds(j) = toc(started); t = performance.recordStage('get'); t.Repetition = repmat(j, height(t), 1); stages{j} = t;  %#ok<AGROW>
    end
    performance.recordStage('reset', false);
    report = struct('environment', env, 'options', p, 'runManifest', manifest, ...
        'jobs', table((1:p.Repetitions)', seconds, passed, errors, scientificFailures, 'VariableNames', {'Repetition', 'Seconds', 'Passed', 'Error', 'ScientificFailedJobs'}), ...
        'stages', vertcat(stages{:}), 'results', {outputs}, 'status', 'complete');
    if ~all(passed)
        report.status = 'failed';
    end
    save(fullfile(p.OutputDirectory, 'parity_reference.mat'), 'oracle', '-v7.3');
    save(fullfile(p.OutputDirectory, 'results.mat'), 'report', '-v7.3');
    writetable(report.jobs, fullfile(p.OutputDirectory, 'job_times.csv'));
    writetable(report.stages, fullfile(p.OutputDirectory, 'stage_times.csv'));
    performance.report(p.OutputDirectory);
    if p.Profile
        prior = profile('status');
        assert(strcmpi(prior.ProfilerStatus, 'off'), 'performance:Profiler', 'Stop the existing profiler first.');
        profile clear;
        profile on;
        cleanup = onCleanup(@()profile('off'));
        rng(p.Seed);
        fixture.run(fixture.input, fixture.options);
        profile off;
        clear cleanup;
        profiling = profile('info');
        save(fullfile(p.OutputDirectory, 'profile.mat'), 'profiling');
    end
end
function writeJSON(path, value)
    f = fopen(path, 'w');
    assert(f >= 0, 'performance:Output', 'Cannot write %s.', path);
    c = onCleanup(@()fclose(f));  %#ok<NASGU>
    fprintf(f, '%s', jsonencode(value, 'PrettyPrint', true));
end

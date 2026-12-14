function tests = testJobScheduler
    tests = functiontests(localfunctions);
end
function [sessions, cfg] = fixture()
    s = RandStream('Threefry', 'Seed', 63);
    D = cell(8, 1);
    for k = 1:8
        D{k} = randi(s, 5, 6, 16);
    end
    one = struct('animal', "synthetic", 'session', "one", 'phase', "Pre", 'counts', {D}, ...
        'time', (0:15)*.02, 'binWidthMs', 20, 'unitIds', "u"+string((1:6)'), ...
        'area', repelem(["A";"B"], 3), 'trialIds', (1:8)', 'groupIds', repelem((1:4)', 2));
    sessions = repmat(one, 2, 1);
    sessions(2).session = "two";
    sessions(2).phase = "Post";
    cfg = struct('seed', 7, 'areas', ["A", "B"], 'methods', "PCA", 'dimensions', 1, ...
        'outerFolds', 2, 'innerFolds', 2, 'foldMode', 'blocked', 'binWidthMs', 20, ...
        'fitOptions', embedding.options(), 'nShuffle', 3, 'null', 'circularShift', 'useParallel', false);
end
function testSerialResumeAndCorruption(t)
    [s, c] = fixture(); p = execution.planJobs(s, c); path = tempname; cleanup = onCleanup(@()clean(path));  %#ok<NASGU>
    r = execution.runJobs(p, s, c, path);
    t.verifyEqual(r.execution.status, 'complete');
    t.verifyEqual(string({p.BaseSeed}), ["8", "8", "9", "9"]);
    t.verifyEqual(r.validation.session, [repmat("one", 4, 1);repmat("two", 4, 1)]);
    before = dir(fullfile(path, p(1).RelativeArtifactPath));
    q = execution.runJobs(p, s, c, path, struct('Resume', true));
    after = dir(fullfile(path, p(1).RelativeArtifactPath));
    t.verifyEqual(before.datenum, after.datenum);
    t.verifyEqual(q.results, r.results);
    file = fullfile(path, p(1).RelativeArtifactPath);
    f = fopen(file, 'a');
    fprintf(f, 'broken');
    fclose(f);
    v = execution.verifyRun(p, path);
    t.verifyFalse(v.Verified(1));
    q = execution.runJobs(p, s, c, path, struct('Resume', true));
    t.verifyTrue(performance.compareResults(q.results, r.results).passed);
    c.seed = 99;
    changed = execution.planJobs(s, c);
    t.verifyError(@()execution.runJobs(changed, s, c, path, struct('Resume', true)), 'execution:ResumeMismatch');
end
function testMissingAreaAndIncompleteRun(t)
    [s, c] = fixture();
    c.areas = ["A", "missing"];
    p = execution.planJobs(s, c);
    path = tempname; cleanup = onCleanup(@()clean(path));  %#ok<NASGU>
    r = execution.runJobs(p, s, c, path);
    t.verifyEqual(r.execution.status, 'partial');
    t.verifyEqual(sum(r.execution.integrity.Status == "skipped"), 2);
    t.verifyEmpty(r.results{1, 2});
    t.verifyTrue(all(strlength(r.jobs.Error(r.jobs.Area == "missing")) > 0));
end
function testInfrastructureFailureRecoveryAndResumeTimings(t)
    [s, c] = fixture();
    s = s(1);
    c.areas = "A";
    p = execution.planJobs(s, c);
    path = tempname; cleanup = onCleanup(@()clean(path));  %#ok<NASGU>
    folder = fileparts(fullfile(path, p(1).RelativeArtifactPath));
    parent = fileparts(folder);
    mkdir(parent);
    f = fopen(folder, 'w');
    fprintf(f, 'Simulated blocked output directory');
    fclose(f);
    failed = execution.runJobs(p, s, c, path);
    t.verifyEqual(failed.execution.status, 'partial');
    t.verifyEqual(failed.execution.manifest.nMissing, 1);
    t.verifyNotEmpty(failed.execution.manifest.infrastructureErrors{1});
    assert(strcmp(fileparts(folder), fullfile(path, 'jobs')));
    delete(folder);
    repaired = execution.runJobs(p, s, c, path, struct('Resume', true));
    t.verifyEqual(repaired.execution.status, 'complete');
    t.verifyEqual(repaired.execution.manifest.actualMaxInFlight, 1);
    resumed = execution.runJobs(p, s, c, path, struct('Resume', true));
    t.verifyEqual(resumed.execution.manifest.actualMaxInFlight, 0);
    t.verifyEqual(resumed.execution.manifest.activeJobSeconds, 0);
end
function testParallelPlanAndOutputParity(t)
    t.assumeTrue(logical(license('test', 'Distrib_Computing_Toolbox')));
    [s, c] = fixture();
    p = execution.planJobs(s, c);
    a = tempname; b = tempname; cleanup = onCleanup(@()cleanBoth(a, b));  %#ok<NASGU>
    pool = gcp('nocreate');
    owned = isempty(pool);
    if owned
        pool = parpool('Processes', 2);
    end
    poolCleanup = onCleanup(@()closeOwned(pool, owned));  %#ok<NASGU>
    serial = execution.runJobs(p, s, c, a);
    parallel = execution.runJobs(p, s, c, b, struct('ExecutionMode', 'cohort', 'MaxWorkers', pool.NumWorkers, ...
        'MaxInFlight', min(2, pool.NumWorkers), 'AvailableRAMBytes', 8*1024^3));
    report = performance.compareResults(parallel.results, serial.results);
    t.verifyTrue(report.passed, strjoin(string(report.issues), newline));
    t.verifyEqual(parallel.validation, serial.validation);
    t.verifyEqual(parallel.execution.manifest.nVerified, 4);
    innerPath = tempname; innerCleanup = onCleanup(@()clean(innerPath));  %#ok<NASGU>
    inner = execution.runJobs(p, s, c, innerPath, struct('ExecutionMode', 'inner', 'MaxWorkers', pool.NumWorkers, ...
        'MaxInFlight', min(2, pool.NumWorkers), 'AvailableRAMBytes', 8*1024^3));
    policy = struct('IgnoreFields', {{'fitTimeUTC', 'createdUTC', 'iterationSeconds', 'matlabVersion', ...
        'useParallel', 'ExecutionMode', 'AvailableRAMBytes', 'actualMaxInFlight'}});  % execution metadata
    report = performance.compareResults(inner.results, serial.results, policy);
    t.verifyTrue(report.passed, strjoin(string(report.issues), newline));
    t.verifyEqual(inner.execution.manifest.actualWorkerCount, pool.NumWorkers);
end
function closeOwned(p, owned)
    if owned && isvalid(p)
        delete(p);
    end
end
function cleanBoth(a, b)
    clean(a);
    clean(b);
end
function clean(path)
    assert(strcmpi(fileparts(path), strip(tempdir, 'right', filesep)));
    if isfolder(path)
        rmdir(path, 's');
    end
end

function tests = testCheckpointResume
    tests = functiontests(localfunctions);
end
function in = fixture()
    t = (0:23)'*.02;
    Z = cell(8, 1);
    D = Z;
    stream = RandStream('Threefry', 'Seed', 12);
    for j = 1:8
        Z{j} = [cos(t+j*.07), sin(t+j*.07)];
        D{j} = randi(stream, 5, 5, 24);
    end
    meta = struct('AnimalID', "A", 'SessionID', "S", 'Area', "RFA", 'Phase', "Pre", ...
        'ConditionID', "reach", 'TrialID', "t"+string((1:8)'), 'unitIDs', "u"+string((1:5)'), ...
        'coordinates', struct('name', 'geometry', 'units', 'a.u.', 'causal', false, 'supervision', 'unsupervised'), ...
        'preprocessing', struct(), 'rawCounts', {D}, 'unitMatchingValidated', true);
    in = metrics.input(Z, t, meta);
end
function testIncrementalResumeCorruptionAndBatchIdentity(t)
    in = fixture(); path = tempname; cleanup = onCleanup(@()clean(path));  %#ok<NASGU>
    p = struct('TargetTrialCounts', 4, 'TargetUnitCounts', 4, 'NResamples', 5, 'Dimension', 2);
    reference = metrics.matchedSampling({in}, 'effectiveDimensionality', p);
    p.CheckpointMode = 'incremental';
    p.CheckpointDirectory = path;
    p.BatchSize = 2;
    candidate = metrics.matchedSampling({in}, 'effectiveDimensionality', p);
    t.verifyEqual(candidate.CacheKey, reference.CacheKey);
    t.verifyTrue(drawParity(candidate.draws, reference.draws));
    before = dir(fullfile(path, 'draws', 'draw_000001.mat'));
    p.BatchSize = 3;
    resumed = metrics.matchedSampling({in}, 'effectiveDimensionality', p);
    after = dir(fullfile(path, 'draws', 'draw_000001.mat'));
    t.verifyEqual(before.datenum, after.datenum);
    t.verifyTrue(drawParity(resumed.draws, reference.draws));
    f = fopen(fullfile(path, 'draws', 'draw_000002.mat'), 'a');
    fprintf(f, 'corrupt');
    fclose(f);
    repaired = metrics.matchedSampling({in}, 'effectiveDimensionality', p);
    t.verifyTrue(drawParity(repaired.draws, reference.draws));
    t.verifyFalse(repaired.checkpointAudit.Verified(2));
    p.Seed = 99;
    t.verifyError(@()metrics.matchedSampling({in}, 'effectiveDimensionality', p), 'metrics:Checkpoint');
end
function passed = drawParity(a, b)
    policy = struct('IgnoreFields', {{'fitTimeUTC', 'iterationSeconds', 'runtimeSeconds', 'matlabVersion'}});
    comparison = performance.compareResults(a, b, policy);
    passed = comparison.passed;
end
function clean(path)
    assert(strcmpi(fileparts(path), strip(tempdir, 'right', filesep)));
    if isfolder(path)
        rmdir(path, 's');
    end
end

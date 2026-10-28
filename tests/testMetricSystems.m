function tests = testMetricSystems
    tests = functiontests(localfunctions);
end
function in = fixture()
    t = (0:29)'*.02;
    Z = cell(8, 1);
    s = RandStream('Threefry', 'Seed', 12);
    D = cell(8, 1);
    for j = 1:8
        Z{j} = [cos(t+j*.07), sin(t+j*.07)];
        D{j} = randi(s, 5, 5, 30);
    end
    meta = struct('AnimalID', "A", 'SessionID', "S", 'Phase', "Pre", 'Area', "RFA", 'ConditionID', "reach", ...
        'TrialID', "t"+string((1:8)'), 'unitIDs', "u"+string((1:5)'), ...
        'coordinates', struct('name', 'explicitGeometry', 'units', 'a.u.', 'causal', false, 'supervision', 'unsupervised'), ...
        'preprocessing', struct(), 'rawCounts', {D}, 'unitMatchingValidated', true);
    in = metrics.input(Z, t, meta);
end
function testLocalExactReference(t)
    in = fixture();
    p = metrics.registry('localFlowConsistency').defaultOptions;
    p.K = 3;
    a = metrics.internal.points(in, p, true);
    expected = nan(size(a.time));
    good = find(a.valid);
    for i = good'
        candidates = good(a.original(good) ~= a.original(i));
        distance = zeros(size(candidates));
        for j = 1:numel(candidates)
            distance(j) = norm(a.Z(i, :)-a.Z(candidates(j), :));
        end
        [~, order] = sort(distance);
        candidates = candidates(order);
        [~, keep] = unique(a.original(candidates), 'stable');
        candidates = candidates(sort(keep));
        candidates = candidates(1:3);
        cosines = zeros(3, 1);
        for j = 1:3
            cosines(j) = dot(a.V(i, :), a.V(candidates(j), :))/(norm(a.V(i, :))*norm(a.V(candidates(j), :)));
        end
        expected(i) = median(cosines);
    end
    b = metrics.evaluate(in, 'localFlowConsistency', 'K', 3, 'ChunkSize', 7);
    c = metrics.evaluate(in, 'localFlowConsistency', 'K', 3, 'ChunkSize', 71);
    t.verifyTrue(b.valid);
    t.verifyEqual(b.byTime.FlowConsistency, expected, 'AbsTol', 1e-10);
    t.verifyEqual(b.byTime.FlowConsistency, c.byTime.FlowConsistency, 'AbsTol', 1e-12);
    t.verifyEqual(b.byTime.NeighborIDs, c.byTime.NeighborIDs);
end
function testExportAndNonfinite(t)
    in = fixture();
    q = metrics.evaluate(in, 'trajectoryDispersion');
    failed = metrics.evaluate(in, 'sharedVariance');
    path = tempname; cleanup = onCleanup(@()clean(path));  %#ok<NASGU>
    metrics.export({q, failed}, path);
    raw = load(fullfile(path, 'results.mat'));
    t.verifyEqual(raw.results{1}.value, q.value);
    summary = readtable(fullfile(path, 'summary.csv'), 'TextType', 'string');
    t.verifyEqual(summary.Status, ["ok";"unsupported"]);
    t.verifyTrue(isnan(summary.Value(2)));
    config = fileread(fullfile(path, '02_sharedVariance_configuration.json'));
    t.verifyFalse(contains(config, ': NaN'));
    t.verifyFalse(contains(config, ': Infinity'));
    jsondecode(config);
    tab = readtable(fullfile(path, '01_trajectoryDispersion_byTime.csv'));
    t.verifyTrue(all(ismember({'AnimalID', 'SessionID', 'Phase', 'Area', 'ConditionID', 'RawDispersion', ...
        'NormalizedDispersion'}, tab.Properties.VariableNames)));
    t.verifyError(@()metrics.export(q, path), 'metrics:LockedOutput');
end
function testParallelSampling(t)
    t.assumeTrue(logical(license('test', 'Distrib_Computing_Toolbox')));
    pool = gcp('nocreate');
    if isempty(pool), pool = parpool('Processes', 2); cleanup = onCleanup(@()delete(pool)); end  %#ok<NASGU>
    in = fixture();
    p = struct('TargetTrialCounts', 4, 'TargetUnitCounts', 4, 'NResamples', 3, 'Dimension', 2);
    a = metrics.matchedSampling({in}, 'effectiveDimensionality', p);
    p.UseParallel = true;
    b = metrics.matchedSampling({in}, 'effectiveDimensionality', p);
    t.verifyEqual(a.summary, b.summary, 'AbsTol', 1e-10);
    for j = 1:3
        t.verifyEqual(a.draws{j}.unitIDs, b.draws{j}.unitIDs);
        t.verifyEqual(a.draws{j}.trialManifests, b.draws{j}.trialManifests);
    end
end
function testOrderFoldsAndMasks(t)
    in = fixture();
    a = metrics.evaluate(in, 'tangling');
    reordered = metrics.internal.subset(in, [8 6 3 7 2 5 1 4]);
    b = metrics.evaluate(reordered, 'tangling');
    t.verifyTrue(a.valid);
    t.verifyEqual(a.value, b.value, 'AbsTol', 1e-10);
    [~, m] = metrics.internal.foldPlan(in, 2, 2, 'random', []);
    [id, n] = metrics.internal.foldPlan(reordered, 2, 2, 'random', m);
    [~, ix] = ismember(n.TrialID, m.TrialID);
    t.verifyEqual(id, m.Fold(ix));
    in.trials(1).valid(5) = false;
    c = metrics.evaluate(in, 'tangling');
    t.verifyNotEqual(a.CacheKey, c.CacheKey);
    t.verifyEqual(c.status, "partial");
    t.verifyTrue(isnan(c.value));
    in.trials(1).timeSeconds(5) = in.trials(1).timeSeconds(5)+.001;
    t.verifyEqual(metrics.evaluate(in, 'tangling').status, "unsupported");
end
function testVacuousNullAndPreservation(t)
    in = fixture();
    labels = repelem(["early";"late"], 15);
    for j = 1:8
        in.trials(j).TaskEpoch = labels;
    end
    rng(27);
    before = rng;
    [out, manifest] = metrics.shiftTaskEpochs(in, 1);
    t.verifyEqual(rng, before);
    t.verifyEqual(out.rawCounts, in.rawCounts);
    t.verifyTrue(all(manifest.ShiftBins > 0));
    for j = 1:8
        t.verifyEqual(sort(out.trials(j).TaskEpoch), sort(labels));
    end
    in.trials(1).TaskEpoch(:) = "early";
    t.verifyError(@()metrics.shiftTaskEpochs(in, 1), 'metrics:VacuousNull');
end
function testQuotasAndBootstrapIdentity(t)
    in = fixture();
    for j = 1:8
        in.trials(j).Outcome = "success";
        if j > 4
            in.trials(j).Outcome = "failure";
        end
    end
    p = struct('TargetTrialCounts', 8, 'TargetUnitCounts', 5, 'NResamples', 2, 'Scope', 'conditionalOnSuppliedEmbedding', ...
        'WithReplacement', true, 'OutcomeQuotas', table(["success";"failure"], [4;4], 'VariableNames', ...
            {'Outcome', 'NTrials'}));
    q = metrics.matchedSampling({in}, 'tangling', p);
    t.verifyEqual(q.counts.successfulDraws, 2);
    for j = 1:2
        ids = q.draws{j}.trialManifests{1}.OriginalTrialID;
        t.verifyEqual(numel(ids), 8);
        t.verifyEqual(sum(ismember(ids, "t"+string(1:4))), 4);
    end
end
function testMigrationAndNumericalFailure(t)
    in = fixture();
    in.model = struct('C', eye(2), 'R', diag([-1 1]), 'K0', eye(2), ...
        'unitIDs', ["u1";"u2"], 'parameterCoordinates', 'native', 'covarianceCoordinates', 'native', 'observationTransform', 'none');
    q = metrics.evaluate(in, 'sharedVariance');
    t.verifyEqual(q.status, "numericalFailure");
    t.verifyTrue(isnan(q.value));
    t.verifyError(@()metrics.fromEmbedding(struct('schemaVersion', 1), struct(), {}, [], struct()), ...
        'metrics:Migration');
end
function clean(path)
    assert(strcmpi(fileparts(path), strip(tempdir, 'right', filesep)), 'tests:Cleanup', ...
        'Cleanup target must be an immediate child of the system temporary directory.');
    if isfolder(path)
        rmdir(path, 's');
    end
end

function tests = testNeuralDynamics
% TESTNEURALDYNAMICS Provenance, grouped CV and observation-space validation.
    tests = functiontests(localfunctions);
end
function [T, R, S] = fixture(n, nr, ns)
    if nargin < 1
        n = 24;
    end
    if nargin < 2
        nr = 4;
        ns = 3;
    end
    ids = "trial"+compose('%03d', (1:n)');
    outcome = repmat("Success", n, 1);
    outcome(1:max(1, floor(n/10))) = "Failure";
    T = table(repmat("rat", n, 1), repmat("session", n, 1), repmat("Pre", n, 1), ids, ids, outcome, true(n, 1), (1:n)', ...
        'VariableNames', {'animal_id', 'session_id', 'phase', 'original_trial_id', 'trial_group_id', ...
            'trial_outcome', 'selected_for_neural', 'source_index'});
    T.rfa_source_trial_key = "R"+ids;
    T.s1_source_trial_key = "S"+ids;
    for f = ["identity", "overlap", "sync", "chronology"]
        T.(f+"_verified") = repmat("true", n, 1);
        T.(f+"_evidence") = repmat("synthetic known source", n, 1);
    end
    T.acquisition_index = (1:n)';
    T.grasp_time = (1:n)'*10;
    edges = -.2:.02:.2;
    time = (edges(1:end-1)+edges(2:end))/2;
    T.bin_edges = repmat({edges}, n, 1);
    T.alignment_event = repmat("GraspStarted", n, 1);
    T = datareader.trialManifest(T);
    rng = RandStream('mt19937ar', 'Seed', 1001);
    areas = {"RFA", "S1"};
    counts = [nr ns];
    payload = cell(2, 1);
    for a = 1:2
        nu = counts(a);
        U = table(repmat("rat", nu, 1), repmat("session", nu, 1), "unit"+string((1:nu)'), ...
            repmat(areas{a}, nu, 1), (1:nu)', ...
            'VariableNames', {'animal_id', 'session_id', 'unit_id', 'area', 'source_row'});
        D = arrayfun(@(~)randi(rng, 5, nu, numel(time))-1, (1:n)', 'UniformOutput', false);
        key = T.rfa_source_trial_key;
        if a == 2
            key = T.s1_source_trial_key;
        end
        payload{a} = struct('counts', {D}, 'trialKeys', key, 'time', time, 'binEdges', edges, ...
            'alignmentEvent', "GraspStarted", 'graspTimes', T.grasp_time, 'unitManifest', datareader.unitManifest(U));
    end
    R = payload{1};
    S = payload{2};
end
function testUnknownAndFalseProvenance(t)
    [T, ~, ~] = fixture();
    T.overlap_verified(:) = "unknown";
    g = datareader.auditProvenance(T);
    t.verifyEqual(g.provenance_status(g.analysis == "neural_cv"), "provisional");
    r = embedding.splitRegistry(T);
    t.verifyEqual(r.status, "blocked");
    r = embedding.splitRegistry(T, struct('AllowProvisional', true));
    t.verifyEqual(r.status, "provisional");
    T.overlap_verified(:) = "false";
    r = embedding.splitRegistry(T, struct('AllowProvisional', true));
    t.verifyEqual(r.status, "blocked");
end
function testEvidenceAndNoAttempt(t)
    [T, ~, ~] = fixture();
    T.sync_evidence(:) = "";
    t.verifyError(@()datareader.trialManifest(T), 'datareader:Evidence');
    [T, ~, ~] = fixture();
    T.trial_outcome(1) = "NoAttempt";
    t.verifyError(@()datareader.trialManifest(T), 'datareader:NoAttempt');
end
function testOutcomeOrderInvariant(t)
    [T, ~, ~] = fixture(60);
    before = rng;
    a = embedding.splitRegistry(T, struct('Seed', 4));
    p = [60:-2:2, 59:-2:1];
    b = embedding.splitRegistry(T(p, :), struct('Seed', 4));
    t.verifyEqual(a.registryHash, b.registryHash);
    t.verifyEqual(rng, before);
    t.verifyEqual(height(a.manifest), 60);
    t.verifyEqual(sum(a.manifest.trial_outcome == "Failure"), 6);
    for f = 1:3
        t.verifyEqual(sum(T.trial_outcome(a.outerFoldId == f) == "Failure"), 2);
    end
end
function testSingleConditionAndRareClass(t)
    [T, ~, ~] = fixture(20);
    T.trial_outcome(:) = "Success";
    a = embedding.splitRegistry(T);
    t.verifyFalse(a.conditionDiversity);
    t.verifyEqual(a.outerFolds, 3);
    T.trial_outcome(1) = "Failure";
    a = embedding.splitRegistry(T);
    t.verifyEqual(height(a.manifest), 20);
    t.verifyEqual(sum(a.manifest.trial_outcome == "Failure"), 1);
end
function testDependentWindowsAndInnerContainment(t)
    [T, ~, ~] = fixture(24);
    T.original_trial_id(2) = T.original_trial_id(1);
    T.trial_group_id(3) = T.trial_group_id(2);
    r = embedding.splitRegistry(T);
    t.verifyEqual(numel(unique(r.outerFoldId(1:3))), 1);
    for f = 1:r.outerFolds
        inner = r.innerFoldId{f};
        t.verifyEqual(inner(r.outerFoldId == f), zeros(sum(r.outerFoldId == f), 1));
        ids = r.manifest.sample_id(r.outerFoldId ~= f);
        [fold, k] = embedding.internal.registryFolds(r, ids, f);
        t.verifyEqual(numel(unique(fold)), k);
        t.verifyError(@()embedding.internal.registryFolds(r, r.manifest.sample_id, f), 'embedding:RegistryKeys');
    end
end
function testFoldReductionAndTampering(t)
    [T, ~, ~] = fixture(8);
    r = embedding.splitRegistry(T, struct('OuterFolds', 9, 'InnerFolds', 9));
    t.verifyEqual(r.outerFolds, 8);
    t.verifyNotEmpty(r.foldReductionReason);
    r.outerFoldId(1) = 99;
    t.verifyError(@()embedding.internal.registryFolds(r, T.sample_id), 'embedding:RegistryIntegrity');
end
function testChronologyRefusal(t)
    [T, ~, ~] = fixture();
    T.chronology_verified(:) = "unknown";
    T.acquisition_index(:) = NaN;
    a = embedding.splitRegistry(T, struct('Mode', 'chronological', 'AllowProvisional', true));
    t.verifyEqual(a.status, "blocked");
    a = embedding.splitRegistry(T);
    t.verifyEqual(a.status, "validated");
end
function testOverlappingWindowsContradiction(t)
    [T, ~, ~] = fixture();
    T.window_start_time(1:2) = [0;.5];
    T.window_end_time(1:2) = [1;1.5];
    a = embedding.splitRegistry(T);
    t.verifyEqual(a.status, "blocked");
    T.trial_group_id(2) = T.trial_group_id(1);
    a = embedding.splitRegistry(T);
    t.verifyEqual(a.status, "validated");
end
function testJointKeySynchronization(t)
    [T, R, S] = fixture();
    [v, a] = datareader.ensembleViews({R, S}, T);
    p = numel(S.counts):-1:1;
    S.counts = S.counts(p);
    S.trialKeys = S.trialKeys(p);
    S.graspTimes = S.graspTimes(p);
    [w, b] = datareader.ensembleViews({R, S}, T);
    t.verifyEqual(v{3}.counts, w{3}.counts);
    t.verifyEqual(a, b);
    t.verifyEqual(v{3}.trialKeys, v{1}.trialKeys);
    t.verifyEqual(v{3}.manifest, v{2}.manifest);
    t.verifyEqual(numel(unique(v{3}.unitManifest.compound_unit_id)), 7);
end
function testUnmatchedJointTrialsAndSyncGate(t)
    [T, R, S] = fixture();
    S.counts = S.counts(2:end);
    S.trialKeys = S.trialKeys(2:end);
    S.graspTimes = S.graspTimes(2:end);
    [v, a, maximal] = datareader.ensembleViews({R, S}, T);
    t.verifyEqual(numel(v{3}.counts), 23);
    t.verifyEqual(sum(~a.common), 1);
    t.verifyEqual(numel(maximal{1}.counts), 24);
    T.sync_verified(:) = "unknown";
    v = datareader.ensembleViews({R, S}, T);
    t.verifyEqual(numel(v), 2);
    v = datareader.ensembleViews({R, S}, T, struct('AllowProvisional', true));
    t.verifyEqual(v{3}.provenanceStatus, "provisional");
    T.sync_verified(:) = "false";
    t.verifyError(@()datareader.ensembleViews({R, S}, T, struct('AllowProvisional', true)), ...
        'datareader:Synchronization');
end
function testJointRejectsGridAndTimestampMismatch(t)
    [T, R, S] = fixture();
    S.graspTimes(1) = 999;
    t.verifyError(@()datareader.ensembleViews({R, S}, T), 'datareader:Synchronization');
    [T, R, S] = fixture();
    S.time = S.time+.01;
    S.binEdges = S.binEdges+.01;
    t.verifyError(@()datareader.ensembleViews({R, S}, T), 'datareader:Synchronization');
end
function testExistingNestedAPIUsesRegistry(t)
    [T, R, S] = fixture(16);
    v = datareader.ensembleViews({R, S}, T);
    r = embedding.splitRegistry(T);
    p = struct('splitRegistry', r, 'trialIds', v{1}.trialKeys, 'fitOptions', struct('smoothWidthMs', 0));
    a = embedding.crossValidate(v{1}.counts, 'PCA', 1, p);
    t.verifyEqual(a.provenanceStatus, "validated");
    [expected, ~] = embedding.internal.registryFolds(r, v{1}.trialKeys);
    t.verifyEqual(a.outerFoldId, expected);
    t.verifyEqual(a.summary.error, strings(height(a.summary), 1));
    for f = 1:r.outerFolds
        [inner, ~] = embedding.internal.registryFolds(r, v{1}.trialKeys(expected ~= f), f);
        train = find(expected ~= f);
        used = zeros(size(train));
        for k = find(a.summary.stage == "inner" & a.summary.outerFold == f)'
            [~, at] = ismember(a.folds{k}.testTrialIdx, train);
            used(at) = a.folds{k}.fold;
        end
        t.verifyEqual(used, inner);
    end
    p.design = "flat";
    q = embedding.crossValidate(v{1}.counts, 'PCA', 1, p);
    t.verifyEqual(q.outerFoldId, r.selectionFoldId);
    t.verifyEqual(q.selectedDimension, 1);
    t.verifyEqual(q.provenanceStatus, "validated");
end
function testTaskMetricPooledContributions(t)
    [T, R, S] = fixture(30);
    v = datareader.ensembleViews({R, S}, T);
    registry = embedding.splitRegistry(T);
    q = metrics.taskReliability(v{3}, registry);
    z = q.session(q.session.population_id == "NATURAL_ATTEMPTED" & q.session.metric_id == "event_template_gain", :);
    a = q.byTrial(q.byTrial.population_id == "NATURAL_ATTEMPTED", :);
    t.verifyEqual(z.score, 1-sum(a.task_sse)/sum(a.constant_sse), 'AbsTol', 1e-12);
    b = q.byTime(q.byTime.population_id == "NATURAL_ATTEMPTED", :);
    c = q.byUnit(q.byUnit.population_id == "NATURAL_ATTEMPTED", :);
    t.verifyEqual(sum(a.task_sse), sum(b.task_sse), 'AbsTol', 1e-10);
    t.verifyEqual(sum(a.task_sse), sum(c.task_sse), 'AbsTol', 1e-10);
    t.verifyEqual(height(a), height(T));
    t.verifyTrue(q.valid);
    in = metrics.fromEnsemble(v{3});
    x = metrics.evaluate(in, 'taskReliability', struct('SplitRegistry', registry));
    t.verifyEqual(x.value, z.score, 'AbsTol', 1e-12);
    t.verifyEqual(x.estimates.registryHash, registry.registryHash);
end
function testConditionalSupportNeverTrimsNaturalPopulation(t)
    [T, R, S] = fixture(20);
    T.trial_outcome(:) = "Success";
    v = datareader.ensembleViews({R, S}, T);
    registry = embedding.splitRegistry(T);
    q = metrics.taskReliability(v{1}, registry);
    failure = q.session(q.session.population_id == "WITHIN_FAILURE", :);
    t.verifyTrue(all(isnan(failure.score)));
    t.verifyTrue(all(contains(failure.reason, "UNSUPPORTED_CONDITION")));
    t.verifyEqual(sum(q.byTrial.population_id == "NATURAL_ATTEMPTED"), 20);
    t.verifyEqual(q.byOutcome.n_test(q.byOutcome.condition == "Success"), 20);
end
function testTrainingOnlyPreprocessingAndUnitFilter(t)
    [T, R, S] = fixture(30);
    v = datareader.ensembleViews({R, S}, T);
    V = v{3};
    r = embedding.splitRegistry(T);
    [fold, ~] = embedding.internal.registryFolds(r, V.trialKeys);
    test = find(fold == 1);
    train = find(fold ~= 1);
    for j = train'
        V.counts{j}(1, :) = 2;
    end
    a = metrics.taskReliability(V, r, struct('Normalization', 'trainingAreaRMS'));
    for j = test'
        V.counts{j} = V.counts{j}*1000;
        V.counts{j}(1, :) = 1000+(1:numel(V.time));
    end
    b = metrics.taskReliability(V, r, struct('Normalization', 'trainingAreaRMS'));
    ua = a.byUnit(a.byUnit.fold_id == 1 & a.byUnit.population_id == "NATURAL_ATTEMPTED", :);
    ub = b.byUnit(b.byUnit.fold_id == 1 & b.byUnit.population_id == "NATURAL_ATTEMPTED", :);
    t.verifyEqual(ua.training_weight, ub.training_weight);
    t.verifyEqual(ua.training_offset, ub.training_offset);
    t.verifyFalse(ua.retained(1));
    t.verifyEqual(ua.retained, ub.retained);
    % No held-out trial contributes to either signal-energy training half.
    t.verifyFalse(any(ismember(a.halves.sample_id(a.halves.fold_id == 1), V.trialKeys(test))));
end
function testRateShapeAndNoiseControls(t)
    [T, R, S] = fixture(120);
    V = datareader.ensembleViews({R, S}, T);
    V = V{3};
    wave = round(30+12*sin(linspace(0, 2*pi, numel(V.time))));
    for j = 1:numel(V.counts)
        V.counts{j} = repmat(wave, height(V.unitManifest), 1);
    end
    r = embedding.splitRegistry(T);
    o = struct('Transform', 'none');
    a = metrics.taskReliability(V, r, o);
    low = V;
    for j = 1:numel(low.counts)
        low.counts{j} = V.counts{j}*4;
    end
    b = metrics.taskReliability(low, r, o);
    ae = score(a, "crossfit_task_signal_energy");
    be = score(b, "crossfit_task_signal_energy");
    t.verifyEqual(be, 16*ae, 'RelTol', 1e-12);
    t.verifyEqual(score(a, "task_trajectory_repeatability"), score(b, "task_trajectory_repeatability"), ...
        'AbsTol', 1e-12);
    a = metrics.taskReliability(V, r, struct('Transform', 'none', 'Normalization', 'trainingUnitSD'));
    b = metrics.taskReliability(low, r, struct('Transform', 'none', 'Normalization', 'trainingUnitSD'));
    t.verifyEqual(score(a, "crossfit_task_signal_energy"), score(b, "crossfit_task_signal_energy"), ...
        'AbsTol', 1e-12);
    stream = RandStream('mt19937ar', 'Seed', 442);
    noisy = V;
    for j = 1:numel(noisy.counts)
        noisy.counts{j} = max(0, round(V.counts{j}+10*randn(stream, size(V.counts{j}))));
    end
    c = metrics.taskReliability(noisy, r, o);
    t.verifyLessThan(score(c, "event_template_gain"), score(a, "event_template_gain"));
    t.verifyLessThan(score(c, "task_trajectory_repeatability"), score(a, "task_trajectory_repeatability"));
end
function testLatencyJitterAndEventNull(t)
    [T, R, S] = fixture(90);
    V = datareader.ensembleViews({R, S}, T);
    V = V{3};
    wave = round(30+12*sin(linspace(0, 2*pi, numel(V.time))));
    for j = 1:numel(V.counts)
        V.counts{j} = repmat(wave, height(V.unitManifest), 1);
    end
    r = embedding.splitRegistry(T);
    a = metrics.taskReliability(V, r);
    shifted = metrics.eventShift(V, 91);
    b = metrics.taskReliability(shifted, r);
    t.verifyLessThan(score(b, "event_template_gain"), score(a, "event_template_gain")-.5);
    t.verifyLessThan(score(b, "crossfit_task_signal_energy"), score(a, "crossfit_task_signal_energy"));
    again = metrics.eventShift(V, 91);
    t.verifyEqual(again.counts, shifted.counts);
    for j = 1:numel(V.counts)
        t.verifyEqual(sort(V.counts{j}, 2), sort(shifted.counts{j}, 2));
        t.verifyEqual(shifted.counts{j}(1, :), shifted.counts{j}(end, :));
    end
end
function testNoiseEnergyAllowsNegativeAndZeroBaseline(t)
    [T, R, S] = fixture(40);
    V = datareader.ensembleViews({R, S}, T);
    V = V{1};
    for j = 1:numel(V.counts)
        V.counts{j}(:) = 3;
    end
    r = embedding.splitRegistry(T);
    a = metrics.taskReliability(V, r);
    t.verifyTrue(isnan(score(a, "event_template_gain")));
    t.verifyFalse(a.valid);
    t.verifyTrue(any(contains(a.session.reason, "NO_TRAINING_VARIABLE_UNITS")));
    % Direct independent halves with opposite centered waves give negative
    % products; no rectification appears in the exported definition.
    [T, R, S] = fixture(60);
    V = datareader.ensembleViews({R, S}, T);
    V = V{1};
    r = embedding.splitRegistry(T);
    [f, ~] = embedding.internal.registryFolds(r, V.trialKeys);
    train = find(f ~= 1);
    H = embedding.splitRegistry(T(train, :), struct('OuterFolds', 2, 'InnerFolds', 2, 'Seed', 2, ...
        'MinTrainGroups', 1));
    [h, ~] = embedding.internal.registryFolds(H, T.sample_id(train));
    wave = round(10*sin(linspace(0, 2*pi, numel(V.time))));
    for j = 1:numel(train)
        V.counts{train(j)} = repmat(20+(2*h(j)-3)*wave, height(V.unitManifest), 1);
    end
    q = metrics.taskReliability(V, r, struct('Transform', 'none'));
    z = q.byFold.fold_id == 1 & q.byFold.population_id == "NATURAL_ATTEMPTED";
    t.verifyLessThan(q.byFold.signal_energy(z), 0);
end
function testJointCountBalanceAndComparability(t)
    [T, R, S] = fixture(40, 15, 3);
    V = datareader.ensembleViews({R, S}, T);
    V = V{3};
    [equal, selection] = metrics.ensembleControl(V, 'equalCount', 20);
    t.verifyEqual(sum(equal.unitManifest.area == "RFA"), 3);
    t.verifyEqual(sum(equal.unitManifest.area == "S1"), 3);
    t.verifyEqual(sum(selection.selected), 6);
    same = metrics.ensembleControl(V, 'equalCount', 20);
    t.verifyEqual(equal.unitManifest, same.unitManifest);
    t.verifyEqual(equal.trialKeys, V.trialKeys);
    r = embedding.splitRegistry(T);
    q = metrics.taskReliability(V, r);
    a = q.byArea(q.byArea.fold_id == 1 & q.byArea.population_id == "NATURAL_ATTEMPTED", :);
    t.verifyGreaterThan(a.native_variance_fraction(a.area == "RFA"), .65);
    balanced = metrics.ensembleControl(V, 'trainingAreaBalance', 2);
    q = metrics.taskReliability(balanced, r);
    u = q.byUnit(q.byUnit.fold_id == 1 & q.byUnit.population_id == "NATURAL_ATTEMPTED", :);
    for area = ["RFA", "S1"]
        z = u.area == area & u.retained;
        t.verifyEqual(sum(u.training_variance(z).*u.training_weight(z).^2), 1, 'AbsTol', 1e-12);
    end
    for area = ["RFA", "S1"]
        sub = datareader.areaView(equal, area);
        t.verifyEqual(sub.trialKeys, V.trialKeys);
        t.verifyEqual(embedding.internal.registryFolds(r, sub.trialKeys), embedding.internal.registryFolds(r, V.trialKeys));
    end
end
function value = score(q, metric)
    z = q.session.population_id == "NATURAL_ATTEMPTED" & q.session.metric_id == metric;
    value = q.session.score(z);
end
function testTaskRunnerResumeAndInputLocks(t)
    [T, R, S] = fixture(20);
    U = [R.unitManifest;S.unitManifest];
    U.source_row = (1:height(U))';
    session = struct('animal', "rat", 'session', "session", 'phase', "Pre", ...
        'counts', {cellfun(@(x, y)[x;y], R.counts, S.counts, 'UniformOutput', false)}, ...
        'time', R.time, 'trialManifest', T, 'unitManifest', U, 'alignmentEvent', "GraspStarted");
    directory = tempname; cleaner = onCleanup(@()rmdir(directory, 's'));  %#ok<NASGU>
    o = struct('Profile', 'validation_smoke', 'CountRepeats', 2, 'EventShifts', 1);
    a = validateNE(session, taskConfig(o, false), directory);
    r = a.results{1}{1};
    t.verifyEqual(r.kind, "taskStructure");
    t.verifyEqual(r.payload.status, "complete", char(r.payload.error));
    t.verifyEqual(a.jobs.Status, "complete");
    t.verifyFalse(a.execution.manifest.reusedJobs);
    t.verifyEqual(numel(r.payload.metrics), 12);  % 3 natural + 2*3 count + 3 scale
    t.verifyTrue(isfile(fullfile(directory, 'source_provenance', 'trial_manifest.csv')));
    index = readtable(fullfile(directory, 'run_index.csv'), 'TextType', 'string');
    t.verifyEqual(index.task_status, "complete");
    b = validateNE(session, taskConfig(o, true), directory);
    t.verifyTrue(b.execution.manifest.reusedJobs);
    t.verifyEqual(b.results, a.results);
    bad = o;
    bad.CountRepeats = 3;
    t.verifyError(@()validateNE(session, taskConfig(bad, true), directory), 'execution:ResumeMismatch');
    job = dir(fullfile(directory, 'jobs', 'session001_*', 'record.mat'));
    f = fopen(fullfile(job.folder, job.name), 'a');
    fwrite(f, uint8(7));
    fclose(f);
    c = validateNE(session, taskConfig(o, true), directory);  % a damaged job is moved aside and recomputed
    t.verifyFalse(c.execution.manifest.reusedJobs);
    t.verifyNotEmpty(dir(fullfile(directory, 'jobs', 'session001_*_invalid_*')));
    t.verifyTrue(performance.compareResults(c.results, a.results).passed);
end
function testLegacyAdapterAndBlockedRunner(t)
    [T, R, S] = fixture(20);
    nu = height(R.unitManifest)+height(S.unitManifest);
    session = struct('animal', "rat", 'session', "session", 'phase', "Pre", ...
        'counts', {cellfun(@(x, y)[x;y], R.counts, S.counts, 'UniformOutput', false)}, ...
        'time', R.time, 'trialIds', (1:20)', 'unitIds', "row"+string((1:nu)'), ...
        'area', [R.unitManifest.area;S.unitManifest.area]);
    session = datareader.legacySession(session, struct('Outcomes', T.trial_outcome));
    t.verifyEqual(session.trialManifest.identity_verified, repmat("unknown", 20, 1));
    directory = tempname; cleaner = onCleanup(@()rmdir(directory, 's'));  %#ok<NASGU>
    a = validateNE(session, taskConfig(struct('Profile', 'validation_smoke'), false), directory);
    t.verifyEqual(a.results{1}{1}.payload.status, "blocked");
    t.verifyEmpty(a.results{1}{1}.payload.metrics);
    t.verifyEqual(a.jobs.Status, "failed");
end

function cfg = taskConfig(options, resume)
% The validateNE configuration of the "taskStructure" engine.
    cfg = execution.config(struct('engine', "taskStructure", 'engineOptions', options, ...
        'execution', struct('Resume', resume)));
end
function testNearlyZeroTrainingBaselineIsTyped(t)
    [T, R, S] = fixture(30);
    V = datareader.ensembleViews({R, S}, T);
    V = V{1};
    r = embedding.splitRegistry(T);
    [fold, ~] = embedding.internal.registryFolds(r, V.trialKeys);
    for j = 1:numel(V.counts)
        if fold(j) == 1
            V.counts{j}(:) = 4;
        else
            V.counts{j}(:, :) = repmat([3 5], height(V.unitManifest), numel(V.time)/2);
        end
    end
    q = metrics.taskReliability(V, r, struct('Transform', 'none'));
    z = q.byFold.fold_id == 1 & q.byFold.population_id == "NATURAL_ATTEMPTED";
    t.verifyEqual(q.byFold.reason(z), "ZERO_OR_NEAR_ZERO_BASELINE");
    t.verifyTrue(isnan(score(q, "event_template_gain")));
end
function testNoJointRelabellingAfterTrainingFilter(t)
    [T, R, S] = fixture(30);
    V = datareader.ensembleViews({R, S}, T);
    V = V{3};
    keep = V.unitManifest.area == "S1";
    for j = 1:numel(V.counts)
        V.counts{j}(keep, :) = 3;
    end
    r = embedding.splitRegistry(T);
    q = metrics.taskReliability(V, r);
    t.verifyTrue(isnan(score(q, "event_template_gain")));
    t.verifyTrue(any(contains(q.session.reason, "JOINT_AREA_WITHOUT_TRAINING_VARIABLE_UNITS")));
    V.manifest.trial_outcome(1) = "Success";
    t.verifyError(@()metrics.taskReliability(V, r), 'metrics:RegistryMetadata');
end
function testAreaSourceKeysCannotDuplicateData(t)
    [T, R, S] = fixture();
    T.s1_source_trial_key(2) = T.s1_source_trial_key(1);
    t.verifyError(@()datareader.ensembleViews({R, S}, T), 'datareader:DuplicateTrial');
end
function testTaskMetricRowPermutationAndNoGlobalSampling(t)
    [T, R, S] = fixture(40);
    V = datareader.ensembleViews({R, S}, T);
    V = V{3};
    r = embedding.splitRegistry(T);
    a = metrics.taskReliability(V, r);
    p = numel(V.counts):-1:1;
    W = V;
    W.counts = W.counts(p);
    W.trialKeys = W.trialKeys(p);
    W.manifest = W.manifest(p, :);
    b = metrics.taskReliability(W, r);
    t.verifyEqual(a.session.score, b.session.score, 'AbsTol', 1e-12);
    t.verifyEqual(a.session.n_trials, b.session.n_trials);
end
function testMissingAreaRowsAreArchivedAndExcluded(t)
    [T, R, S] = fixture(20);
    nu = height(R.unitManifest)+height(S.unitManifest);
    areas = [R.unitManifest.area;S.unitManifest.area];
    areas(1) = missing;
    session = struct('animal', "rat", 'session', "session", 'phase', "Pre", ...
        'counts', {cellfun(@(x, y)[x;y], R.counts, S.counts, 'UniformOutput', false)}, ...
        'time', R.time, 'trialIds', (1:20)', 'unitIds', "row"+string((1:nu)'), ...
        'area', areas);
    s = datareader.legacySession(session, struct('Outcomes', T.trial_outcome));
    t.verifyEqual(height(s.unitManifest), nu);
    t.verifyEqual(s.unitManifest.area(1), "UNKNOWN");
    t.verifyFalse(s.unitManifest.qc_valid(1));
    t.verifyEqual(s.unitManifest.excluded_reason(1), "SOURCE_AREA_UNASSIGNED");
    payloads = datareader.sessionAreas(s);
    t.verifyEqual(numel(payloads), 2);
    t.verifyEqual(height(payloads{1}.unitManifest), height(R.unitManifest)-1);
end
function testDispatcherNormalizationAndSeedExport(t)
    [T, R, S] = fixture(30);
    V = datareader.ensembleViews({R, S}, T);
    in = metrics.fromEnsemble(V{3});
    r = embedding.splitRegistry(T);
    o = struct('SplitRegistry', r, 'TaskOptions', struct('Normalization', 'trainingUnitSD'), 'Seed', 42);
    q = metrics.evaluate(in, 'taskReliability', o);
    t.verifyEqual(q.estimates.options.Seed, 42);
    t.verifyEqual(q.randomness.seed, 42);
    directory = tempname; cleaner = onCleanup(@()rmdir(directory, 's'));  %#ok<NASGU>
    metrics.export(q, directory);
    summary = readtable(fullfile(directory, 'summary.csv'), 'TextType', 'string');
    t.verifyEqual(summary.Normalization, "trainingUnitSD");
    o.Normalize = 'sessionRadius';
    t.verifyError(@()metrics.evaluate(in, 'taskReliability', o), 'metrics:TaskOptions');
end
function testThreeAreasAlignPoolAndCount(t)
    [T, R, S] = fixture();
    L = R;
    L.unitManifest = L.unitManifest(1:2, :);
    L.unitManifest.area(:) = "LIP";
    L.unitManifest = datareader.unitManifest(removevars(L.unitManifest, 'compound_unit_id'));
    L.counts = cellfun(@(x)x(1:2, :), L.counts, 'UniformOutput', false);
    L.trialKeys = "L"+T.original_trial_id;
    T.(datareader.areaKeyColumn("LIP")) = L.trialKeys;
    [v, a] = datareader.ensembleViews({S, L, R}, T);
    labels = string(cellfun(@(x)char(x.ensembleView), v, 'UniformOutput', false));
    t.verifyEqual(labels', ["LIP" "RFA" "S1" "JOINT"]);
    t.verifyEqual(height(v{end}.unitManifest), 9);
    t.verifyEqual(v{end}.counts{1}, [v{1}.counts{1};v{2}.counts{1};v{3}.counts{1}]);
    t.verifyEqual(a.matched_areas(1), "LIP;RFA;S1");
    t.verifyEqual(a.reason, strings(height(a), 1));
    [equal, selection] = metrics.ensembleControl(v{end}, 'equalCount', 5);
    t.verifyEqual(countcats(categorical(equal.unitManifest.area)), [2;2;2]);
    t.verifyEqual(sum(selection.selected), 6);
    t.verifyEqual(datareader.areaView(v{end}, 'lip').unitManifest.area, ["LIP";"LIP"]);
    t.verifyError(@()datareader.areaView(v{end}, 'V4'), 'datareader:Area');
    q = metrics.taskReliability(v{end}, embedding.splitRegistry(T));
    t.verifyEqual(q.unitCounts, table(["LIP";"RFA";"S1"], [2;4;3], 'VariableNames', {'area', 'n'}));
    t.verifyFalse(any(startsWith(string(q.byFold.Properties.VariableNames), "n_native")));
    t.verifyEqual(unique(q.byArea.area), ["LIP";"RFA";"S1"]);
    L.counts = L.counts(2:end);
    L.trialKeys = L.trialKeys(2:end);
    L.graspTimes = L.graspTimes(2:end);
    [v, a] = datareader.ensembleViews({R, S, L}, T);
    t.verifyEqual(numel(v{end}.counts), height(T)-1);
    t.verifyEqual(a.reason(~a.common), "UNMATCHED_LIP_TRIAL");
    t.verifyEqual(a.matched_areas(~a.common), "RFA;S1");
    one = datareader.ensembleViews({R}, T);
    t.verifyEqual(numel(one), 1);
    t.verifyError(@()datareader.ensembleViews({R, R}, T), 'datareader:AreaPayload');
end

function tests = testEpochPipeline
    tests = functiontests(localfunctions);
end
function s = fixture(n)
    stream = RandStream('mt19937ar', 'Seed', 42);
    ids = "trial"+compose('%03d', (1:n)');
    outcome = repmat("Success", n, 1);
    outcome(1:floor(n/2)) = "Failure";
    T = table(repmat("rat", n, 1), repmat("session", n, 1), repmat("Pre", n, 1), ...
        ids, ids, outcome, true(n, 1), (1:n)', 'VariableNames', ...
        {'animal_id','session_id','phase','original_trial_id','trial_group_id', ...
        'trial_outcome','selected_for_neural','source_index'});
    for f = ["identity", "overlap", "sync", "chronology"]
        T.(f+"_verified") = repmat("true", n, 1);
        T.(f+"_evidence") = repmat("synthetic construction", n, 1);
    end
    T.acquisition_index = (1:n)';
    T = datareader.trialManifest(T);
    U = table(repmat("rat", 7, 1), repmat("session", 7, 1), "u"+string((1:7)'), ...
        [repmat("A", 4, 1);repmat("B", 3, 1)], (1:7)', 'VariableNames', ...
        {'animal_id','session_id','unit_id','area','source_row'});
    time = (-.99:.02:.99)';
    D = arrayfun(@(~)randi(stream, 10, 7, numel(time)), (1:n)', 'UniformOutput', false);
    events = repmat({struct('grasp', 0, 'reachOnset', -.3, 'contact', .05, 'retraction', .3)}, n, 1);
    s = struct('animal', "rat", 'session', "session", 'counts', {D}, 'time', time, ...
        'trialManifest', T, 'unitManifest', U, 'events', {events});
end
function testOutcomeCoverageAndRareFallback(t)
    s = fixture(24);
    cfg = execution.options(struct(), "epoch");
    a = embedding.splitRegistry(s.trialManifest, cfg.cv);
    t.verifyTrue(all(a.outcomeAudit.hasBothOutcomes));
    for f = 1:a.outerFolds
        t.verifyEqual(a.innerFoldId{f}(a.outerFoldId == f), zeros(sum(a.outerFoldId == f), 1));
    end
    b = embedding.splitRegistry(s.trialManifest(end:-1:1, :), cfg.cv);
    t.verifyEqual(a.outerFoldId, b.outerFoldId);
    s.trialManifest.trial_outcome(:) = "Success";
    a = embedding.splitRegistry(s.trialManifest, cfg.cv);
    t.verifyEqual(a.validationMode, "singleCondition");
    s.trialManifest.trial_outcome(1) = "Failure";
    a = embedding.splitRegistry(s.trialManifest, cfg.cv);
    t.verifyEqual(a.outerFolds, 0);
    cfg.cv.OutcomeFallback = 'grouped';
    a = embedding.splitRegistry(s.trialManifest, cfg.cv);
    t.verifyEqual(a.validationMode, "groupedFallback");
end
function testPopulationsAndMasks(t)
    s = fixture(12);
    a = datareader.populationView(s, 'A');
    b = datareader.populationView(s, 'b');
    c = datareader.populationView(s, 'all');
    t.verifyEqual(c.counts{1}, [a.counts{1};b.counts{1}]);
    t.verifyEqual(c.unitCounts, table(["A";"B"], [4;3], 'VariableNames', {'area', 'n'}));
    t.verifyEqual([a.population b.population c.population], ["A" "B" "all"]);
    u = datareader.populationView(s, struct('name', "both", 'areas', ["A" "B"]));
    t.verifyEqual(u.counts, c.counts);
    t.verifyEqual(u.population, "both");
    t.verifyError(@()datareader.populationView(s, 'C'), 'datareader:Population');
    cfg = execution.options(struct(), "epoch");
    [mask, info] = datareader.epochMask(s.time, s.events{1}, cfg.fitEpochs(3));
    t.verifyEqual(sum(mask), 25);
    t.verifyTrue(all(s.time(mask) < -.3));
    t.verifyEqual(info.durationSec, .5, 'AbsTol', 1e-12);
    [mask, info] = datareader.epochMask(s.time, struct(), cfg.fitEpochs(3));
    t.verifyFalse(any(mask));
    t.verifyEqual(info.reason, "MISSING_EVENT");
    s.trialManifest.sync_verified(:) = "unknown";
    t.verifyError(@()datareader.populationView(s, 'all'), 'datareader:Pooling');
    t.verifyEqual(height(datareader.populationView(s, 'A').unitCounts), 1);
end
function testFrozenPCAAndFAPosterior(t)
    s = fixture(12);
    p = struct('dimension', 2, 'faMaxIterations', 1000, 'nStarts', 2);
    for method = ["PCA", "FA"]
        D = cellfun(@(x)x(:, 40:64), s.counts(1:8), 'UniformOutput', false);
        model = embedding.fit(D, method, p);
        before = model;
        q = embedding.infer(model, s.counts(9:12));
        Y = embedding.transform(s.counts(9:12), model);
        if method == "PCA"
            reference = model.loadings'*(Y{1}-model.observationMean);
        else
            C = model.params.C;
            R = model.params.R;
            reference = (eye(2)+C'*(R\C))\(C'*(R\(Y{1}-model.params.d)));
        end
        t.verifyEqual(q.nativeLatent{1}, reference, 'AbsTol', 1e-9);
        t.verifyEqual(model, before);
        t.verifyEqual(size(q.latent{1}, 2), numel(s.time));
    end
end
function testEndToEndAndHeldoutIdentity(t)
    s = fixture(24);
    cfg = execution.options(struct(), "epoch");
    cfg.dimensions = 1;
    directory = tempname;
    cleaner = onCleanup(@()rmdir(directory, 's')); %#ok<NASGU>
    run = validateNE(s, epochConfig(cfg), directory);
    records = payloads(run);
    t.verifyEqual(numel(records), 9);
    t.verifyEqual(run.jobs.Status, repmat("complete", 9, 1));
    for j = 1:numel(records)
        r = records{j};
        t.verifyEqual(r.error, "");
        t.verifyEqual(r.status, "computed");
        for f = 1:numel(r.heldout)
            h = r.heldout{f};
            t.verifyEqual(h.status, "computed", h.error);
            t.verifyEqual(numel(h.inference.latent), height(h.trialManifest));
            t.verifyEqual(size(h.inference.latent{1}, 2), numel(s.time));
            t.verifyEqual(numel(h.metrics), 3);
        end
    end
    t.verifyError(@()validateNE(s, epochConfig(cfg), directory), 'execution:Output');
    resume = epochConfig(cfg);
    resume.execution.Resume = true;
    again = validateNE(s, resume, directory);
    t.verifyTrue(all(again.execution.manifest.reusedJobs));
    t.verifyEqual(again.results, run.results);
end

function testLongDomainGPFA(t)
    s = fixture(8);
    D = cellfun(@(x)x(:, 40:64), s.counts(1:6), 'UniformOutput', false);
    p = struct('dimension', 1, 'maxIterations', 20, 'faMaxIterations', 100, ...
        'tolerance', 1e-3, 'nStarts', 2, 'startTauMs', 800);
    model = embedding.fit(D, 'GPFA', p);
    before = model;
    q = embedding.infer(model, s.counts(7));
    Y = embedding.transform(s.counts(7), model);
    pars = model.params;
    n = size(Y{1}, 2);
    delta = (1:n)'-(1:n);
    K = (1-pars.eps)*exp(-.5*pars.gamma*delta.^2)+pars.eps*eye(n);
    H = kron(eye(n), pars.C);
    noise = kron(eye(n), pars.R);
    dy = Y{1}-pars.d;
    covariance = H*K*H'+noise;
    reference = K*H'*(covariance\dy(:));
    posterior = K-K*H'*(covariance\(H*K));
    t.verifyEqual(q.nativeLatent{1}(:), reference, 'AbsTol', 1e-7);
    t.verifyEqual(squeeze(q.posteriorCovariance{1}), diag(posterior)*model.orthTransform^2, 'AbsTol', 1e-7);
    t.verifyEqual(model, before);
    diagnostic = embedding.internal.epochDiagnostics(model, .5);
    t.verifyEqual(numel(diagnostic.restartTimescalesSec), 2);
    % A deliberately long frozen timescale must remain visible as a concern.
    model.params.gamma = (model.options.binWidthMs/2000)^2;
    diagnostic = embedding.internal.epochDiagnostics(model, .5);
    t.verifyTrue(diagnostic.timescaleBeyondWindow);
end
function testScientificCaptureControls(t)
    s = fixture(8);
    model = embedding.fit(s.counts(1:6), 'PCA', struct('dimension', 1, 'transform', 'none'));
    model.loadings = [1;zeros(6, 1)];
    model.orthLoadings = model.loadings;
    n = numel(s.time);
    signal = round(3*sin((1:n)*2*pi/n));
    A = repmat(10, 7, n);
    A(1, :) = A(1, :)+signal;
    B = A([2 1 3:7], :);
    cfg = execution.options(struct(), "epoch");
    a = metrics.epochSummary(model, embedding.infer(model, {A}), {A}, {s.time}, s.events(1), cfg.inferenceEpoch);
    b = metrics.epochSummary(model, embedding.infer(model, {B}), {B}, {s.time}, s.events(1), cfg.inferenceEpoch);
    t.verifyEqual(a.varianceCapture, 1, 'AbsTol', 1e-12);
    t.verifyEqual(b.varianceCapture, 0, 'AbsTol', 1e-12);
    % Integer counts with the same shape but a doubled rate scale.
    c = metrics.epochSummary(model, embedding.infer(model, {2*A}), {2*A}, {s.time}, s.events(1), cfg.inferenceEpoch);
    t.verifyEqual(c.varianceCapture, a.varianceCapture, 'AbsTol', 1e-12);
    t.verifyEqual(c.extent, 2*a.extent, 'AbsTol', 1e-12);
    rotated = model;
    rotated.loadings = [0;1;zeros(5, 1)];
    d = metrics.epochSummary(rotated, embedding.infer(rotated, {B}), {B}, {s.time}, s.events(1), cfg.inferenceEpoch);
    t.verifyEqual(d.varianceCapture, a.varianceCapture, 'AbsTol', 1e-12);
    highLeverage = A;
    highLeverage(2, :) = 100+10*signal;
    e = metrics.epochSummary(model, embedding.infer(model, {highLeverage}), {highLeverage}, {s.time}, s.events(1), cfg.inferenceEpoch);
    t.verifyLessThan(e.varianceCapture, .02);
end
function testOverlapUnionAndTrainingIsolation(t)
    s = fixture(24);
    T = s.trialManifest;
    T.window_start_time = (1:24)'*10;
    T.window_end_time = T.window_start_time+2;
    T.window_start_time(2) = T.window_start_time(1)+1;
    T.window_end_time(2) = T.window_end_time(1)+1;
    cfg = execution.options(struct(), "epoch");
    r = embedding.splitRegistry(T, cfg.cv);
    t.verifyEqual(r.groups(1), r.groups(2));
    t.verifyEqual(r.outerFoldId(1), r.outerFoldId(2));
    opt = struct('splitRegistry', r, 'trialIds', T.sample_id, 'fitOptions', struct('dimension', 1));
    a = embedding.crossValidate(s.counts, 'PCA', 1, opt);
    changed = s.counts;
    ix = a.outerFoldId == 1;
    changed(ix) = cellfun(@(x)x+100, changed(ix), 'UniformOutput', false);
    b = embedding.crossValidate(changed, 'PCA', 1, opt);
    k = find(a.summary.stage == "outer" & a.summary.fold == 1);
    t.verifyNotEmpty(a.folds{k}.model);
    t.verifyEqual(a.folds{k}.model.mean, b.folds{k}.model.mean);
    t.verifyEqual(a.folds{k}.model.loadings, b.folds{k}.model.loadings);
end

function testTemporalControls(t)
    time = (0:.02:1.98)';
    base = [sin(2*pi*time), cos(2*pi*time)];
    Z = repmat({base}, 6, 1);
    meta = struct('AnimalID', "rat", 'SessionID', "session", 'Phase', "Pre", ...
        'Area', "PM", 'ConditionID', "Success", 'TrialID', "t"+string((1:6)'), ...
        'coordinates', struct('name', 'synthetic', 'units', 'arbitrary', ...
        'causal', false, 'supervision', 'none'), 'preprocessing', struct());
    baseline = metrics.evaluate(metrics.input(Z, time, meta), 'trajectoryDispersion');
    jittered = Z;
    unreliable = Z;
    for j = 1:6
        jittered{j} = circshift(base, 3*j, 1);
        unreliable{j} = base+[sin((j+2)*pi*time), cos((j+3)*pi*time)];
    end
    jitter = metrics.evaluate(metrics.input(jittered, time, meta), 'trajectoryDispersion');
    noise = metrics.evaluate(metrics.input(unreliable, time, meta), 'trajectoryDispersion');
    t.verifyEqual(baseline.value, 0, 'AbsTol', 1e-12);
    t.verifyGreaterThan(jitter.value, .1);
    t.verifyGreaterThan(noise.value, .1);
    scaled = cellfun(@(x).5*x, jittered, 'UniformOutput', false);
    rotated = cellfun(@(x)x*[0 -1;1 0], jittered, 'UniformOutput', false);
    a = metrics.evaluate(metrics.input(jittered, time, meta), 'trajectoryDispersion', 'Normalize', 'sessionRadius');
    b = metrics.evaluate(metrics.input(scaled, time, meta), 'trajectoryDispersion', 'Normalize', 'sessionRadius');
    c = metrics.evaluate(metrics.input(rotated, time, meta), 'trajectoryDispersion');
    t.verifyEqual(a.value, b.value, 'AbsTol', 1e-12);
    t.verifyEqual(jitter.value, c.value, 'AbsTol', 1e-12);
end

function testUnavailableWindowKeepsExclusions(t)
    s = fixture(8);
    for j = 1:numel(s.events)
        s.events{j}.reachOnset = NaN;
    end
    cfg = execution.options(struct(), "epoch");
    cfg.populations = "A";
    cfg.fitEpochs = cfg.fitEpochs(3);
    directory = tempname;
    cleanup = onCleanup(@()rmdir(directory, 's')); %#ok<NASGU>
    run = validateNE(s, epochConfig(cfg), directory);
    records = payloads(run);
    t.verifyEqual(height(records{1}.exclusions), 8);
    t.verifyEqual(records{1}.status, "unavailable");
    t.verifyEqual(run.jobs.Status, "failed");
    t.verifyEqual(run.execution.status, 'partial');
    plans = execution.epochSensitivityConfigs(struct(), 1:2);
    t.verifyEqual(numel(plans), 6);
    t.verifyEqual(plans(5).config.unitCountMode, 'equalCount');
end
function testAnyAreasAndAutoPopulations(t)
    s = fixture(12);
    s.unitManifest.area = ["V1";"V1";"V2";"V2";"LIP";"LIP";"LIP"];
    s.unitManifest.qc_valid = true(7, 1);
    s.unitManifest.qc_valid(3) = false;
    v = datareader.populationView(s, 'all');
    t.verifyEqual(v.unitCounts, table(["LIP";"V1";"V2"], [3;2;1], 'VariableNames', {'area', 'n'}));
    [w, selection] = metrics.ensembleControl(v, 'equalCount', 7);
    t.verifyEqual(countcats(categorical(w.unitManifest.area)), [1;1;1]);
    t.verifyEqual(sum(selection.selected), 3);
    [x, ~] = metrics.ensembleControl(v, 'equalCount', 7);
    t.verifyEqual(x.unitManifest.compound_unit_id, w.unitManifest.compound_unit_id);
    t.verifyError(@()metrics.ensembleControl(datareader.populationView(s, 'V1'), 'equalCount'), ...
        'metrics:JointControl');
    cfg = execution.options(struct(), "epoch");
    t.verifyEqual(cfg.populations, "auto");
    cfg.fitEpochs = cfg.fitEpochs(1);
    cfg.metricEpochs = cfg.metricEpochs(3);
    cfg.dimensions = 1;
    cfg.saveTrajectories = false;
    directory = tempname;
    cleanup = onCleanup(@()rmdir(directory, 's')); %#ok<NASGU>
    run = validateNE(s, epochConfig(cfg), directory);
    names = string(cellfun(@(r)char(r.population), payloads(run), 'UniformOutput', false));
    t.verifyEqual(names(:)', ["LIP" "V1" "V2" "all"]);
    t.verifyEqual(run.jobs.Area', names(:)');
    t.verifyError(@()execution.options(struct('populations', 3), "epoch"), 'execution:EpochOptions');
end

function cfg = epochConfig(options)
% The validateNE configuration of the "epochs" engine with these epoch options.
    cfg = execution.config(struct('engine', "epochs", 'engineOptions', options));
end

function list = payloads(run)
% The epoch payload of every job, in job order.
    list = cell(height(run.jobs), 1);
    for k = 1:height(run.jobs)
        records = run.results{run.jobs.SessionIndex(k), run.jobs.AreaIndex(k)};
        list{k} = records{1}.payload;
    end
end

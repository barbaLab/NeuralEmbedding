function tests = testMetricValidation
    tests = functiontests(localfunctions);
end
function [in, D] = fixture()
    s = RandStream('Threefry', 'Seed', 734);
    D = cell(12, 1);
    time = (0:23)'*.02;
    for j = 1:12
        drive = sin((0:23)*.25+j*.03);
        D{j} = zeros(6, 24);
        for k = 1:12
            D{j} = D{j}+(rand(s, 6, 24) < (.15+(1:6)'*.035.*(1+drive)));
        end
    end
    [m, z] = embedding.fit(D, 'PCA', struct('dimension', 2));
    meta = struct('AnimalID', "A", 'SessionID', "S", 'Phase', "Pre", 'Area', "RFA", 'ConditionID', "reach", ...
        'TrialID', "t"+string((1:12)'), 'unitMatchingValidated', true);
    in = metrics.fromEmbedding(m, z, D, time, meta);
end
function testNestedPrediction(t)
    in = fixture();
    q = metrics.evaluate(in, 'cvPrediction', 'DimensionGrid', [1 2], 'InnerFolds', 2);
    t.verifyTrue(q.valid, evalc('disp(q)'));
    t.verifyEqual(q.value, 1-sum(q.byFold.SSE)/sum(q.byFold.ConstantBaselineSSE), 'AbsTol', 1e-12);
    t.verifyEqual(q.estimates.NEvaluated, sum(q.byFold.NEvaluated));
    t.verifyEqual(height(q.diagnostics.splitManifest), 12);
    % Outer-fold test corruption must not change that fold's learned pipeline.
    changed = in;
    ids = q.diagnostics.splitManifest.Fold == 1;
    changed.rawCounts(ids) = cellfun(@(x)x+40, changed.rawCounts(ids), 'UniformOutput', false);
    b = metrics.evaluate(changed, 'cvPrediction', 'DimensionGrid', [1 2], 'InnerFolds', 2);
    k = find(q.estimates.cv.summary.stage == "outer" & q.estimates.cv.summary.fold == 1);
    t.verifyEqual(q.estimates.cv.folds{k}.model.mean, b.estimates.cv.folds{k}.model.mean);
    t.verifyEqual(q.estimates.cv.folds{k}.dimension, b.estimates.cv.folds{k}.dimension);
end
function testFoldOriginalIdentity(t)
    in = fixture();
    in.trials(2).OriginalTrialID = in.trials(1).OriginalTrialID;
    [id, manifest] = metrics.internal.foldPlan(in, 3, 10, 'random', []);
    t.verifyEqual(id(1), id(2));
    t.verifyEqual(height(manifest), 12);
    explicit = repmat((1:3)', 4, 1);
    t.verifyError(@()metrics.internal.foldPlan(in, 3, 10, 'blocked', explicit), 'metrics:Folds');
end
function testPredictiveDensity(t)
    [~, D] = fixture();
    m = embedding.fit(D, 'FA', struct('dimension', 2, 'tolerance', 1e-3));
    mask = true(6, 1);
    mask(2) = false;
    score = embedding.predictiveLogDensity(m, D(1), mask);
    Y = embedding.transform(D(1), m);
    S = m.params.C*m.params.C'+m.params.R;
    obs = find(mask);
    hidden = 2;
    mu = m.params.d(hidden)+S(hidden, obs)*(S(obs, obs)\(Y{1}(obs, :)-m.params.d(obs)));
    v = S(hidden, hidden)-S(hidden, obs)*(S(obs, obs)\S(obs, hidden));
    expected = sum(-.5*(log(2*pi*v)+(Y{1}(hidden, :)-mu).^2/v))-24*log(m.scale(hidden));
    t.verifyEqual(score.sum, expected, 'AbsTol', 1e-8);
end
function testFutureCorruption(t)
    [~, D] = fixture();
    cut = 9;
    for method = ["PCA", "FA", "GPFA"]
        p = struct('dimension', 2, 'tolerance', 1e-3, 'maxIterations', 50);
        if method == "PCA"
            p.smoothWidthMs = 30;
        end
        m = embedding.fit(D(2:end), method, p);
        changed = D(1);
        changed{1}(:, cut+1:end) = 100;
        a = embedding.inferCausal(m, D(1));
        b = embedding.inferCausal(m, changed);
        t.verifyEqual(a.latent{1}(:, 2:cut), b.latent{1}(:, 2:cut), 'AbsTol', 1e-12);
        t.verifyTrue(all(a.valid{1}(2:end)));
        t.verifyFalse(a.valid{1}(1));
    end
end
function testGpfaDensityAndCV(t)
    [in, D] = fixture();
    fp = struct('dimension', 1, 'tolerance', 1e-3, 'maxIterations', 100);
    m = embedding.fit(D, 'GPFA', fp);
    test = {D{1}(:, 1:4)};
    Y = embedding.transform(test, m);
    mask = true(6, 1);
    mask(2) = false;
    score = embedding.predictiveLogDensity(m, test, mask);
    [K, ~, ~] = embedding.GPFA.core_gpfa.make_K_big(m.params, 4);
    C = kron(eye(4), m.params.C);
    S = C*K*C'+kron(eye(4), m.params.R);
    o = repmat(mask, 4, 1);
    y = Y{1}-m.params.d;
    y = y(:);
    mu = S(~o, o)*(S(o, o)\y(o));
    V = S(~o, ~o)-S(~o, o)*(S(o, o)\S(o, ~o));
    L = chol(V, 'lower');
    e = L\(y(~o)-mu);
    expected = -.5*(sum(~o)*log(2*pi)+2*sum(log(diag(L)))+sum(e.^2))-4*log(m.scale(2));
    t.verifyEqual(score.sum, expected, 'AbsTol', 1e-8);
    q = metrics.evaluate(in, 'cvPrediction', 'Method', 'GPFA', 'DimensionGrid', 1, 'InnerFolds', 2, ...
        'FitOptions', fp);
    t.verifyTrue(q.valid, strjoin(q.byFold.error, newline));
    t.verifyTrue(isfinite(q.estimates.conditionalCompositeLogDensity));
end
function testTransitionAndBoundary(t)
    in = fixture();
    tt = in.trials(1).timeSeconds;
    for j = 1:12
        in.trials(j).Z = [exp(-tt)*j exp(-2*tt)*(j+1)];
    end
    q = metrics.evaluate(in, 'flowPredictability', 'HorizonsSeconds', [.02 .06], 'RidgeGrid', 0, 'InnerFolds', 2);
    t.verifyTrue(q.valid, strjoin(string(cellfun(@(x)x.message, q.estimates.failures, 'UniformOutput', ...
        false)), newline));
    t.verifyGreaterThan(q.value, .9999);
    t.verifyEqual(height(q.estimates.horizonCurve), 2);
    t.verifyLessThanOrEqual(max(q.byTime.TargetSeconds), max(tt)+eps);
    b = metrics.evaluate(in, 'flowPredictability', 'Mode', 'causalForecast');
    t.verifyEqual(b.status, "unsupported");
end
function testCausalRefittedFlow(t)
    in = fixture();
    q = metrics.evaluate(in, 'flowPredictability', 'Mode', 'causalForecast', ...
        'EvaluationScope', 'fullyCrossValidated', 'Dimension', 2, 'HorizonsSeconds', .04, 'InnerFolds', 2);
    t.verifyTrue(q.valid, evalc('disp(q.estimates.failures)'));
    t.verifyEqual(q.estimates.mode, 'causalForecast');
    t.verifyGreaterThanOrEqual(min(q.byTime.OriginSeconds), .02);
    % Full metric path: corrupt only an outer test fold after a given origin.
    altered = in;
    fold = q.diagnostics.splitManifest.Fold;
    cut = .16;
    for j = find(fold == 1)'
        altered.rawCounts{j}(:, in.trials(j).timeSeconds > cut) = 100;
    end
    b = metrics.evaluate(altered, 'flowPredictability', 'Mode', 'causalForecast', ...
        'EvaluationScope', 'fullyCrossValidated', 'Dimension', 2, 'HorizonsSeconds', .04, 'InnerFolds', 2);
    t.verifyTrue(b.valid);
    ix = q.byTime.Fold == 1 & q.byTime.OriginSeconds <= cut;
    t.verifyEqual(q.byTime.Prediction(ix), b.byTime.Prediction(ix), 'AbsTol', 1e-12);
end
function testDecodingAndMissingClass(t)
    in = fixture();
    labels = repelem(["early";"late"], 12);
    opts = struct('ClassNames', ["early", "late"], 'InnerFolds', 2);
    for j = 1:12
        in.trials(j).TaskEpoch = labels;
        in.trials(j).Z = [double(labels == "late") zeros(24, 1)];
    end
    q = metrics.evaluate(in, 'taskPhaseDecoding', opts);
    t.verifyTrue(q.valid);
    t.verifyEqual(q.value, 1);
    for j = 1:12
        in.trials(j).TaskEpoch(:) = "early";
    end
    b = metrics.evaluate(in, 'taskPhaseDecoding', opts);
    t.verifyFalse(b.valid);
    t.verifyNotEmpty(b.estimates.failures);
end
function testDecoderChance(t)
    scores = zeros(6, 1);
    for seed = 1:6
        in = fixture();
        s = RandStream('Threefry', 'Seed', seed);
        for j = 1:12
            in.trials(j).Z = randn(s, 24, 2);
            in.trials(j).TaskEpoch = repelem(["early";"late"], 12);
        end
        q = metrics.evaluate(in, 'taskPhaseDecoding', 'ClassNames', ["early", "late"], 'InnerFolds', 2);
        t.verifyTrue(q.valid);
        scores(seed) = q.value;
    end
    t.verifyLessThan(abs(mean(scores)-.5), .1);
end
function testMatchedSamplingAndResume(t)
    in = fixture();
    p = struct('TargetTrialCounts', 4, 'TargetUnitCounts', 4, 'NResamples', 2, 'Dimension', 2, ...
        'CheckpointFile', string([tempname '.mat'])); c = onCleanup(@()delete(p.CheckpointFile));  %#ok<NASGU>
    rng(144);
    state = rng;
    a = metrics.matchedSampling({in}, 'effectiveDimensionality', p);
    t.verifyEqual(rng, state);
    t.verifyEqual(a.counts.successfulDraws, 2);
    b = metrics.matchedSampling({in}, 'effectiveDimensionality', p);
    t.verifyEqual(a.summary, b.summary);
    t.verifyEqual(numel(b.draws), 2);
    p.Scope = 'conditionalOnSuppliedEmbedding';
    p.CheckpointFile = "";
    t.verifyError(@()metrics.matchedSampling({in}, 'tangling', p), 'metrics:Unsupported');
end
function testSubspaceReliability(t)
    in = fixture();
    other = in;
    for j = 1:12
        other.trials(j).SessionID = "Post";
        other.trials(j).Phase = "Post";
    end
    p = struct('TargetTrialCounts', 4, 'TargetUnitCounts', 5, 'Dimension', 2, 'NResamples', 2);
    q = metrics.subspaceStability(in, other, p);
    t.verifyEqual(q.counts.successfulDraws, 2);
    for d = 1:2
        m = q.draws{d}.trialManifests;
        t.verifyEqual(cellfun(@height, m), 4*ones(2));
        t.verifyEmpty(intersect(m{1, 1}.OriginalTrialID, m{1, 2}.OriginalTrialID));
        t.verifyEqual(q.draws{d}.results{3}.estimates.rank1, 2);
    end
end
function testObjectIntegration(t)
    [~, D] = fixture();
    N = NeuralEmbedding(D, 'animal', "A", 'session', "S", 'time', (0:23)*.02, ...
        'fs', 50, 'area', repmat("RFA", 1, 6), 'condition', repmat("reach", 1, ...
            12), 'fitOptions', struct('dimension', 2));
    N.findEmbedding('PCA');
    q = N.computeMetrics('effectiveDimensionality');
    t.verifyTrue(q.valid);
    t.verifyEqual(numel(N.MetricResults), 1);
    q2 = N.computeMetrics('effectiveDimensionality');
    t.verifyEqual(q.value, q2.value);
    t.verifyEqual(numel(N.MetricResults), 1);
end

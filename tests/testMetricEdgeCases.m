function tests = testMetricEdgeCases
    tests = functiontests(localfunctions);
end
function in = fixture(n)
    if nargin < 1
        n = 8;
    end
    time = (-10:10)'*.05;
    Z = cell(n, 1);
    for j = 1:n
        Z{j} = [time, time.^2]+[j*.03 j*.02];
    end
    meta = struct('AnimalID', "A", 'SessionID', "S", 'Phase', "Pre", 'Area', "RFA", 'ConditionID', "reach", ...
        'TrialID', "t"+string((1:n)'), 'coordinates', struct('name', 'explicitGeometry', 'units', 'a.u.', 'causal', false, 'supervision', 'unsupervised'), ...
        'preprocessing', struct(), 'unitMatchingValidated', true);
    in = metrics.input(Z, time, meta);
end
function in = linear(C, R)
    in = fixture();
    in.unitIDs = "u"+string((1:size(C, 1))');
    in.model = struct('C', C, 'R', R, 'K0', eye(size(C, 2)), 'unitIDs', in.unitIDs, ...
        'parameterCoordinates', 'native', 'covarianceCoordinates', 'native', 'observationTransform', 'none');
end
function testSharedBoundariesAndWeights(t)
    a = metrics.evaluate(linear(zeros(2), eye(2)), 'sharedVariance');
    b = metrics.evaluate(linear(eye(2), zeros(2)), 'sharedVariance');
    t.verifyTrue(a.valid);
    t.verifyEqual(a.value, 0);
    t.verifyEqual(b.value, 1);
    in = linear(diag([1 3]), eye(2));
    q = metrics.evaluate(in, 'sharedVariance');
    t.verifyEqual(q.value, 10/12, 'AbsTol', 1e-12);
    t.verifyNotEqual(q.value, mean(q.byUnit.Fraction));
    in.model.covarianceCoordinates = 'orthogonal';
    t.verifyError(@()metrics.evaluate(in, 'sharedVariance'), 'metrics:Coordinates');
end
function testConstantVelocityAndOppositeFlow(t)
    in = fixture(2);
    time = in.trials(1).timeSeconds;
    for j = 1:2
        in.trials(j).Z = [time+j*.03 zeros(size(time))];
    end
    q = metrics.evaluate(in, 'tangling');
    t.verifyTrue(q.valid);
    t.verifyLessThan(q.value, 1e-20);
    in.trials(2).Z = [-time zeros(size(time))];
    q = metrics.evaluate(in, 'localFlowConsistency', 'K', 1);
    t.verifyTrue(q.valid);
    t.verifyEqual(q.value, -1, 'AbsTol', 1e-12);
    single = metrics.internal.subset(in, 1);
    q = metrics.evaluate(single, 'tangling');
    t.verifyFalse(q.valid);
    t.verifyTrue(all(isnan(q.byTime.Q)));
end
function testDimensionAndAnisotropy(t)
    in = fixture();
    q = metrics.evaluate(in, 'effectiveDimensionality');
    b = metrics.evaluate(in, 'effectiveDimensionality', 'Dimensions', 1);
    t.verifyEqual(b.value, 1, 'AbsTol', 1e-12);
    t.verifyEqual(b.counts.dimensions, 1);
    t.verifyNotEqual(q.CacheKey, b.CacheKey);
    for j = 1:8
        in.trials(j).Z(:, 1) = 10*in.trials(j).Z(:, 1);
    end
    c = metrics.evaluate(in, 'effectiveDimensionality');
    t.verifyGreaterThan(abs(q.value-c.value), .01);
end
function testAnglesMatchingAndConstraints(t)
    angle = .4;
    a = linear([1;0;0], eye(3));
    b = linear([cos(angle);sin(angle);0], eye(3));
    q = metrics.evaluate(a, 'subspaceAlignment', 'Comparison', b);
    t.verifyEqual(q.estimates.anglesRadians, angle, 'AbsTol', 1e-10);
    b.model.C = b.model.C([3 1 2], :);
    b.model.unitIDs = b.model.unitIDs([3 1 2]);
    r = metrics.evaluate(a, 'subspaceAlignment', 'Comparison', b);
    t.verifyEqual(q.value, r.value, 'AbsTol', 1e-10);
    a.model.sharedLoadingConstraintID = "pooledFit";
    b = a;
    q = metrics.evaluate(a, 'subspaceAlignment', 'Comparison', b);
    t.verifyTrue(q.estimates.structurallyConstrained);
    b.model.unitIDs(1) = "unmatched";
    t.verifyError(@()metrics.evaluate(a, 'subspaceAlignment', 'Comparison', b), 'metrics:UnitMapping');
end
function testConvergenceInvarianceAndZero(t)
    in = fixture();
    o = struct('PreWindow', [-.4 -.2], 'EventWindow', [.1 .3]);
    for j = 1:8
        time = in.trials(j).timeSeconds;
        in.trials(j).Z = [time zeros(size(time))]+exp(-time)*[j*.1 0];
    end
    q = metrics.evaluate(in, 'eventConvergence', o);
    changed = in;
    Q = [0 -1;1 0];
    for j = 1:8
        changed.trials(j).Z = 3*in.trials(j).Z*Q+[9 5];
    end
    b = metrics.evaluate(changed, 'eventConvergence', o);
    t.verifyTrue(q.valid);
    t.verifyEqual(q.value, b.value, 'AbsTol', 1e-10);
    for j = 2:8
        in.trials(j).Z = in.trials(1).Z;
    end
    q = metrics.evaluate(in, 'eventConvergence', o);
    t.verifyFalse(q.valid);
    t.verifyTrue(isnan(q.value));
end
function testNegativePrediction(t)
    D = repmat({[1:4;1:4]}, 4, 1);
    m = embedding.fit(D, 'PCA', struct('dimension', 1, 'transform', 'none'));
    s = embedding.predictUnits(m, {[1:4;4:-1:1]}, "each");
    % Each unit is predicted as r times the other (PPCA conditional), so the
    % held-out SSE is (1+r)^2 times the constant SSE: a negative R2 is kept.
    S = m.params.C*m.params.C'+m.params.R;
    r = S(1, 2)/S(1, 1);
    t.verifyEqual(s.score.r2Constant, 1-(1+r)^2, 'AbsTol', 1e-10);
    t.verifyLessThan(s.score.r2Constant, -2.9);
    t.verifyEqual(s.score.sse, sum(s.byTrial.SSE));
    in = fixture();
    in.rawCounts = repmat({ones(2, 21)}, 8, 1);
    in.unitIDs = ["u1";"u2"];
    t.verifyEqual(metrics.evaluate(in, 'cvPrediction', 'Method', 'CCA').status, "unsupported");
end
function testIndependentFlowNoise(t)
    skill = zeros(6, 1);
    for seed = 1:6
        in = fixture(12);
        stream = RandStream('Threefry', 'Seed', seed);
        for j = 1:12
            in.trials(j).Z = randn(stream, 21, 2);
        end
        q = metrics.evaluate(in, 'flowPredictability', 'HorizonsSeconds', .05, 'InnerFolds', 2);
        t.verifyTrue(q.valid);
        curve = q.estimates.horizonCurve;
        skill(seed) = 1-curve.SSE/curve.MeanSSE;
    end
    t.verifyLessThan(mean(skill), .05);  % broad regression against systematic noise predictability
end
function testDecoderOrderingAndTrainingBoundary(t)
    in = fixture(12);
    stream = RandStream('Threefry', 'Seed', 77);
    in.unitIDs = "u"+string((1:5)');
    in.rawCounts = cell(12, 1);
    for j = 1:12
        in.rawCounts{j} = randi(stream, 5, 5, 21);
        in.trials(j).TaskEpoch = [repmat("early", 10, 1);repmat("late", 11, 1)];
    end
    opts = struct('ClassNames', ["early", "late"], 'InnerFolds', 2, 'Dimension', 2, 'FoldMode', 'random', ...
        'EvaluationScope', 'fullyCrossValidated');
    q = metrics.evaluate(in, 'taskPhaseDecoding', opts);
    t.verifyTrue(q.valid);
    opts.FoldID = q.diagnostics.splitManifest;
    altered = in;
    for j = find(opts.FoldID.Fold == 1)'
        altered.rawCounts{j} = altered.rawCounts{j}+40;
    end
    b = metrics.evaluate(altered, 'taskPhaseDecoding', opts);
    t.verifyTrue(b.valid);
    t.verifyEqual(q.estimates.models{1}.classifier, b.estimates.models{1}.classifier);
    t.verifyEqual(q.estimates.models{1}.embedding.mean, b.estimates.models{1}.embedding.mean);
    changed = metrics.internal.subset(in, 12:-1:1);
    b = metrics.evaluate(changed, 'taskPhaseDecoding', opts);
    t.verifyTrue(b.valid);
    t.verifyEqual(q.value, b.value, 'AbsTol', 1e-10);
end
function testForecastGapBoundary(t)
    in = fixture();
    p = metrics.registry('flowPredictability').defaultOptions;
    in.trials(1).valid(10) = false;
    rows = metrics.internal.supervisedRows(in, p, 'flow', .1);
    ix = rows.trial == 1;
    origin = rows.time(ix);
    target = rows.targetTime(ix);
    gap = in.trials(1).timeSeconds(10);
    t.verifyFalse(any(origin <= gap & target >= gap));
    t.verifyLessThanOrEqual(max(rows.targetTime), in.trials(1).timeSeconds(end));
    t.verifyError(@()metrics.internal.supervisedRows(in, p, 'flow', .012), 'metrics:Options');
    q = metrics.evaluate(in, 'trajectoryDispersion', 'Window', [-1 1]);
    t.verifyFalse(q.valid);
    t.verifyFalse(all(q.diagnostics.support.CoversRequestedWindow));
end

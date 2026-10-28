function tests = testMetrics
    tests = functiontests(localfunctions);
end
function in = fixture(n)
    if nargin < 1
        n = 5;
    end
    t = (-1:.05:1)';
    Z = cell(n, 1);
    for j = 1:n
        Z{j} = [t, t.^2]+[.07*j .03*j];
    end
    meta = struct('AnimalID', "animal1", 'SessionID', "session1", 'Phase', "Pre", 'Area', "RFA", ...
        'ConditionID', "task", 'TrialID', "trial"+string((1:n)'), ...
        'coordinates', struct('name', 'explicitGeometry', 'units', 'a.u.', 'causal', false, 'supervision', 'unsupervised'), ...
        'preprocessing', struct('source', 'deterministicFixture'), 'unitMatchingValidated', true);
    in = metrics.input(Z, t, meta);
end
function in = linearInput(C, R, K)
    in = fixture();
    in.model = struct('C', C, 'R', R, 'K0', K, 'unitIDs', "u"+string((1:size(C, 1))'), ...
        'parameterCoordinates', 'native', 'covarianceCoordinates', 'native', 'observationTransform', 'none');
    in.unitIDs = in.model.unitIDs;
end
function testRegistryAndSchema(t)
    r = metrics.registry();
    t.verifyEqual(numel(r), 15);
    t.verifyEqual(numel(unique(string({r.name}))), 15);
    q = metrics.evaluate(fixture(), 'dynamicalSimilarity');
    t.verifyEqual(q.status, "notImplemented");
    t.verifyFalse(q.valid);
    in = fixture();
    in.trials(1).timeSeconds(3) = in.trials(1).timeSeconds(2);
    t.verifyError(@()metrics.evaluate(in, 'tangling'), 'metrics:Time');
end
function testDispersionAlgebra(t)
    in = fixture();
    q = metrics.evaluate(in, 'trajectoryDispersion');
    t.verifyTrue(q.valid);
    Z = cat(3, in.trials.Z);
    delta = zeros(size(Z, 1), size(Z, 3));
    for j = 1:size(Z, 3)
        delta(:, j) = vecnorm(Z(:, :, j)-mean(Z(:, :, setdiff(1:5, j)), 3), 2, 2);
    end
    t.verifyEqual(q.byTime.RawDispersion, median(delta, 2), 'AbsTol', 1e-12);
    for j = 1:5
        in.trials(j).Z = in.trials(1).Z;
    end
    q = metrics.evaluate(in, 'trajectoryDispersion');
    t.verifyEqual(q.value, 0, 'AbsTol', 1e-12);
    for j = 1:5
        in.trials(j).Z(:) = 4;
    end
    q = metrics.evaluate(in, 'trajectoryDispersion');
    t.verifyFalse(q.valid);
    t.verifyEqual(q.estimates.rawMean, 0);
end
function testGeometryInvariance(t)
    in = fixture();
    shifted = in;
    Q = [cos(.7), -sin(.7);sin(.7), cos(.7)];
    for j = 1:5
        shifted.trials(j).Z = 3*in.trials(j).Z*Q+[7 -3];
    end
    for name = ["trajectoryDispersion", "tangling"]
        a = metrics.evaluate(in, name);
        b = metrics.evaluate(shifted, name);
        t.verifyTrue(a.valid);
        t.verifyTrue(b.valid);
        t.verifyEqual(a.value, b.value, 'AbsTol', 1e-9);
    end
    for j = 1:5
        shifted.trials(j).timeSeconds = 2*in.trials(j).timeSeconds;
        shifted.trials(j).Z = in.trials(j).Z;
    end
    a = metrics.evaluate(in, 'tangling');
    b = metrics.evaluate(shifted, 'tangling');
    t.verifyEqual(b.value, a.value/4, 'AbsTol', 1e-10);
end
function testTanglingBruteForce(t)
    in = fixture();
    p = metrics.registry('tangling').defaultOptions;
    a = metrics.internal.points(in, p, true);
    n = metrics.internal.radius(in, p);
    expected = nan(size(a.time));
    for i = find(a.valid)'
        q = [];
        for j = find(a.valid)'
            if a.original(i) ~= a.original(j)
                q(end+1) = sum((a.V(i, :)-a.V(j, :)).^2)/(sum((a.Z(i, :)-a.Z(j, :)).^2)+.2*n.S2);  %#ok<AGROW>
            end
        end
        expected(i) = max(q);
    end
    r = metrics.evaluate(in, 'tangling', 'ChunkSize', 7);
    s = metrics.evaluate(in, 'tangling', 'ChunkSize', 41);
    t.verifyEqual(r.byTime.Q, expected, 'AbsTol', 1e-10);
    t.verifyEqual(r.byTime.Q, s.byTime.Q, 'AbsTol', 1e-12);
end
function testOriginalIdentity(t)
    in = fixture();
    duplicate = in.trials(1);
    duplicate.TrialID = "copy";
    in.trials(end+1) = duplicate;
    q = metrics.evaluate(in, 'trajectoryDispersion');
    t.verifyEqual(q.byTrial.RawCurve{1}, q.byTrial.RawCurve{6}, 'AbsTol', 1e-12);
    r = metrics.evaluate(in, 'tangling');
    ix = r.byTime.OriginalTrialID == "trial1" & r.byTime.Valid;
    t.verifyFalse(any(contains(r.byTime.MaximizerPointID(ix), "/trial1/")));
    t.verifyFalse(any(contains(r.byTime.MaximizerPointID(ix), "/copy/")));
end
function testFlowNeighbors(t)
    in = fixture(6);
    for j = 1:6
        x = in.trials(j).timeSeconds;
        in.trials(j).Z = [x, zeros(size(x))]+[0, j*.1];
    end
    r = metrics.evaluate(in, 'localFlowConsistency', 'K', 3);
    t.verifyEqual(r.value, 1, 'AbsTol', 1e-12);
    r2 = metrics.evaluate(in, 'localFlowConsistency', 'K', 8);
    t.verifyFalse(r2.valid);
    t.verifyNotEmpty(r2.byTime);
    for j = 1:6
        in.trials(j).Z(:) = 1;
    end
    r = metrics.evaluate(in, 'localFlowConsistency', 'K', 3);
    t.verifyFalse(r.valid);
    t.verifyGreaterThan(r.estimates.lowSpeedExcluded, 0);
end
function testSharedCovariance(t)
    in = linearInput(eye(2), 3*eye(2), eye(2));
    q = metrics.evaluate(in, 'sharedVariance');
    t.verifyEqual(q.value, .25, 'AbsTol', 1e-12);
    A = [2 .4;0 .5];
    in.model.C = in.model.C/A;
    in.model.K0 = A*A';
    r = metrics.evaluate(in, 'sharedVariance');
    t.verifyEqual(r.value, q.value, 'AbsTol', 1e-12);
    in.model.covarianceCoordinates = 'orthogonal';
    t.verifyError(@()metrics.evaluate(in, 'sharedVariance'), 'metrics:Coordinates');
end
function testPRTargets(t)
    in = linearInput(diag([2 1 1]), zeros(3), eye(3));
    q = metrics.evaluate(in, 'effectiveDimensionality', 'Target', 'sharedObservation');
    t.verifyEqual(q.value, 2, 'AbsTol', 1e-12);
    in.model.K0 = diag([1 -1 1]);
    q = metrics.evaluate(in, 'effectiveDimensionality', 'Target', 'sharedObservation');
    t.verifyEqual(q.status, "numericalFailure");
end
function testSubspaces(t)
    in = linearInput([eye(2);zeros(2)], eye(4), eye(2));
    other = in;
    other.model.C = other.model.C*[0 -1;1 0];
    q = metrics.evaluate(in, 'subspaceAlignment', 'Comparison', other);
    t.verifyEqual(q.value, 1, 'AbsTol', 1e-12);
    other.model.C = [zeros(2);eye(2)];
    q = metrics.evaluate(in, 'subspaceAlignment', 'Comparison', other);
    t.verifyEqual(q.value, 0, 'AbsTol', 1e-12);
    t.verifyEqual(q.estimates.chordalDistanceSquared, 2, 'AbsTol', 1e-12);
    other.model.C = in.model.C(:, 1);
    other.model.K0 = 1;
    q = metrics.evaluate(in, 'subspaceAlignment', 'Comparison', other, 'RankPolicy', 'unequalRank');
    t.verifyEqual(q.estimates.projectorDistanceSquared, .5, 'AbsTol', 1e-12);
end
function testConvergence(t)
    in = fixture();
    for j = 1:5
        x = in.trials(j).timeSeconds;
        in.trials(j).Z = j*exp(-2*x)*[1 0];
    end
    r = metrics.evaluate(in, 'eventConvergence', 'PreWindow', [-.8 -.4], 'EventWindow', [.2 .6]);
    x = in.trials(1).timeSeconds;
    pre = x >= -.8 & x <= -.4;
    post = x >= .2 & x <= .6;
    t.verifyEqual(r.value, 2*(mean(x(post))-mean(x(pre))), 'AbsTol', 1e-10);
end
function testGapsAndLength(t)
    in = fixture();
    tr = in.trials(1);
    p = metrics.registry('tangling').defaultOptions;
    tr.valid(10) = false;
    [~, valid] = metrics.internal.derivative(tr, p);
    t.verifyFalse(any(valid(9:11)));
    in.trials(1) = tr;
    r = metrics.evaluate(in, 'trajectoryLength');
    t.verifyEqual(r.status, "partial");
end
function testHashesAndOrdering(t)
    in = fixture();
    a = metrics.evaluate(in, 'tangling');
    in.trials = in.trials([5 3 1 4 2]);
    b = metrics.evaluate(in, 'tangling');
    t.verifyEqual(a.value, b.value, 'AbsTol', 1e-12);
    c = metrics.evaluate(in, 'tangling', 'Alpha', .2);
    t.verifyNotEqual(c.CacheKey, b.CacheKey);
    rng(901);
    before = rng;
    metrics.evaluate(in, 'trajectoryDispersion');
    t.verifyEqual(rng, before);
end

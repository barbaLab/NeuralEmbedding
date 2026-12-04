function tests = testFitAcceptance
% Authored for workstation execution; no optimizer required for these gates.
    tests = functiontests(localfunctions);
end

function model = fixture()
    model = struct('schemaVersion', 2, 'method', 'GPFA_FREQUENCY', ...
        'loadings', [1;2], 'params', struct('C', [1;2], 'R', eye(2)), ...
        'fitDiagnostics', struct('converged', true, 'convergence', ...
        struct('schemaVersion', 1, 'accepted', true, 'criterion', 'fixture', 'driver', 'NE-frequency-em-v1')));
end

function testLegacyAndRejectedModelsCannotBePromoted(t)
    m = fixture();
    t.verifyTrue(embedding.fitAcceptance(m).accepted);
    m.fitDiagnostics = rmfield(m.fitDiagnostics, 'convergence');
    t.verifyFalse(embedding.fitAcceptance(m).accepted);
    m = fixture(); m.fitDiagnostics.converged = false;
    t.verifyFalse(embedding.fitAcceptance(m).accepted);
    m = fixture(); m.fitDiagnostics.convergence.accepted = false;
    t.verifyFalse(embedding.fitAcceptance(m).accepted);
    m = fixture(); m.params.R(1,1) = -1;
    t.verifyFalse(embedding.fitAcceptance(m).accepted);
    m = fixture(); m.params = rmfield(m.params, 'R');
    t.verifyFalse(embedding.fitAcceptance(m).accepted);
    m = fixture(); m.method = lower(m.method);
    m.fitDiagnostics = rmfield(m.fitDiagnostics, 'convergence');
    t.verifyFalse(embedding.fitAcceptance(m).accepted);
end

function testNoRejectedFitCanProduceValidTrajectoryMetric(t)
    z = {[0;1;2]};
    meta = struct('AnimalID', "a", 'SessionID', "s", 'Phase', "Pre", 'Area', "A", ...
        'ConditionID', "task", 'TrialID', "t", 'coordinates', ...
        struct('name', 'explicit', 'units', 'a.u.', 'causal', false, 'supervision', 'none'), ...
        'preprocessing', struct(), 'model', fixture());
    in = metrics.input(z, [0;1;2], meta);
    good = metrics.evaluate(in, 'trajectoryLength');
    t.verifyTrue(good.valid);
    in.model.fitDiagnostics.converged = false;
    rejected = metrics.evaluate(in, 'trajectoryLength');
    t.verifyFalse(rejected.valid);
    t.verifyEqual(rejected.status, "fitRejected");
    t.verifyTrue(isnan(rejected.value));
end

function testCVRequiresEveryAcceptedAndScoredFold(t)
    T = table([1;2;3;4], [3;3;3;3], [0;0;0;0], [3;2;3;3], [2;3;3;3], [3;3;3;3], [10;20;5;5], ...
        'VariableNames', {'dimension','nFolds','nFailed','nFitAccepted','nScored','nQualityEligible','meanScore'});
    t.verifyEqual(embedding.internal.cvSelect(T, "max", false), 3);
    t.verifyEqual(embedding.internal.cvSelect(T, "min", false), 3);  % tie at 5: smaller dimension
    T.nFitAccepted(:) = 0;
    t.verifyEqual(embedding.internal.cvSelect(T, "max", false), 0);
end

function testVarianceFloorDoesNotReplaceExpectedResidual(t)
    priorRate = 1e-12;
    rawRate = [2;4]+priorRate; % E[SSE]/2 = [2;4].
    shape = 10;
    precision = [1;1];       % A variance floor clamps the unrestricted means [5;2.5].
    correct = embedding.internal.frequencyNoiseTerm(precision, rawRate, priorRate);
    t.verifyEqual(correct, 6, 'AbsTol', 1e-12);
    invalidShortcut = sum(precision.*(shape./precision-priorRate));
    t.verifyGreaterThan(abs(invalidShortcut-correct), 10);
    freePrecision = shape./rawRate;
    t.verifyEqual(embedding.internal.frequencyNoiseTerm(freePrecision,rawRate,priorRate), ...
        sum(freePrecision.*(shape./freePrecision-priorRate)), 'AbsTol', 1e-12);
end

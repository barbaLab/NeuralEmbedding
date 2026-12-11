function tests = testGPFAFactorization
    tests = functiontests(localfunctions);
end
function testQualifiedToeplitzAndFullFitParity(t)
    name = which('embedding.GPFA.util.invToeplitz.invToeplitzFastZohar');
    if isempty(name)
        [~, ~, probe] = embedding.GPFA.util.invToeplitz.invToeplitz(toeplitz([1 .7 .49]));
        t.verifyTrue(probe.fallback);
        return
    end
    % Compare the full fitting/inference contract, not only one inverse matrix.
    s = RandStream('Threefry', 'Seed', 519);
    D = cell(8, 1);
    for k = 1:8
        D{k} = randi(s, 6, 6, 24);
    end
    p = struct('dimension', 2, 'maxIterations', 40, 'faMaxIterations', 100, 'tolerance', 1e-3);
    a = embedding.fit(D, 'GPFA', p);
    b = embedding.fit(D, 'GPFA', p, struct('GPFASolver', 'cholesky', 'ToeplitzBackend', 'qualifiedMex'));
    policy = struct('AbsTol', 1e-7, 'RelTol', 1e-6, 'IgnoreFields', ...
        {{'fitTimeUTC', 'iterationSeconds', 'matlabVersion', 'posteriorSolver', 'toeplitzBackend'}});
    t.verifyTrue(performance.compareResults(b, a, policy).passed);
end
function testExactPosteriorLikelihoodAndParameterIsolation(t)
    s = RandStream('Threefry', 'Seed', 421);
    D = {randn(s, 5, 12), randn(s, 5, 17), randn(s, 5, 12)};
    p = struct('C', randn(s, 5, 2), 'd', randn(s, 5, 1), 'R', diag([.01 .1 .2 .7 1]), ...
        'covType', 'rbf', 'gamma', [.02 .3], 'eps', [.001 .005], ...
        'notes', struct('RforceDiagonal', true));
    seq = embedding.internal.sequence(D);
    [reference, oldLL] = embedding.GPFA.core_gpfa.exactInferenceWithLL(seq, p, 'getLL', true);
    p.notes.posteriorSolver = 'cholesky';
    [candidate, newLL] = embedding.GPFA.core_gpfa.exactInferenceWithLL(seq, p, 'getLL', true);
    t.verifyEqual(newLL, oldLL, 'AbsTol', 1e-7);
    for k = 1:numel(seq)
        t.verifyEqual(candidate(k).xsm, reference(k).xsm, 'AbsTol', 1e-7);
        t.verifyEqual(candidate(k).Vsm, reference(k).Vsm, 'AbsTol', 1e-7);
        t.verifyEqual(candidate(k).VsmGP, reference(k).VsmGP, 'AbsTol', 1e-7);
    end
    p.gamma = [.3 .5];
    [changed, ~] = embedding.GPFA.core_gpfa.exactInferenceWithLL(seq, p, 'getLL', true);
    t.verifyNotEqual(changed(1).xsm, candidate(1).xsm);
end

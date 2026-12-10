function tests = testConditionalCompositeDensity
    tests = functiontests(localfunctions);
end
function testTargetTrialParity(t)
    s = RandStream('Threefry', 'Seed', 314);
    D = cell(6, 1);
    for k = 1:6
        D{k} = randi(s, 6, 5, 18+mod(k, 2));
    end
    m = embedding.fit(D, 'FA', struct('dimension', 2, 'standardize', true));
    for method = ["FA", "GPFA"]
        m.method = char(method);
        if method == "GPFA"
            m.params.covType = 'rbf';
            m.params.gamma = [.07 .13];
            m.params.eps = [.001 .001];
            m.params.notes = struct('RforceDiagonal', true, 'learnKernelParams', true, 'learnGPNoise', false);
        end
        a = embedding.internal.conditionalCompositeDensity(m, D);
        b = embedding.internal.conditionalCompositeDensity(m, D, struct('Backend', 'bulk'));
        t.verifyEqual(a.unitIds, b.unitIds);
        t.verifyEqual(a.byTrialUnitLogDensity, b.byTrialUnitLogDensity, 'AbsTol', 1e-7);
        t.verifyEqual(a.sum, b.sum, 'AbsTol', 1e-7);
    end
end

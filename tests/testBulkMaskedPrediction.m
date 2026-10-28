function tests = testBulkMaskedPrediction
    tests = functiontests(localfunctions);
end
function [m, D] = fixture(method)
    s = RandStream('Threefry', 'Seed', 935);
    D = cell(7, 1);
    for k = 1:7
        D{k} = randi(s, 8, 6, 17+mod(k, 2));
    end
    m = embedding.fit(D, 'FA', struct('dimension', 2, 'standardize', true, 'faMaxIterations', 500));
    if strcmp(method, 'GPFA')
        m.method = 'GPFA';
        m.params.covType = 'rbf';
        m.params.gamma = [.07 .13];
        m.params.eps = [.001 .001];
        m.params.notes = struct('RforceDiagonal', true, 'learnKernelParams', true, 'learnGPNoise', false);
    end
end
function testFAPredictionsVarianceAndCorruption(t)
    [m, D] = fixture('FA');
    a = embedding.predictHeldout(m, D, struct('ReturnVariance', true));
    b = embedding.predictHeldout(m, D, struct('Backend', 'faPrecision', 'ReturnVariance', true));
    t.verifyTrue(performance.compareResults(a.trials, b.trials).passed);
    t.verifyTrue(performance.compareResults(a.variance, b.variance).passed);
    changed = D;
    for k = 1:numel(D)
        changed{k}(3, :) = changed{k}(3, :)+100000;
    end
    c = embedding.predictHeldout(m, changed, struct('Backend', 'faPrecision'));
    for k = 1:numel(D)
        t.verifyEqual(c.trials{k}(3, :), b.trials{k}(3, :), 'AbsTol', 1e-10);
    end
    t.verifyTrue(b.diagnostics.selfWeightsExactlyZero);
    a = embedding.predictionScore(m, D, D);
    b = embedding.predictionScore(m, D, D, struct('Backend', 'faPrecision'));
    t.verifyTrue(performance.compareResults(a, b).passed);
end
function testGPFAMeanOnlyAndCorruption(t)
    [m, D] = fixture('GPFA');
    a = embedding.predictHeldout(m, D);
    b = embedding.predictHeldout(m, D, struct('Backend', 'gpfaMeanOnly'));
    t.verifyTrue(performance.compareResults(a.trials, b.trials, struct('AbsTol', 1e-7, 'RelTol', 1e-6)).passed);
    changed = D;
    for k = 1:numel(D)
        changed{k}(2, :) = changed{k}(2, :)+100000;
    end
    c = embedding.predictHeldout(m, changed, struct('Backend', 'gpfaMeanOnly'));
    for k = 1:numel(D)
        t.verifyEqual(c.trials{k}(2, :), b.trials{k}(2, :), 'AbsTol', 1e-10);
    end
    t.verifyEqual(b.diagnostics.priorPreparations, 2);
end
function testTransparentAdversity(t)
    [m, D] = fixture('FA');
    m.params.R(:) = 0;
    m.params.C(:) = 0;
    t.verifyError(@()embedding.predictHeldout(m, D, struct('Backend', 'faPrecision')), 'MATLAB:posdef');
end

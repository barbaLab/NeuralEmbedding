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
function testFAPredictionsAndCorruption(t)
    [m, D] = fixture('FA');
    b = embedding.predictUnits(m, D, "each");
    % Direct Gaussian regression of each unit on the others, in model units.
    S = m.params.C*m.params.C'+m.params.R;
    for k = 1:numel(D)
        Y = embedding.transform(D(k), m);
        Y = Y{1};
        expected = zeros(size(Y));
        for u = 1:size(Y, 1)
            o = setdiff(1:size(Y, 1), u);
            expected(u, :) = m.params.d(u)+S(u, o)/S(o, o)*(Y(o, :)-m.params.d(o));
        end
        t.verifyEqual(b.trials{k}, expected.*m.scale+m.mean, 'AbsTol', 1e-10);
    end
    changed = D;
    for k = 1:numel(D)
        changed{k}(3, :) = changed{k}(3, :)+100000;
    end
    c = embedding.predictUnits(m, changed, "each");
    row = find(c.targetUnitIdx == 3);
    for k = 1:numel(D)
        t.verifyEqual(c.trials{k}(row, :), b.trials{k}(row, :), 'AbsTol', 1e-10);
    end
end
function testGPFAMeanOnlyAndCorruption(t)
    [m, D] = fixture('GPFA');
    a = embedding.predictUnits(m, D, "each");
    b = embedding.predictUnits(m, D, "each", struct('Backend', 'optimized'));
    t.verifyTrue(performance.compareResults(a.trials, b.trials, struct('AbsTol', 1e-7, 'RelTol', 1e-6)).passed);
    changed = D;
    for k = 1:numel(D)
        changed{k}(2, :) = changed{k}(2, :)+100000;
    end
    c = embedding.predictUnits(m, changed, "each", struct('Backend', 'optimized'));
    row = find(c.targetUnitIdx == 2);
    for k = 1:numel(D)
        t.verifyEqual(c.trials{k}(row, :), b.trials{k}(row, :), 'AbsTol', 1e-10);
    end
end
function testTransparentAdversity(t)
    [m, D] = fixture('FA');
    m.params.R(:) = 0;
    m.params.C(:) = 0;
    t.verifyError(@()embedding.predictUnits(m, D, "each"), 'MATLAB:posdef');
end

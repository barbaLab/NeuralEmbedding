function tests = testPerformanceParity
    tests = functiontests(localfunctions);
end
function testStructuralAndNumericPolicy(t)
    a = struct('prediction', [1 NaN Inf], 'foldId', [1 2], 'fitTimeUTC', 'before');
    b = a;
    b.prediction(1) = 1+1e-10;
    b.fitTimeUTC = 'after';
    t.verifyTrue(performance.compareResults(b, a).passed);
    b.foldId(1) = 1+1e-12;
    t.verifyFalse(performance.compareResults(b, a).passed);
    b = a;
    b.prediction(3) = -Inf;
    t.verifyFalse(performance.compareResults(b, a).passed);
    t.verifyFalse(performance.compareResults(single(1), double(1)).passed);
    t.verifyEqual(performance.hash(struct('b', 2, 'a', 1)), performance.hash(struct('a', 1, 'b', 2)));
    t.verifyNotEqual(performance.hash([1 2]), performance.hash([2 1]));
end
function testDisabledAndScopedTimers(t)
    performance.recordStage('reset', false);
    scope = performance.recordStage('unused');
    clear scope;
    t.verifyEqual(height(performance.recordStage('get')), 0);
    before = rng;
    performance.recordStage('reset', true);
    scope = performance.recordStage('work');
    clear scope;
    rows = performance.recordStage('get');
    performance.recordStage('reset', false);
    t.verifyEqual(height(rows), 1);
    t.verifyGreaterThanOrEqual(rows.Seconds, 0);
    t.verifyEqual(rng, before);
end

function tests = testGeometricBackendParity
    tests = functiontests(localfunctions);
end
function testTieAndDistinctTrialIdentity(t)
    d = [2;1;1;3;1;2];
    ids = ["a";"b";"a";"b";"c";"c"];
    for policy = ["point", "distinctTrial"]
        [distance, order] = sort(d);
        expected = order;
        if policy == "distinctTrial"
            [~, keep] = unique(ids(expected), 'stable');
            keep = sort(keep);
            expected = expected(keep);
            distance = distance(keep);
        end
        [actual, actualDistance] = metrics.internal.exactNeighbors(d, ids, 3, policy);
        t.verifyEqual(actual, expected(1:3));
        t.verifyEqual(actualDistance, distance(1:3));
    end
end
function testEndpointNeighborParity(t)
    time = (0:39)'*.02;
    Z = cell(8, 1);
    for j = 1:8
        Z{j} = [sin(time+j*.03), cos(time+j*.03)];
    end
    meta = struct('AnimalID', "A", 'SessionID', "S", 'Phase', "Pre", 'Area', "A", ...
        'ConditionID', "reach", 'TrialID', "t"+string((1:8)'), ...
        'coordinates', struct('name', 'geometry', 'units', 'a.u.', 'causal', false, 'supervision', ...
            'unsupervised'), 'preprocessing', struct());
    in = metrics.input(Z, time, meta);
    for policy = ["point", "distinctTrial"]
        a = metrics.evaluate(in, 'localFlowConsistency', 'K', 3, 'NeighborUnit', policy);
        b = metrics.evaluate(in, 'localFlowConsistency', 'K', 3, 'NeighborUnit', policy, ...
            'NeighborBackend', 'topK');
        t.verifyEqual(a.byTime.NeighborIDs, b.byTime.NeighborIDs);
        t.verifyEqual(a.byTime.NeighborDistances, b.byTime.NeighborDistances);
        t.verifyEqual(a.byTime.CandidateCount, b.byTime.CandidateCount);
        t.verifyEqual(a.value, b.value);
    end
end

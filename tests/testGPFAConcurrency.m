function tests = testGPFAConcurrency
% Workstation-only execution; these planning tests require no Python or GPU.
    tests = functiontests(localfunctions);
end

function testAdmissionBackfillsAnotherDeviceAndCPU(t)
    devices = ["cuda:0"; "cuda:0"; "cuda:1"; "cpu"];
    bytes = [3; 3; 3; 1];
    t.verifyEqual(execution.internal.gpfaAdmission([2 3 4], 1, devices, bytes, 12, 1), 2);
    t.verifyEqual(execution.internal.gpfaAdmission([2 3 4], 1, devices, bytes, 12, 2), 1);
    t.verifyEqual(execution.internal.gpfaAdmission([2 3 4], [1 3], devices, bytes, 12, 1), 3);
    t.verifyEmpty(execution.internal.gpfaAdmission([2 3], [1 4], devices, bytes, 6, 2));
end

function testExplicitSharedGPUAndOneSchedulingLayer(t)
    p = execution.options(struct(), "gpfa");
    t.verifyEqual(p.MaxFitsPerGPU, 1);
    p = execution.options(struct('ExecutionMode', 'cohort', 'GPUDevices', [1 0], 'MaxFitsPerGPU', 2), "gpfa");
    t.verifyEqual(p.GPUDevices, [1 0]);
    t.verifyEqual(p.MaxFitsPerGPU, 2);
    t.verifyError(@()execution.options(struct('GPUDevices', [0 0]), "gpfa"), 'execution:GPFAOptions');
    t.verifyError(@()execution.options(struct('MaxWorkers', 1, 'MaxInFlight', 2), "gpfa"), 'execution:GPFAOptions');
    t.verifyError(@()execution.options(struct('RetryFailed', true), "gpfa"), 'execution:GPFAOptions');
    t.verifyError(@()execution.options(struct('Resume', true), "gpfa"), 'execution:GPFAOptions');
end

function testWorkerFailureRetainsFoldIdentityWithoutFitting(t)
    p = embedding.options(struct('dimension', 2, 'seed', 315));
    settings = struct('score', "trialScore", 'evaluation', "score", 'targets', "each", ...
        'inference', struct(), 'keepLatents', false, 'keepModel', false, ...
        'quality', embedding.options(struct(), "cv").quality, 'performance', performance.backends());
    task = struct('counts', {{zeros(4,8); zeros(4,8); zeros(4,8); zeros(4,8)}}, ...
        'method', "GPFA_FREQUENCY", 'fitOptions', p, ...
        'parameters', struct('stage', "flat", 'outerFold', 0, 'fold', 2, 'trainIdx', [1;3], ...
        'testIdx', [2;4], 'trialIds', ["a";"b";"c";"d"], 'settings', settings, 'prepared', []));
    failure = struct('identifier', 'fixture:WorkerFailure', 'message', 'Injected worker failure');
    r = embedding.internal.cvTask(task, failure);
    t.verifyEqual(r.seed, 315);
    t.verifyEqual(r.trainTrialIdx, [1;3]);
    t.verifyEqual(r.testTrialIds, ["b";"d"]);
    t.verifyEqual(r.fitStatus, "failed");
    t.verifyEqual(r.errorIdentifier, string(failure.identifier));
end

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
    p = execution.gpfaOptions();
    t.verifyEqual(p.MaxFitsPerGPU, 1);
    p = execution.gpfaOptions(struct('ExecutionMode', 'cohort', 'GPUDevices', [1 0], 'MaxFitsPerGPU', 2));
    t.verifyEqual(p.GPUDevices, [1 0]);
    t.verifyEqual(p.MaxFitsPerGPU, 2);
    t.verifyError(@()execution.gpfaOptions(struct('GPUDevices', [0 0])), 'execution:GPFAOptions');
    t.verifyError(@()execution.gpfaOptions(struct('MaxWorkers', 1, 'MaxInFlight', 2)), 'execution:GPFAOptions');
    t.verifyError(@()execution.gpfaOptions(struct('RetryFailed', true)), 'execution:GPFAOptions');
    t.verifyError(@()execution.gpfaOptions(struct('Resume', true)), 'execution:GPFAOptions');
end

function testWorkerFailureRetainsFoldIdentityWithoutFitting(t)
    options = struct('seed', 13, 'mode', 'trialScore');
    p = embedding.options(struct('dimension', 2));
    task = struct('counts', {{zeros(4,8); zeros(4,8); zeros(4,8); zeros(4,8)}}, ...
        'method', "GPFA_FREQUENCY", 'fitOptions', p, ...
        'parameters', struct('dimensionIndex', 3, 'fold', 2, 'outer', [1;2;1;2], ...
        'trialIds', ["a";"b";"c";"d"], 'options', options));
    failure = struct('identifier', 'fixture:WorkerFailure', 'message', 'Injected worker failure');
    r = embedding.internal.runGPFACVTask(task, failure);
    t.verifyEqual(r.seed, 315);
    t.verifyEqual(r.trainTrialIdx, [1;3]);
    t.verifyEqual(r.testTrialIds, ["b";"d"]);
    t.verifyEqual(r.fitStatus, "failed");
    t.verifyEqual(r.errorIdentifier, failure.identifier);
end

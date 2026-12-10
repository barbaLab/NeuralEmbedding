function info = configureGPFAWorker(runtime, method)
% CONFIGUREGPFAWORKER Configure the worker's own Python host without termination.
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    addpath(root);
    setupNeuralEmbedding;
    info = struct('pythonExecutable', "", 'pythonPID', NaN);
    if ~ismember(string(method), ["GPFA_BLOCKINV", "GPFA_MGPLVM"]), return; end
    assert(string(getenv('CUDA_VISIBLE_DEVICES')) == runtime.cudaVisibleDevices && ...
        string(getenv('CUDA_DEVICE_ORDER')) == runtime.cudaDeviceOrder, ...
        'execution:GPFAVisibility', 'Worker CUDA visibility differs. Recreate the process pool.');
    target = string(runtime.pythonExecutable);
    configured = pyenv;
    if configured.Status == "Loaded"
        current = replace(string(configured.Executable), '\', '/');
        expected = replace(target, '\', '/');
        if ispc, same = strcmpi(current, expected); else, same = strcmp(current, expected); end
        assert(same && configured.ExecutionMode == "OutOfProcess", 'execution:GPFAWorkerPython', ...
            'A different Python environment is loaded. Restart the affected MATLAB process/pool.');
    else
        pyenv('Version', target, 'ExecutionMode', 'OutOfProcess');
    end
    actual = installation.checkGPFAEnvironment(target);
    expected = runtime.environment.backends;
    assert(isequaln(actual.packages, expected.packages) && ...
        strcmp(actual.bridge.sha256, expected.bridge.sha256), 'execution:GPFAWorkerPython', ...
        'Worker Python packages or bridge differ from the coordinator probe.');
    assert(actual.cudaDeviceCount == expected.cudaDeviceCount && ...
        isequaln(actual.cudaDevices, expected.cudaDevices), 'execution:GPFAVisibility', ...
        'Worker visible GPU identities/order differ from the coordinator probe.');
    info.pythonExecutable = target;
    info.pythonPID = double(py.os.getpid());
end

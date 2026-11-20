function [tasks, runtime, estimates] = gpfaResources(tasks, opts)
% GPFARESOURCES Resolve devices once on the coordinator, without loading pyenv.
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    runtime = struct('pythonExecutable', opts.PythonExecutable, 'environment', struct(), ...
        'cudaVisibleDevices', string(getenv('CUDA_VISIBLE_DEVICES')), ...
        'cudaDeviceOrder', string(getenv('CUDA_DEVICE_ORDER')), ...
        'matlabRelease', string(version('-release')), 'devices', strings(numel(tasks), 1));
    needsPython = any(ismember(string({tasks.method}), ["GPFA_BLOCKINV", "GPFA_MGPLVM"]));
    if needsPython
        if strlength(runtime.pythonExecutable) == 0
            configured = pyenv;
            runtime.pythonExecutable = string(configured.Executable);
        end
        assert(isfile(runtime.pythonExecutable), 'execution:GPFAPython', ...
            'Supply PythonExecutable for the installed MATLAB-compatible GPFA environment.');
        [found, attributes] = fileattrib(runtime.pythonExecutable);
        assert(found, 'execution:GPFAPython', 'Cannot locate the Python executable.');
        runtime.pythonExecutable = string(attributes.Name);
        info = installation.pythonProbe(runtime.pythonExecutable, root, ["verify", ...
            "--requirements", fullfile(root, 'python', 'requirements-gpfa.txt'), ...
            "--backend-dir", fullfile(root, 'python'), "--verify-gpfa"]);
        policy = installation.compatiblePython(version('-release'));
        [valid, reason] = installation.validPython(info.interpreter, policy);
        assert(valid, 'execution:GPFAPython', '%s', reason);
        runtime.environment = info;
        % Retain the venv entry point. probe().executable resolves Unix symlinks
        % and can identify the base interpreter instead of its virtual environment.
    end
    estimates = zeros(numel(tasks), 1);
    gpuTask = 0;
    for k = 1:numel(tasks)
        p = embedding.options(tasks(k).fitOptions);
        requested = string(p.gpfaBackend.device);
        device = "cpu";
        if string(tasks(k).method) == "GPFA_MGPLVM"
            available = runtime.environment.backends.cudaAvailable;
            if requested == "auto" && available
                gpuTask = gpuTask+1;
                device = "cuda:"+opts.GPUDevices(mod(gpuTask-1, numel(opts.GPUDevices))+1);
            elseif startsWith(requested, 'cuda')
                assert(available, 'execution:GPFACUDA', 'CUDA was requested but is unavailable.');
                if requested == "cuda", requested = "cuda:0"; end
                ordinal = str2double(extractAfter(requested, 'cuda:'));
                assert(ismember(ordinal, opts.GPUDevices), 'execution:GPFACUDA', ...
                    'Requested %s is excluded by GPUDevices.', requested);
                device = requested;
            end
            if startsWith(device, 'cuda')
                ordinal = str2double(extractAfter(device, 'cuda:'));
                assert(ordinal < runtime.environment.backends.cudaDeviceCount, 'execution:GPFACUDA', ...
                    'Requested %s does not exist in this Python environment.', device);
            end
        else
            assert(ismember(requested, ["auto", "cpu"]), 'execution:GPFACUDA', ...
                '%s is a CPU backend; use device auto or cpu.', tasks(k).method);
        end
        p.gpfaBackend.device = char(device);
        tasks(k).fitOptions = p;
        runtime.devices(k) = device;
        estimates(k) = performance.estimateMemory(struct('counts', {tasks(k).counts}), ...
            struct('dimensions', p.dimension));
    end
end

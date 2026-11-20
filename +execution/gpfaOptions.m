function p = gpfaOptions(p)
% GPFAOPTIONS One process scheduling layer for GPFA-family tasks.
%   GPUDevices are zero-based visible CUDA ordinals, not MATLAB gpuDevice IDs.
%   MaxFitsPerGPU=1 serializes work on each GPU within this coordinator. Values
%   >1 explicitly permit sharing; they do not reserve VRAM or other processes.
    if nargin < 1, p = struct(); end
    d = struct('ExecutionMode', 'serial', 'MaxWorkers', 2, 'MaxInFlight', 2, ...
        'AvailableRAMBytes', [], 'MaxEstimatedRAMFraction', .6, ...
        'PythonExecutable', "", 'GPUDevices', 0, 'MaxFitsPerGPU', 1, ...
        'CheckpointDirectory', "", 'Resume', false, 'RetryFailed', false, 'OnError', 'record');
    assert(isstruct(p) && isscalar(p) && isempty(setdiff(fieldnames(p), fieldnames(d))), ...
        'execution:GPFAOptions', 'Unknown GPFA execution option.');
    for f = string(fieldnames(d))'
        if ~isfield(p, f), p.(f) = d.(f); end
    end
    p.ExecutionMode = validatestring(p.ExecutionMode, {'serial', 'cohort'});
    p.OnError = validatestring(p.OnError, {'record', 'stop'});
    for f = ["MaxWorkers", "MaxInFlight", "MaxFitsPerGPU"]
        validateattributes(p.(f), {'numeric'}, {'scalar', 'finite', 'integer', 'positive'});
    end
    assert(p.MaxInFlight <= p.MaxWorkers, 'execution:GPFAOptions', ...
        'MaxInFlight must not exceed MaxWorkers.');
    validateattributes(p.GPUDevices, {'numeric'}, {'vector', 'real', 'finite', 'integer', 'nonnegative', 'nonempty'});
    assert(numel(unique(p.GPUDevices)) == numel(p.GPUDevices), 'execution:GPFAOptions', ...
        'GPUDevices must contain distinct zero-based CUDA ordinals.');
    p.GPUDevices = p.GPUDevices(:)';
    validateattributes(p.MaxEstimatedRAMFraction, {'numeric'}, {'scalar', 'real', 'finite', 'positive', '<=', 1});
    if ~isempty(p.AvailableRAMBytes)
        validateattributes(p.AvailableRAMBytes, {'numeric'}, {'scalar', 'real', 'finite', 'positive'});
    end
    for f = ["Resume", "RetryFailed"]
        validateattributes(p.(f), {'logical'}, {'scalar'});
    end
    assert(~p.RetryFailed || p.Resume, 'execution:GPFAOptions', 'RetryFailed requires Resume=true.');
    for f = ["PythonExecutable", "CheckpointDirectory"]
        p.(f) = string(p.(f));
        assert(isscalar(p.(f)) && ~ismissing(p.(f)), 'execution:GPFAOptions', '%s must be a scalar path.', f);
    end
    assert(~p.Resume || strlength(p.CheckpointDirectory) > 0, 'execution:GPFAOptions', ...
        'Resume requires CheckpointDirectory.');
end

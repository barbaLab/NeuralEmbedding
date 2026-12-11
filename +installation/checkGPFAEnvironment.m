function info = checkGPFAEnvironment(expectedExecutable)
% CHECKGPFAENVIRONMENT Report configured Python, dependencies and CUDA.
%   Configure pyenv explicitly before calling (OutOfProcess is recommended).
%   Optional expectedExecutable checks the configured interpreter's path.
%   This helper never replaces or terminates the user's Python environment.
    if nargin < 1
        expectedExecutable = "";
    end
    env = pyenv;
    assert(strlength(env.Executable) > 0, 'embedding:PythonEnvironment', ...
        'Configure pyenv with the GPFA environment Python. See docs/how-to/gpfa-backends.md.');
    if strlength(expectedExecutable) > 0
        assert(strcmpi(strrep(env.Executable, '\', '/'), ...
            strrep(string(expectedExecutable), '\', '/')), 'embedding:PythonEnvironment', ...
            'Configured pyenv differs from the expected GPFA interpreter.');
    end
    try
        bridge = embedding.internal.gpfaPythonModule();
        info = jsondecode(char(bridge.info_json()));
    catch ex
        error('embedding:PythonEnvironment', ...
            'GPFA Python environment check failed. Install python/requirements-gpfa.txt. %s', ex.message);
    end
    info.executionMode = char(env.ExecutionMode);
    info.matlabVersion = version;
end


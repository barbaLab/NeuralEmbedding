function assertTorchSetupAllowed(mode, backend, configured, target, windows)
% ASSERTTORCHSETUPALLOWED Do not replace libraries loaded by MATLAB Python.
    if nargin < 5, windows = ispc; end
    if string(mode) ~= "install" || string(backend) == "default" || configured.Status ~= "Loaded"
        return;
    end
    current = replace(string(configured.Executable), '\', '/');
    target = replace(string(target), '\', '/');
    % python.exe/pythonw.exe and versioned Unix launchers share one environment.
    current = string(fileparts(current));
    target = string(fileparts(target));
    if windows, same = strcmpi(current, target); else, same = strcmp(current, target); end
    assert(~same, 'installation:LoadedPython', ...
        'Restart MATLAB before selecting a Torch build for this environment. No Python packages were changed.');
end

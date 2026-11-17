function bridge = gpfaPythonModule()
% GPFAPYTHONMODULE Import the sole NE-owned Python dependency boundary.
    env = pyenv;
    assert(strlength(env.Executable) > 0, 'embedding:PythonEnvironment', ...
        'Configure pyenv explicitly; see docs/how-to/gpfa-backends.md.');
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    pythonDir = fullfile(root, 'python');
    if count(py.sys.path, pythonDir) == 0
        insert(py.sys.path, int32(0), pythonDir);
    end
    bridge = py.importlib.import_module('ne_gpfa_bridge');
    actual = char(py.getattr(bridge, '__file__'));
    assert(startsWith(lower(actual), lower(pythonDir)), 'embedding:PythonEnvironment', ...
        'A different NE bridge is already imported. Start a fresh Python session explicitly.');
end


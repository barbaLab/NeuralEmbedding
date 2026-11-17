function [info, output] = pythonProbe(executable, root, arguments)
% PYTHONPROBE Run bootstrap commands before loading Python into MATLAB.
    reportFile = string(tempname)+".json";
    cleanup = onCleanup(@()removeReport(reportFile));
    args = [reshape(string(arguments), 1, []), "--report", reportFile];
    cmd = installation.command(executable, [fullfile(root, 'python', 'ne_install.py'), args]);
    if string(arguments(1)) == "install"
        [status, output] = system(cmd, '-echo');
    else
        [status, output] = system(cmd);
    end
    assert(isfile(reportFile), 'installation:PythonProcess', ...
        'Python did not produce a setup report. %s', output);
    info = jsondecode(fileread(reportFile));
    if status ~= 0
        error('installation:PythonProcess', '%s\n%s', info.message, output);
    end
end

function removeReport(file)
    if isfile(file), delete(file); end
end

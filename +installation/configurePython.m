function info = configurePython(root, policy, opts)
% CONFIGUREPYTHON Select a supported base and prepare an isolated NE environment.
    if ispc, suffix = fullfile('Scripts', 'python.exe'); else, suffix = fullfile('bin', 'python'); end
    target = fullfile(opts.Environment, suffix);
    installation.assertTorchSetupAllowed(opts.Mode, opts.TorchBackend, pyenv, target);
    if strlength(opts.PythonExecutable) > 0
        assert(isfile(opts.PythonExecutable), 'installation:PythonExecutable', ...
            'PythonExecutable does not exist: %s.', opts.PythonExecutable);
    end
    candidates = findCandidates(root, opts.PythonExecutable, target);
    [base, facts, rejected] = selectPython(candidates, root, policy);
    if strlength(opts.PythonExecutable) > 0 && strlength(base) == 0
        error('installation:PythonVersion', '%s', strjoin(rejected, newline));
    end
    if strlength(base) == 0 && opts.Mode == "install"
        if opts.PythonSource ~= "python.org" && policy.release == "2026b" && opts.Prompt
            dependencies = installation.manifest();
            fprintf('MATLAB can install its Python 3.13 support package.\n');
            answer = input('Open MATLAB Support for Python installation? [Y/n]: ', 's');
            if isempty(answer) || startsWith(lower(answer), 'y')
                try
                    supportPackageInstaller;
                    fprintf('Select MATLAB Support for Python 3.13 in the support-package installer.\n');
                catch
                    web(dependencies.pythonSupport, '-browser');
                end
                input('Finish the support-package installation, then press Return: ', 's');
                [base, facts, rejected] = selectPython(findCandidates(root, "", target), root, policy);
            end
        end
        if strlength(base) == 0
            assert(opts.PythonSource ~= "matlab", 'installation:PythonSupport', ...
                'MATLAB Python support-package installation needs the R2026b desktop. Rerun with PythonSource="python.org".');
            base = downloadPython(root, policy.versions(end), opts.Prompt);
            facts = installation.pythonProbe(base, root, "probe");
            [valid, reason] = installation.validPython(facts, policy);
            assert(valid, 'installation:PythonVersion', '%s', reason);
        end
    end
    info = struct('status', "missing", 'ready', false, 'compatibility', policy, ...
        'environment', opts.Environment, 'executable', target, 'rejectedCandidates', rejected);
    if strlength(base) == 0, return; end
    if opts.Mode == "check" && ~isfile(target)
        info.baseInterpreter = facts;
        info.message = "A compatible base exists; the requested NE environment has not been installed.";
        return;
    end
    % An incompatible existing environment cannot be repaired by pip.
    if isfile(target)
        actual = installation.pythonProbe(target, root, "probe");
        [valid, reason] = installation.validPython(actual, policy);
        assert(valid, 'installation:PythonVersion', ...
            'Existing Environment is incompatible: %s Choose a new Environment folder.', reason);
    end
    requirements = fullfile(root, installation.manifest().requirements);
    requirements = [requirements; opts.ExtraRequirements(:)];
    assert(all(isfile(requirements)), 'installation:Requirements', 'A requirements file is missing.');
    args = [opts.Mode, "--environment", opts.Environment, "--backend-dir", fullfile(root, 'python'), ...
        "--verify-gpfa", "--torch-backend", opts.TorchBackend];
    for file = requirements'
        args = [args, "--requirements", file]; %#ok<AGROW>
    end
    [prepared, output] = installation.pythonProbe(base, root, args);
    info = prepared;
    info.compatibility = policy;
    info.baseInterpreter = facts;
    info.executable = target;
    if opts.Mode == "install"
        logFile = fullfile(opts.Environment, 'installation.log');
        fid = fopen(logFile, 'w');
        assert(fid >= 0, 'installation:Report', 'Cannot write Python install log.');
        cleanup = onCleanup(@()fclose(fid));
        fprintf(fid, '%s', output);
        configured = pyenv;
        if configured.Status == "Loaded" && ...
                ~strcmpi(normalize(configured.Executable), normalize(target))
            info.ready = false;
            info.status = "restart-required";
            info.message = "Python is already loaded from another environment. Restart MATLAB, then call pyenv(Version=" ...
                + '"'+target+'"'+", ExecutionMode="+ '"OutOfProcess"'+").";
            return;
        end
        if configured.Status ~= "Loaded"
            pyenv('Version', target, 'ExecutionMode', 'OutOfProcess');
        end
        info.matlabCheck = installation.checkGPFAEnvironment(target);
    end
end

function candidates = findCandidates(root, explicit, target)
    candidates = strings(1,0);
    if strlength(explicit) > 0
        candidates = explicit;
        return;
    end
    candidates(end+1) = target;
    try
        current = pyenv;
        candidates(end+1) = current.Executable;
    catch
    end
    if ispc
        candidates(end+1) = fullfile(root, '.gpfa-dev', 'venv', 'Scripts', 'python.exe');
        [status, output] = system('py -0p');
        if status == 0
            found = regexp(output, '(?m)([A-Za-z]:[^\r\n]*?python(?:w)?\.exe)\s*$', 'tokens');
            for ii = 1:numel(found), candidates(end+1) = string(found{ii}{1}); end %#ok<AGROW>
        end
        [~, output] = system('where python');
    else
        [~, output] = system('which -a python3 python3.13 python3.12 python3.11');
    end
    candidates = [candidates, reshape(splitlines(string(output)), 1, [])];
    if exist('matlabshared.supportpkg.getSupportPackageRoot', 'file')
        supportRoot = matlabshared.supportpkg.getSupportPackageRoot;
        if isfolder(supportRoot)
            if ispc, pattern = 'python.exe'; else, pattern = 'python3'; end
            files = dir(fullfile(supportRoot, '**', pattern));
            candidates = [candidates, string(fullfile({files.folder}, {files.name}))];
        end
    end
    candidates = unique(strip(candidates(strlength(strip(candidates)) > 0)), 'stable');
    candidates = candidates(~contains(lower(candidates), 'windowsapps'));
end

function [base, facts, rejected] = selectPython(candidates, root, policy)
    base = "";
    facts = struct();
    rejected = strings(0,1);
    for candidate = reshape(candidates, 1, [])
        if ~isfile(candidate), continue; end
        try
            probe = installation.pythonProbe(candidate, root, "probe");
            [valid, reason] = installation.validPython(probe, policy);
            if valid
                base = candidate;
                facts = probe;
                return;
            end
        catch ex
            reason = string(ex.message);
        end
        rejected(end+1,1) = candidate+": "+reason; %#ok<AGROW>
    end
end

function value = normalize(value)
    value = replace(string(value), '\', '/');
end

function executable = downloadPython(root, minor, prompt)
% downloadPython Install official CPython after compatibility checks.
%   Windows installs per user without changing PATH. Linux builds a shared
%   library in the NE directory. macOS uses the official interactive installer.
    if ispc, platform = "windows"; elseif ismac, platform = "macos"; else, platform = "source"; end
    download = installation.pythonDownload(minor, platform);
    folder = fullfile(root, '.neuralembedding', 'downloads');
    if ~isfolder(folder), mkdir(folder); end
    archive = fullfile(folder, download.filename);
    fprintf('Downloading official CPython %s from %s\n', download.version, download.url);
    websave(archive, download.url, weboptions('Timeout', 120));
    target = fullfile(root, '.neuralembedding', 'python', "cpython-"+download.version);
    if ispc
        executable = fullfile(target, 'python.exe');
        literal = replace(archive, "'", "''");
        script = "$ErrorActionPreference = 'Stop'; " ...
            + "Import-Module (Join-Path $PSHOME 'Modules/Microsoft.PowerShell.Security/Microsoft.PowerShell.Security.psd1'); " ...
            + "$s = Get-AuthenticodeSignature -LiteralPath '"+literal+"'; " ...
            + "if ($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notlike '*Python Software Foundation*') { exit 1 }";
        encoded = matlab.net.base64encode(typecast(uint16(char(script)), 'uint8'));
        [status, output] = system(installation.command('powershell.exe', ...
            ["-NoProfile", "-NonInteractive", "-EncodedCommand", string(encoded)]));
        assert(status == 0, 'installation:PythonSignature', ...
            'Official Python installer signature validation failed. %s', output);
        args = ["/quiet", "InstallAllUsers=0", "TargetDir="+target, "PrependPath=0", ...
            "Include_launcher=0", "Include_test=0", "Include_pip=1", "Shortcuts=0", "AssociateFiles=0"];
        [status, output] = system(installation.command(archive, args));
        assert(ismember(status, [0, 3010]), 'installation:PythonInstall', ...
            'Python installer failed with status %d. %s', status, output);
    elseif ismac
        assert(prompt, 'installation:PythonInstall', ...
            'Downloaded %s. Run the macOS package installer, then rerun with PythonExecutable.', archive);
        [status, output] = system(installation.command('open', archive));
        assert(status == 0, 'installation:PythonInstall', '%s', output);
        input('Complete the official macOS Python installer, then press Return: ', 's');
        executable = fullfile('/Library/Frameworks/Python.framework/Versions', minor, 'bin', 'python3');
    else
        buildRoot = fullfile(root, '.neuralembedding', 'python-source');
        if ~isfolder(buildRoot), mkdir(buildRoot); end
        untar(archive, buildRoot);
        source = fullfile(buildRoot, "Python-"+download.version);
        oldFolder = pwd;
        cleanup = onCleanup(@()cd(oldFolder));
        cd(source);
        args = ["--prefix="+target, "--enable-shared", "--with-ensurepip=install", ...
            "LDFLAGS=-Wl,-rpath,"+fullfile(target, 'lib')];
        [status, output] = system(installation.command('./configure', args));
        assert(status == 0, 'installation:PythonBuild', ...
            'CPython configure failed. A C compiler and Python build prerequisites are required. %s', output);
        [status, output] = system('make -j2');
        assert(status == 0, 'installation:PythonBuild', 'CPython build failed. %s', output);
        [status, output] = system('make install');
        assert(status == 0, 'installation:PythonBuild', 'CPython install failed. %s', output);
        executable = fullfile(target, 'bin', 'python3');
    end
    assert(isfile(executable), 'installation:PythonInstall', ...
        'Python installer did not create %s. Restart if requested, then rerun installation.', executable);
end

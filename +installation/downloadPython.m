function executable = downloadPython(root, minor, prompt)
% DOWNLOADPYTHON Install official CPython after compatibility checks.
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

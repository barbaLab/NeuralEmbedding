function tests = testInstallation
    tests = functiontests(localfunctions);
end

function testReleaseCompatibility(t)
    releases = ["2024a", "2024b", "2025a", "2025b", "2026a", "2026b"];
    expected = {"3.11", ["3.11", "3.12"], ["3.11", "3.12"], ...
        ["3.11", "3.12"], ["3.11", "3.12", "3.13"], ["3.11", "3.12", "3.13"]};
    for ii = 1:numel(releases)
        policy = installation.compatiblePython("R"+releases(ii));
        t.verifyEqual(policy.versions, expected{ii});
    end
    t.verifyError(@()installation.compatiblePython('2023b'), 'installation:Release');
    t.verifyError(@()installation.compatiblePython('2027a'), 'installation:Release');
end

function testInterpreterCompatibility(t)
    policy = installation.compatiblePython('2024b');
    info = struct('minor', "3.12", 'implementation', 'CPython', 'bits', 64, ...
        'freeThreaded', false, 'microsoftStore', false, 'machine', 'amd64');
    t.verifyTrue(installation.validPython(info, policy, "win64"));
    for field = ["minor", "bits", "freeThreaded", "microsoftStore", "machine"]
        bad = info;
        switch field
            case "minor", bad.minor = "3.13";
            case "bits", bad.bits = 32;
            case "freeThreaded", bad.freeThreaded = true;
            case "microsoftStore", bad.microsoftStore = true;
            case "machine", bad.machine = 'arm64';
        end
        [valid, reason] = installation.validPython(bad, policy, "win64");
        t.verifyFalse(valid);
        t.verifyGreaterThan(strlength(reason), 0);
    end
    info.machine = 'arm64';
    t.verifyTrue(installation.validPython(info, policy, "maca64"));
end

function testDownloadSelection(t)
    html = 'https://www.python.org/ftp/python/3.12.9/python-3.12.9-amd64.exe ' + ...
        "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe " + ...
        "https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe";
    download = installation.pythonDownload("3.12", "windows", html);
    t.verifyEqual(download.version, "3.12.10");
    t.verifyEqual(download.filename, "python-3.12.10-amd64.exe");
    source = installation.pythonDownload("3.11", "source", '<a href="3.11.9/">9</a><a href="3.11.14/">14</a>');
    t.verifyEqual(source.version, "3.11.14");
    t.verifyEqual(source.filename, "Python-3.11.14.tgz");
    t.verifyError(@()installation.pythonDownload("3.12", "windows", "no match"), 'installation:PythonDownload');
    t.verifyError(@()installation.pythonDownload("3.14", "windows", html), 'installation:PythonVersion');
end

function testInstalledAndLicensedAreDistinct(t)
    dependencies = installation.manifest();
    products = struct('Name', 'Statistics and Machine Learning Toolbox');
    status = installation.toolboxStatus(dependencies.toolboxes, products, [false true]);
    t.verifyEqual(status.Installed, [true; false]);
    t.verifyEqual(status.Licensed, [false; true]);
    t.verifyFalse(any(status.Ready));
end

function testCommandQuoting(t)
    value = installation.command("C:\Program Files\Python\python.exe", ["a b.py", "a&b"], true);
    t.verifyEqual(value, '"C:\Program Files\Python\python.exe" "a b.py" "a&b"');
    t.verifyError(@()installation.command("python", "bad%PATH%", true), 'installation:Command');
    t.verifyError(@()installation.command("python", "line"+newline+"break", true), 'installation:Command');
    value = installation.command("/a path/python", "a'b", false);
    t.verifyEqual(value, char("'/a path/python' 'a"+"'"+'"'+"'"+'"'+"'"+"b'"));
end

function testCheckDoesNotInstallOrLoadPython(t)
    before = pyenv;
    root = fileparts(fileparts(mfilename('fullpath')));
    folder = fullfile(root, '.neuralembedding');
    existed = isfolder(folder);
    report = installNeuralEmbedding(Mode="check", Python=false, Figures=false, Parallel=false, Prompt=false);
    t.verifyTrue(isfield(report, 'ready'));
    t.verifyEqual(height(report.fileExchange), 1);
    t.verifyEqual(height(report.toolboxes), 1);
    after = pyenv;
    t.verifyEqual(after.Status, before.Status);
    t.verifyEqual(after.Executable, before.Executable);
    t.verifyEqual(isfolder(folder), existed);
end

function testExplicitTorchSetupProtectsLoadedPython(t)
    configured = struct('Status', "Loaded", 'Executable', "C:\env\Scripts\python.exe");
    t.verifyError(@()installation.assertTorchSetupAllowed("install", "cu124", ...
        configured, "c:/env/Scripts/python.exe", true), 'installation:LoadedPython');
    t.verifyError(@()installation.assertTorchSetupAllowed("install", "cpu", ...
        configured, "C:/env/Scripts/python.exe", true), 'installation:LoadedPython');
    t.verifyError(@()installation.assertTorchSetupAllowed("install", "cu124", ...
        configured, "C:/env/Scripts/pythonw.exe", true), 'installation:LoadedPython');
    installation.assertTorchSetupAllowed("check", "cu124", configured, "C:/env/Scripts/python.exe", true);
    installation.assertTorchSetupAllowed("install", "default", configured, "C:/env/Scripts/python.exe", true);
    installation.assertTorchSetupAllowed("install", "cu124", configured, "C:/other/python.exe", true);
    configured.Status = "NotLoaded";
    installation.assertTorchSetupAllowed("install", "cu124", configured, "C:/env/Scripts/python.exe", true);
end
